"""Fold-scoped optimization and prediction freezing for E1 visual Gaussians."""

from __future__ import annotations

import copy
import json
import random
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from physbelief.data.dataset import Stage0Dataset
from physbelief.evaluation import ProbabilisticRegressionEvaluator
from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models import NormalDistribution
from physbelief.models.visual import (
    StaticRGBGaussian,
    TemporalGRUGaussian,
    VideoPooledGaussian,
    gaussian_nll,
)

from .batches import TargetStandardizer
from .calibration import GaussianDispersionCalibrator
from .forecast_data import ForecastFeatureDataset, FrameFeatureStore
from .selection import checkpoint_aggregation, episode_macro_mean

VisualModelName = Literal["static_rgb", "temporal_gru", "video_pooled"]


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@dataclass(frozen=True)
class VisualRunResult:
    model_name: str
    model_id: str
    fold_id: str
    seed: int
    artifact_dir: str
    best_epoch: int
    validation_crps_raw: float
    validation_crps_calibrated: float
    calibration_factor: float
    elapsed_seconds: float
    epochs_completed: int
    optimizer_steps: int
    attempted_steps: int
    skipped_nonfinite_gradient_steps: int
    peak_cuda_allocated_bytes: int
    peak_cuda_reserved_bytes: int
    stop_reason: str


class E1VisualTrainer:
    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path,
        protocol: ExperimentProtocol,
        feature_store: FrameFeatureStore,
        *,
        device: str = "cuda",
        data_source: Any | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.raw_data_root = Path(raw_data_root).resolve()
        self.protocol = protocol
        self.feature_store = feature_store
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("E1 visual training requested CUDA, but CUDA is unavailable")
        self.stage0 = data_source or Stage0Dataset(self.project_root, self.raw_data_root)
        self.evaluator = ProbabilisticRegressionEvaluator(
            tuple(float(value) for value in protocol.evaluation["intervals"])
        )

    def _model(self, model_name: VisualModelName) -> torch.nn.Module:
        minimum_scale = float(self.protocol.model["minimum_standardized_scale"])
        visual = self.protocol.model.get("visual")
        if visual is None:
            visual = {"temporal_gru": self.protocol.model["temporal_gru"]}
        if model_name == "static_rgb":
            config = visual[model_name]
            return StaticRGBGaussian(
                self.feature_store.feature_dim,
                config["hidden_dimensions"],
                dropout=float(config["dropout"]),
                minimum_scale=minimum_scale,
            )
        if model_name == "temporal_gru":
            config = visual[model_name]
            return TemporalGRUGaussian(
                self.feature_store.feature_dim,
                int(config["hidden_dimension"]),
                int(config["layers"]),
                dropout=float(config["dropout"]),
                head_hidden_dimension=int(config["head_hidden_dimension"]),
                minimum_scale=minimum_scale,
            )
        if model_name == "video_pooled":
            config = visual[model_name]
            return VideoPooledGaussian(
                self.feature_store.feature_dim,
                config["hidden_dimensions"],
                dropout=float(config["dropout"]),
                minimum_scale=minimum_scale,
            )
        raise ValueError(f"unsupported E1 visual model: {model_name}")

    def _loader(
        self,
        dataset: ForecastFeatureDataset,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
            generator=generator,
        )

    def _predict(
        self,
        model: torch.nn.Module,
        dataset: ForecastFeatureDataset,
        standardizer: TargetStandardizer,
        *,
        batch_size: int,
        transform: Literal["none", "repeat_last", "reverse"] = "none",
    ) -> tuple[NormalDistribution, np.ndarray]:
        loader = self._loader(dataset, batch_size=batch_size, shuffle=False, seed=0)
        locations: list[np.ndarray] = []
        scales: list[np.ndarray] = []
        indices: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for features, _, batch_indices in loader:
                features = features.to(self.device, non_blocking=True)
                if transform == "repeat_last" and features.shape[1] > 1:
                    features = features[:, -1:].expand_as(features).contiguous()
                elif transform == "reverse" and features.shape[1] > 1:
                    features = torch.flip(features, dims=(1,))
                mask = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.device.type == "cuda",
                ):
                    location, scale = model(features, mask)
                locations.append(location.float().cpu().numpy())
                scales.append(scale.float().cpu().numpy())
                indices.append(np.asarray(batch_indices, dtype=np.int64))
        order = np.concatenate(indices)
        location_standardized = np.concatenate(locations)
        scale_standardized = np.concatenate(scales)
        location_N, scale_N = standardizer.inverse_distribution(
            location_standardized, scale_standardized
        )
        if not np.isfinite(location_N).all() or not np.isfinite(scale_N).all():
            raise RuntimeError("visual prediction contains a non-finite parameter")
        if np.any(scale_N <= 0):
            raise RuntimeError("visual prediction contains a non-positive scale")
        return NormalDistribution(location_N, scale_N), order

    def _prediction_table(
        self,
        dataset: ForecastFeatureDataset,
        predictions: NormalDistribution,
        order: np.ndarray,
        *,
        model_id: str,
        fold_id: str,
        calibrated: bool,
        calibration_id: str | None,
    ) -> pa.Table:
        targets = dataset.targets_N[order]
        crps = predictions.crps(targets)
        nll = -predictions.log_prob(targets)
        negative_mass = predictions.cdf(0.0)
        rows: list[dict[str, Any]] = []
        for position, dataset_index in enumerate(order):
            metadata = dataset.metadata(int(dataset_index))
            rows.append(
                {
                    **metadata,
                    "source_id": metadata.get("source_id", metadata["sample_id"]),
                    "model_fold_id": fold_id,
                    "model_id": model_id,
                    "calibrated": calibrated,
                    "calibration_id": calibration_id,
                    "distribution": "gaussian",
                    "location_N": float(predictions.location[position]),
                    "scale_N": float(predictions.scale[position]),
                    "median_N": float(predictions.median[position]),
                    "crps": float(crps[position]),
                    "absolute_error": float(abs(predictions.median[position] - targets[position])),
                    "nll": float(nll[position]),
                    "negative_mass": float(negative_mass[position]),
                }
            )
        return pa.Table.from_pylist(rows)

    def fit(
        self,
        model_name: VisualModelName,
        fold_id: str,
        seed: int,
        *,
        sample_limit: int | None = None,
        max_epochs: int | None = None,
        artifact_suffix: str | None = None,
    ) -> VisualRunResult:
        if seed not in self.protocol.run["seeds"]:
            raise ValueError("seed is not frozen in the E1 protocol")
        started = time.perf_counter()
        _set_seed(seed)
        fold = self.stage0.for_fold(fold_id)
        train_table = fold.forecast_samples("train")
        validation_table = fold.forecast_samples("validation")
        calibration_table = fold.forecast_samples("calibration")
        train_dataset = ForecastFeatureDataset(
            train_table,
            self.feature_store,
            mode=model_name,
            sample_limit=sample_limit,
        )
        evaluation_limit = None if sample_limit is None else max(64, sample_limit // 2)
        validation_dataset = ForecastFeatureDataset(
            validation_table,
            self.feature_store,
            mode=model_name,
            sample_limit=evaluation_limit,
        )
        calibration_dataset = ForecastFeatureDataset(
            calibration_table,
            self.feature_store,
            mode=model_name,
            sample_limit=evaluation_limit,
        )
        standardizer = TargetStandardizer.fit(train_dataset.targets.astype(np.float64))
        training_config = self.protocol.training
        batch_value = training_config["batch_size"]
        learning_rate_value = training_config["learning_rate"]
        batch_size = int(
            batch_value[model_name]
            if isinstance(batch_value, Mapping)
            else batch_value
        )
        learning_rate = float(
            learning_rate_value[model_name]
            if isinstance(learning_rate_value, Mapping)
            else learning_rate_value
        )
        epochs = int(
            max_epochs if max_epochs is not None else training_config["max_epochs"]
        )
        patience = int(training_config["early_stopping_patience"])
        min_delta = float(training_config["early_stopping_min_delta"])
        weight_decay = float(training_config["weight_decay"])
        gradient_clip = float(training_config["gradient_clip_norm"])
        selection_aggregation = checkpoint_aggregation(training_config)
        model = self._model(model_name).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scaler = torch.amp.GradScaler(
            self.device.type, enabled=self.device.type == "cuda"
        )
        initial_grad_scaler_scale = float(scaler.get_scale())
        minimum_grad_scaler_scale = initial_grad_scaler_scale
        maximum_grad_scaler_scale = initial_grad_scaler_scale
        grad_scaler_events: list[dict[str, Any]] = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        train_loader = self._loader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
        )
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = -1
        best_crps = float("inf")
        epochs_without_improvement = 0
        optimizer_steps = 0
        attempted_steps = 0
        skipped_nonfinite_gradient_steps = 0
        nonfinite_gradient_count = 0
        maximum_preclip_gradient_norm = 0.0
        stop_reason = "maximum_epochs_completed"
        history: list[dict[str, Any]] = []
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            seen = 0
            epoch_maximum_preclip_gradient_norm = 0.0
            epoch_attempted_steps = 0
            epoch_optimizer_steps = 0
            epoch_skipped_steps = 0
            epoch_initial_scale = float(scaler.get_scale())
            for features, targets_N, _ in train_loader:
                attempted_steps += 1
                epoch_attempted_steps += 1
                features = features.to(self.device, non_blocking=True)
                targets = (
                    (targets_N.to(self.device).float() - standardizer.mean_N)
                    / standardizer.scale_N
                )
                mask = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.device.type == "cuda",
                ):
                    location, scale = model(features, mask)
                    loss = gaussian_nll(location.float(), scale.float(), targets)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("visual training produced a non-finite loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradients = [
                    parameter.grad
                    for parameter in model.parameters()
                    if parameter.grad is not None
                ]
                if not gradients:
                    raise RuntimeError("visual training produced no gradients")
                gradients_finite = all(
                    bool(torch.isfinite(gradient).all()) for gradient in gradients
                )
                if not gradients_finite and not scaler.is_enabled():
                    # Without GradScaler, scaler.step() is a plain optimizer.step()
                    # and would write non-finite gradients into the parameters.
                    raise RuntimeError(
                        "non-finite gradient without GradScaler; refusing to update parameters"
                    )
                if not gradients_finite:
                    nonfinite_gradient_count += 1
                    skipped_nonfinite_gradient_steps += 1
                    scale_before = float(scaler.get_scale())
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = float(scaler.get_scale())
                    minimum_grad_scaler_scale = min(
                        minimum_grad_scaler_scale, scale_after
                    )
                    maximum_grad_scaler_scale = max(
                        maximum_grad_scaler_scale, scale_after
                    )
                    epoch_skipped_steps += 1
                    grad_scaler_events.append(
                        {
                            "epoch": epoch,
                            "attempted_step": attempted_steps,
                            "reason": "nonfinite_unscaled_gradient",
                            "scale_before": scale_before,
                            "scale_after": scale_after,
                        }
                    )
                    count = int(targets.numel())
                    loss_sum += float(loss.detach()) * count
                    seen += count
                    continue
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), gradient_clip
                )
                if not bool(torch.isfinite(gradient_norm)):
                    raise RuntimeError("visual training produced a non-finite gradient norm")
                gradient_norm_value = float(gradient_norm.detach())
                epoch_maximum_preclip_gradient_norm = max(
                    epoch_maximum_preclip_gradient_norm, gradient_norm_value
                )
                maximum_preclip_gradient_norm = max(
                    maximum_preclip_gradient_norm, gradient_norm_value
                )
                scaler.step(optimizer)
                scaler.update()
                current_scale = float(scaler.get_scale())
                minimum_grad_scaler_scale = min(
                    minimum_grad_scaler_scale, current_scale
                )
                maximum_grad_scaler_scale = max(
                    maximum_grad_scaler_scale, current_scale
                )
                optimizer_steps += 1
                epoch_optimizer_steps += 1
                count = int(targets.numel())
                loss_sum += float(loss.detach()) * count
                seen += count
            validation_predictions, validation_order = self._predict(
                model,
                validation_dataset,
                standardizer,
                batch_size=batch_size,
            )
            validation_targets = validation_dataset.targets_N[validation_order]
            validation_metrics = self.evaluator.evaluate(
                validation_predictions, validation_targets
            ).metrics
            validation_episode_macro_crps = episode_macro_mean(
                validation_predictions.crps(validation_targets),
                [validation_dataset.participants[int(i)] for i in validation_order],
                [validation_dataset.sequences[int(i)] for i in validation_order],
            )
            validation_crps = (
                float(validation_metrics["crps"])
                if selection_aggregation == "window_micro"
                else validation_episode_macro_crps
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_standardized_constant_free_nll": loss_sum / seen,
                    "maximum_preclip_gradient_norm": (
                        epoch_maximum_preclip_gradient_norm
                    ),
                    "attempted_steps": epoch_attempted_steps,
                    "optimizer_steps": epoch_optimizer_steps,
                    "skipped_nonfinite_gradient_steps": epoch_skipped_steps,
                    "grad_scaler_scale_start": epoch_initial_scale,
                    "grad_scaler_scale_end": float(scaler.get_scale()),
                    "validation": dict(validation_metrics),
                    "validation_episode_macro_crps": validation_episode_macro_crps,
                    "checkpoint_aggregation": selection_aggregation,
                }
            )
            if validation_crps < best_crps - min_delta:
                best_crps = validation_crps
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    stop_reason = "early_stopping_patience_exhausted"
                    break
        if best_state is None:
            raise RuntimeError("visual training did not produce a checkpoint")
        model.load_state_dict(best_state)
        suffix = f"_{artifact_suffix}" if artifact_suffix else ""
        prefix = str(self.protocol.run.get("model_id_prefix", "e1"))
        model_id = f"{prefix}-{model_name}-{fold_id}-seed{seed}{suffix.replace('_', '-')}"
        artifact_root = self.project_root / self.protocol.run["artifact_root"]
        artifact_dir = artifact_root / "models" / model_name / fold_id / f"seed_{seed}{suffix}"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_name": model_name,
            "model_id": model_id,
            "fold_id": fold_id,
            "seed": seed,
            "best_epoch": best_epoch,
            "model_state_dict": best_state,
            "target_standardizer": asdict(standardizer),
            "feature_encoder_fingerprint": self.feature_store.cache.metadata[
                "encoder_fingerprint"
            ],
        }
        torch.save(checkpoint, artifact_dir / "best.pt")
        restored_checkpoint = torch.load(
            artifact_dir / "best.pt", map_location=self.device, weights_only=True
        )
        restored_model = self._model(model_name).to(self.device)
        restored_model.load_state_dict(restored_checkpoint["model_state_dict"], strict=True)
        checkpoint_restore_exact = all(
            torch.equal(restored_model.state_dict()[name], value)
            for name, value in best_state.items()
        )
        if not checkpoint_restore_exact:
            raise RuntimeError("checkpoint restore changed visual model parameters")
        model = restored_model
        raw_validation, validation_order = self._predict(
            model, validation_dataset, standardizer, batch_size=batch_size
        )
        raw_calibration, calibration_order = self._predict(
            model, calibration_dataset, standardizer, batch_size=batch_size
        )
        use_dispersion = self.protocol.calibration.get("method") == "gaussian_dispersion_scaling"
        if use_dispersion:
            calibrator = GaussianDispersionCalibrator().fit(
                raw_calibration, calibration_dataset.targets_N[calibration_order]
            )
            calibration_id = f"{model_id}-dispersion-v1"
            calibrated_validation = calibrator.apply(raw_validation)
            calibration_factor = float(calibrator.factor)
        else:
            calibration_id = None
            calibrated_validation = raw_validation
            calibration_factor = 1.0
        raw_metrics = self.evaluator.evaluate(
            raw_validation, validation_dataset.targets_N[validation_order]
        )
        calibrated_metrics = self.evaluator.evaluate(
            calibrated_validation, validation_dataset.targets_N[validation_order]
        )
        raw_table = self._prediction_table(
            validation_dataset,
            raw_validation,
            validation_order,
            model_id=model_id,
            fold_id=fold_id,
            calibrated=False,
            calibration_id=None,
        )
        calibration_table_output = self._prediction_table(
            calibration_dataset,
            raw_calibration,
            calibration_order,
            model_id=model_id,
            fold_id=fold_id,
            calibrated=False,
            calibration_id=None,
        )
        tables = [
            ("validation_raw.parquet", raw_table),
            ("calibration_raw.parquet", calibration_table_output),
        ]
        if use_dispersion:
            tables.append(
                (
                    "validation_calibrated.parquet",
                    self._prediction_table(
                        validation_dataset,
                        calibrated_validation,
                        validation_order,
                        model_id=model_id,
                        fold_id=fold_id,
                        calibrated=True,
                        calibration_id=calibration_id,
                    ),
                )
            )
        for name, table in tables:
            pq.write_table(table, artifact_dir / name, compression="zstd")
        diagnostics: dict[str, Any] = {
            "raw_scale_N": {
                "min": float(np.min(raw_validation.scale)),
                "mean": float(np.mean(raw_validation.scale)),
                "std": float(np.std(raw_validation.scale)),
                "max": float(np.max(raw_validation.scale)),
            },
            "finite": bool(
                np.isfinite(raw_validation.location).all()
                and np.isfinite(raw_validation.scale).all()
            ),
            "checkpoint_restore_exact": checkpoint_restore_exact,
            "training_numerics": {
                "nonfinite_loss_count": 0,
                "nonfinite_gradient_count": nonfinite_gradient_count,
                "nonfinite_prediction_count": 0,
                "skipped_nonfinite_gradient_steps": (
                    skipped_nonfinite_gradient_steps
                ),
                "maximum_preclip_gradient_norm": maximum_preclip_gradient_norm,
                "optimizer_steps": optimizer_steps,
                "attempted_steps": attempted_steps,
                "autocast_dtype": (
                    "float16" if self.device.type == "cuda" else "float32"
                ),
                "grad_scaler_enabled": bool(scaler.is_enabled()),
                "grad_scaler_scale_diagnostics": {
                    "initial": initial_grad_scaler_scale,
                    "final": float(scaler.get_scale()),
                    "minimum": minimum_grad_scaler_scale,
                    "maximum": maximum_grad_scaler_scale,
                    "nonfinite_skip_events": grad_scaler_events,
                },
            },
        }
        if model_name == "temporal_gru":
            for transform in ("repeat_last", "reverse"):
                transformed, transformed_order = self._predict(
                    model,
                    validation_dataset,
                    standardizer,
                    batch_size=batch_size,
                    transform=transform,
                )
                diagnostics[f"temporal_{transform}"] = dict(
                    self.evaluator.evaluate(
                        transformed, validation_dataset.targets_N[transformed_order]
                    ).metrics
                )
        _write_json(artifact_dir / "training_history.json", {"epochs": history})
        _write_json(
            artifact_dir / "metrics.json",
            {
                "raw_validation": dict(raw_metrics.metrics),
                "calibrated_validation": (
                    dict(calibrated_metrics.metrics) if use_dispersion else None
                ),
                "diagnostics": diagnostics,
                "best_epoch": best_epoch,
                "epochs_completed": len(history),
                "stop_reason": stop_reason,
                "selection_metric": "validation_crps",
                "selection_aggregation": selection_aggregation,
                "calibration_was_used_for_selection": False,
            },
        )
        _write_json(
            artifact_dir / "calibration.json",
            {
                "calibration_id": calibration_id,
                "method": "gaussian_dispersion_scaling" if use_dispersion else "none",
                "factor": calibration_factor,
                "fit_split": "calibration" if use_dispersion else None,
                "fit_rows": len(calibration_dataset) if use_dispersion else 0,
                "applied": use_dispersion,
            },
        )
        model_configuration = {
            "family": model_name,
            "distribution": "gaussian",
            "feature_encoder_fingerprint": self.feature_store.cache.metadata[
                "encoder_fingerprint"
            ],
            "target_standardizer": asdict(standardizer),
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "sample_limit": sample_limit,
        }
        elapsed = time.perf_counter() - started
        peak_cuda_allocated_bytes = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda"
            else 0
        )
        peak_cuda_reserved_bytes = (
            int(torch.cuda.max_memory_reserved(self.device))
            if self.device.type == "cuda"
            else 0
        )
        result = VisualRunResult(
            model_name=model_name,
            model_id=model_id,
            fold_id=fold_id,
            seed=seed,
            artifact_dir=str(artifact_dir),
            best_epoch=best_epoch,
            validation_crps_raw=float(raw_metrics.metrics["crps"]),
            validation_crps_calibrated=float(calibrated_metrics.metrics["crps"]),
            calibration_factor=calibration_factor,
            elapsed_seconds=elapsed,
            epochs_completed=len(history),
            optimizer_steps=optimizer_steps,
            attempted_steps=attempted_steps,
            skipped_nonfinite_gradient_steps=skipped_nonfinite_gradient_steps,
            peak_cuda_allocated_bytes=peak_cuda_allocated_bytes,
            peak_cuda_reserved_bytes=peak_cuda_reserved_bytes,
            stop_reason=stop_reason,
        )
        _write_json(artifact_dir / "result.json", asdict(result))
        run_record = build_run_record(
            self.protocol,
            project_root=self.project_root,
            fold_id=fold_id,
            model_configuration=model_configuration,
            seed=seed,
            run_id=model_id + suffix,
        )
        write_run_record(artifact_dir / "run.json", run_record)
        return result
