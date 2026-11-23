"""Shared E1.5b/c training over the immutable E1.2 frame feature cache."""

from __future__ import annotations

import copy
import time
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
    TemporalTransformerGaussian,
    VisualRKNGaussian,
    gaussian_nll,
)

from .batches import TargetStandardizer
from .e1_visual import _set_seed, _write_json
from .forecast_data import ForecastFeatureDataset, FrameFeatureStore

TemporalModelName = Literal["temporal_transformer", "visual_rkn"]


@dataclass(frozen=True)
class TemporalRunResult:
    model_name: str
    model_id: str
    fold_id: str
    seed: int
    artifact_dir: str
    best_epoch: int
    validation_crps_raw: float
    elapsed_seconds: float
    peak_cuda_allocated_bytes: int
    peak_cuda_reserved_bytes: int


class E1TemporalTrainer:
    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path,
        protocol: ExperimentProtocol,
        feature_store: FrameFeatureStore,
        *,
        device: str = "cuda",
    ) -> None:
        if protocol.status not in {
            "e1_5_0_resource_pilot",
            "e1_5_protocol_v1_frozen",
        }:
            raise ValueError("temporal training requires the E1.5 pilot or frozen protocol")
        self.project_root = Path(project_root).resolve()
        self.protocol = protocol
        self.feature_store = feature_store
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("E1.5 temporal training requested unavailable CUDA")
        self.stage0 = Stage0Dataset(project_root, raw_data_root)
        self.evaluator = ProbabilisticRegressionEvaluator(
            tuple(float(value) for value in protocol.evaluation["intervals"])
        )

    @staticmethod
    def _autocast_dtype(config: dict[str, Any]) -> torch.dtype:
        value = config["autocast_dtype"]
        if value == "bfloat16":
            return torch.bfloat16
        if value == "float16":
            return torch.float16
        raise ValueError(f"unsupported E1.5 temporal autocast dtype: {value}")

    def _model(self, model_name: TemporalModelName) -> torch.nn.Module:
        minimum_scale = float(self.protocol.model["minimum_standardized_scale"])
        config = self.protocol.model[model_name]
        if model_name == "temporal_transformer":
            return TemporalTransformerGaussian(
                int(config["feature_dimension"]),
                int(config["hidden_dimension"]),
                int(config["layers"]),
                int(config["attention_heads"]),
                int(config["feedforward_dimension"]),
                history_frames=int(self.protocol.task["history_frames"]),
                dropout=float(config["dropout"]),
                head_hidden_dimension=int(config["head_hidden_dimension"]),
                minimum_scale=minimum_scale,
            )
        if model_name == "visual_rkn":
            return VisualRKNGaussian(
                int(config["feature_dimension"]),
                int(config["latent_dimension"]),
                observation_hidden_dimension=int(
                    config["observation_hidden_dimension"]
                ),
                head_hidden_dimension=int(config["head_hidden_dimension"]),
                dropout=float(config["dropout"]),
                minimum_state_variance=float(config["minimum_state_variance"]),
                minimum_scale=minimum_scale,
            )
        raise ValueError(f"unsupported E1.5 temporal model: {model_name}")

    def _loader(
        self,
        dataset: ForecastFeatureDataset,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
            generator=torch.Generator().manual_seed(seed),
        )

    def _predict(
        self,
        model: torch.nn.Module,
        dataset: ForecastFeatureDataset,
        standardizer: TargetStandardizer,
        *,
        batch_size: int,
        transform: Literal["none", "repeat_last", "reverse"] = "none",
        autocast_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[NormalDistribution, np.ndarray]:
        locations: list[np.ndarray] = []
        scales: list[np.ndarray] = []
        indices: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for features, _, batch_indices in self._loader(
                dataset, batch_size=batch_size, shuffle=False, seed=0
            ):
                features = features.to(self.device, non_blocking=True)
                if transform == "repeat_last":
                    features = features[:, -1:].expand_as(features).contiguous()
                elif transform == "reverse":
                    features = torch.flip(features, dims=(1,))
                mask = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=autocast_dtype,
                    enabled=self.device.type == "cuda",
                ):
                    location, scale = model(features, mask)
                locations.append(location.float().cpu().numpy())
                scales.append(scale.float().cpu().numpy())
                indices.append(np.asarray(batch_indices, dtype=np.int64))
        order = np.concatenate(indices)
        location_N, scale_N = standardizer.inverse_distribution(
            np.concatenate(locations), np.concatenate(scales)
        )
        return NormalDistribution(location_N, scale_N), order

    @staticmethod
    def _prediction_table(
        dataset: ForecastFeatureDataset,
        predictions: NormalDistribution,
        order: np.ndarray,
        *,
        model_id: str,
        fold_id: str,
    ) -> pa.Table:
        targets = dataset.targets[order].astype(np.float64)
        crps = predictions.crps(targets)
        nll = -predictions.log_prob(targets)
        negative_mass = predictions.cdf(0.0)
        rows = []
        for position, dataset_index in enumerate(order):
            metadata = dataset.metadata(int(dataset_index))
            rows.append(
                {
                    **metadata,
                    "source_id": metadata["sample_id"],
                    "model_fold_id": fold_id,
                    "model_id": model_id,
                    "calibrated": False,
                    "calibration_id": None,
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

    def _rkn_diagnostics(
        self,
        model: VisualRKNGaussian,
        dataset: ForecastFeatureDataset,
        *,
        batch_size: int,
    ) -> dict[str, float]:
        variance_parts = []
        gain_parts = []
        model.eval()
        with torch.inference_mode():
            for features, _, _ in self._loader(
                dataset, batch_size=batch_size, shuffle=False, seed=0
            ):
                features = features.to(self.device)
                mask = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
                mean, variance, gain = model.belief_states(features.float(), mask)
                if not (
                    bool(torch.isfinite(mean).all())
                    and bool(torch.isfinite(variance).all())
                    and bool((variance > 0).all())
                ):
                    raise RuntimeError("Visual RKN produced an invalid latent belief")
                variance_parts.append(variance.cpu().numpy())
                gain_parts.append(gain.cpu().numpy())
        variance = np.concatenate(variance_parts)
        gain = np.concatenate(gain_parts)
        return {
            "state_variance_min": float(variance.min()),
            "state_variance_median": float(np.median(variance)),
            "state_variance_max": float(variance.max()),
            "kalman_gain_mean": float(gain.mean()),
            "kalman_gain_min": float(gain.min()),
            "kalman_gain_max": float(gain.max()),
        }

    def fit(
        self,
        model_name: TemporalModelName,
        fold_id: str,
        seed: int,
        *,
        sample_limit: int | None = None,
        max_epochs: int | None = None,
        artifact_suffix: str | None = None,
    ) -> TemporalRunResult:
        if seed not in self.protocol.run["seeds"]:
            raise ValueError("seed is not frozen in E1.5")
        started = time.perf_counter()
        _set_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        fold = self.stage0.for_fold(fold_id)
        train = ForecastFeatureDataset(
            fold.forecast_samples("train"),
            self.feature_store,
            mode=model_name,
            sample_limit=sample_limit,
        )
        evaluation_limit = None if sample_limit is None else max(64, sample_limit // 2)
        validation = ForecastFeatureDataset(
            fold.forecast_samples("validation"),
            self.feature_store,
            mode=model_name,
            sample_limit=evaluation_limit,
        )
        calibration = ForecastFeatureDataset(
            fold.forecast_samples("calibration"),
            self.feature_store,
            mode=model_name,
            sample_limit=evaluation_limit,
        )
        standardizer = TargetStandardizer.fit(train.targets.astype(np.float64))
        config = self.protocol.training[model_name]
        autocast_dtype = self._autocast_dtype(config)
        batch_size = int(config["batch_size"])
        model = self._model(model_name).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["learning_rate"]),
            weight_decay=float(self.protocol.training["weight_decay"]),
        )
        scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.device.type == "cuda" and autocast_dtype == torch.float16,
        )
        loader = self._loader(
            train, batch_size=batch_size, shuffle=True, seed=seed
        )
        maximum_epochs = int(
            max_epochs if max_epochs is not None else self.protocol.training["max_epochs"]
        )
        patience = int(self.protocol.training["early_stopping_patience"])
        minimum_delta = float(self.protocol.training["early_stopping_min_delta"])
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = -1
        best_crps = float("inf")
        stale = 0
        history = []
        for epoch in range(1, maximum_epochs + 1):
            model.train()
            loss_sum = 0.0
            seen = 0
            for features, targets_N, _ in loader:
                features = features.to(self.device, non_blocking=True)
                targets = (
                    targets_N.to(self.device).float() - standardizer.mean_N
                ) / standardizer.scale_N
                mask = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=autocast_dtype,
                    enabled=self.device.type == "cuda",
                ):
                    location, scale = model(features, mask)
                    loss = gaussian_nll(location.float(), scale.float(), targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradients = [
                    parameter.grad
                    for parameter in model.parameters()
                    if parameter.grad is not None
                ]
                if not gradients or not all(bool(torch.isfinite(value).all()) for value in gradients):
                    raise RuntimeError(f"{model_name} produced a non-finite gradient")
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(self.protocol.training["gradient_clip_norm"]),
                )
                scaler.step(optimizer)
                scaler.update()
                count = int(targets.numel())
                loss_sum += float(loss.detach()) * count
                seen += count
            prediction, order = self._predict(
                model,
                validation,
                standardizer,
                batch_size=batch_size,
                autocast_dtype=autocast_dtype,
            )
            crps = float(prediction.crps(validation.targets[order]).mean())
            history.append(
                {
                    "epoch": epoch,
                    "train_standardized_constant_free_nll": loss_sum / seen,
                    "validation_crps": crps,
                }
            )
            if crps < best_crps - minimum_delta:
                best_crps = crps
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is None:
            raise RuntimeError(f"{model_name} did not produce a checkpoint")
        suffix = f"_{artifact_suffix}" if artifact_suffix else ""
        model_id = f"e1-{model_name}-{fold_id}-seed{seed}{suffix.replace('_', '-')}"
        artifact_dir = (
            self.project_root
            / self.protocol.run["artifact_root"]
            / "models"
            / model_name
            / fold_id
            / f"seed_{seed}{suffix}"
        )
        artifact_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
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
            },
            artifact_dir / "best.pt",
        )
        restored = self._model(model_name).to(self.device)
        checkpoint = torch.load(
            artifact_dir / "best.pt", map_location=self.device, weights_only=True
        )
        restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
        checkpoint_exact = all(
            torch.equal(restored.state_dict()[name], value)
            for name, value in best_state.items()
        )
        if not checkpoint_exact:
            raise RuntimeError(f"{model_name} checkpoint restore changed parameters")
        raw_validation, validation_order = self._predict(
            restored,
            validation,
            standardizer,
            batch_size=batch_size,
            autocast_dtype=autocast_dtype,
        )
        raw_calibration, calibration_order = self._predict(
            restored,
            calibration,
            standardizer,
            batch_size=batch_size,
            autocast_dtype=autocast_dtype,
        )
        validation_metrics = self.evaluator.evaluate(
            raw_validation, validation.targets[validation_order]
        )
        calibration_metrics = self.evaluator.evaluate(
            raw_calibration, calibration.targets[calibration_order]
        )
        pq.write_table(
            self._prediction_table(
                validation,
                raw_validation,
                validation_order,
                model_id=model_id,
                fold_id=fold_id,
            ),
            artifact_dir / "validation_raw.parquet",
            compression="zstd",
        )
        pq.write_table(
            self._prediction_table(
                calibration,
                raw_calibration,
                calibration_order,
                model_id=model_id,
                fold_id=fold_id,
            ),
            artifact_dir / "calibration_raw.parquet",
            compression="zstd",
        )
        diagnostics: dict[str, Any] = {
            "finite": bool(
                np.isfinite(raw_validation.location).all()
                and np.isfinite(raw_validation.scale).all()
            ),
            "checkpoint_restore_exact": checkpoint_exact,
        }
        for transform in ("repeat_last", "reverse"):
            transformed, transformed_order = self._predict(
                restored,
                validation,
                standardizer,
                batch_size=batch_size,
                transform=transform,
                autocast_dtype=autocast_dtype,
            )
            diagnostics[f"temporal_{transform}"] = dict(
                self.evaluator.evaluate(
                    transformed, validation.targets[transformed_order]
                ).metrics
            )
        if model_name == "visual_rkn":
            diagnostics["belief_state"] = self._rkn_diagnostics(
                restored, validation, batch_size=batch_size
            )
        peak_allocated = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda"
            else 0
        )
        peak_reserved = (
            int(torch.cuda.max_memory_reserved(self.device))
            if self.device.type == "cuda"
            else 0
        )
        diagnostics["peak_cuda_allocated_bytes"] = peak_allocated
        diagnostics["peak_cuda_reserved_bytes"] = peak_reserved
        _write_json(artifact_dir / "training_history.json", {"epochs": history})
        _write_json(
            artifact_dir / "metrics.json",
            {
                "raw_validation": dict(validation_metrics.metrics),
                "raw_calibration": dict(calibration_metrics.metrics),
                "diagnostics": diagnostics,
                "best_epoch": best_epoch,
                "selection_metric": "validation_crps",
                "calibration_was_used_for_selection": False,
            },
        )
        _write_json(
            artifact_dir / "calibration.json",
            {
                "method": "none",
                "reason": "raw_primary_after_e1_3_dispersion_failure",
                "calibration_split_use": "raw_diagnostic_only",
            },
        )
        write_run_record(
            artifact_dir / "run.json",
            build_run_record(
                self.protocol,
                project_root=self.project_root,
                fold_id=fold_id,
                model_configuration={
                    "family": model_name,
                    "distribution": "gaussian",
                    "feature_encoder_fingerprint": self.feature_store.cache.metadata[
                        "encoder_fingerprint"
                    ],
                    "target_standardizer": asdict(standardizer),
                    "sample_limit": sample_limit,
                    "autocast_dtype": config["autocast_dtype"],
                },
                seed=seed,
                run_id=model_id,
            ),
        )
        result = TemporalRunResult(
            model_name=model_name,
            model_id=model_id,
            fold_id=fold_id,
            seed=seed,
            artifact_dir=str(artifact_dir),
            best_epoch=best_epoch,
            validation_crps_raw=float(validation_metrics.metrics["crps"]),
            elapsed_seconds=time.perf_counter() - started,
            peak_cuda_allocated_bytes=peak_allocated,
            peak_cuda_reserved_bytes=peak_reserved,
        )
        _write_json(artifact_dir / "result.json", asdict(result))
        return result
