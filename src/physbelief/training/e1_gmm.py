"""Matched E1.4b Temporal GRU + K-component Gaussian mixture training."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from physbelief.data.dataset import Stage0Dataset
from physbelief.evaluation import ProbabilisticRegressionEvaluator
from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models import GaussianMixtureDistribution
from physbelief.models.visual import (
    TemporalGRUGaussianMixture,
    gaussian_mixture_nll,
)

from .batches import TargetStandardizer
from .e1_visual import _set_seed, _write_json
from .forecast_data import ForecastFeatureDataset, FrameFeatureStore


@dataclass(frozen=True)
class GMMRunResult:
    model_name: str
    model_id: str
    fold_id: str
    seed: int
    components: int
    artifact_dir: str
    best_epoch: int
    validation_crps_raw: float
    validation_nll_raw: float
    elapsed_seconds: float
    epochs_completed: int
    optimizer_steps: int
    skipped_nonfinite_gradient_steps: int
    stop_reason: str


class E1GMMTrainer:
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
        allowed_statuses = {
            "e1_4b_gmm_protocol_v1_frozen",
            "t1_2_2a_gmm_protocol_v1_frozen",
        }
        if protocol.status not in allowed_statuses:
            raise ValueError("GMM training requires an approved frozen protocol")
        self.project_root = Path(project_root).resolve()
        self.protocol = protocol
        self.feature_store = feature_store
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("E1.4b requested CUDA, but CUDA is unavailable")
        self.stage0 = data_source or Stage0Dataset(project_root, raw_data_root)
        self.evaluator = ProbabilisticRegressionEvaluator(
            tuple(float(value) for value in protocol.evaluation["intervals"])
        )

    @property
    def components(self) -> int:
        return int(self.protocol.model["components"])

    def _model(self) -> TemporalGRUGaussianMixture:
        config = self.protocol.model["temporal_gru"]
        return TemporalGRUGaussianMixture(
            self.feature_store.feature_dim,
            int(config["hidden_dimension"]),
            int(config["layers"]),
            dropout=float(config["dropout"]),
            head_hidden_dimension=int(config["head_hidden_dimension"]),
            components=self.components,
            minimum_scale=float(self.protocol.model["minimum_standardized_scale"]),
        )

    def _loader(
        self,
        dataset: ForecastFeatureDataset,
        *,
        shuffle: bool,
        seed: int,
    ) -> DataLoader:
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=int(self.protocol.training["batch_size"]),
            shuffle=shuffle,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
            generator=generator,
        )

    def _predict(
        self,
        model: TemporalGRUGaussianMixture,
        dataset: ForecastFeatureDataset,
        standardizer: TargetStandardizer,
    ) -> tuple[GaussianMixtureDistribution, np.ndarray]:
        weights: list[np.ndarray] = []
        locations: list[np.ndarray] = []
        scales: list[np.ndarray] = []
        indices: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for features, _, batch_indices in self._loader(
                dataset, shuffle=False, seed=0
            ):
                features = features.to(self.device, non_blocking=True)
                mask = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.device.type == "cuda",
                ):
                    batch_weights, batch_locations, batch_scales = model(features, mask)
                weights.append(batch_weights.float().cpu().numpy())
                locations.append(batch_locations.float().cpu().numpy())
                scales.append(batch_scales.float().cpu().numpy())
                indices.append(np.asarray(batch_indices, dtype=np.int64))
        weight_array = np.concatenate(weights).astype(np.float64)
        weight_array /= weight_array.sum(axis=1, keepdims=True)
        location_array = np.concatenate(locations).astype(np.float64)
        scale_array = np.concatenate(scales).astype(np.float64)
        if not (
            np.isfinite(weight_array).all()
            and np.isfinite(location_array).all()
            and np.isfinite(scale_array).all()
        ):
            raise RuntimeError("GMM prediction contains a non-finite parameter")
        if np.any(scale_array <= 0.0):
            raise RuntimeError("GMM prediction contains a non-positive scale")
        location_N = location_array * standardizer.scale_N + standardizer.mean_N
        scale_N = scale_array * standardizer.scale_N
        return (
            GaussianMixtureDistribution(weight_array, location_N, scale_N),
            np.concatenate(indices),
        )

    def _prediction_table(
        self,
        dataset: ForecastFeatureDataset,
        predictions: GaussianMixtureDistribution,
        order: np.ndarray,
        *,
        model_id: str,
        fold_id: str,
    ) -> pa.Table:
        targets = dataset.targets[order].astype(np.float64)
        crps = predictions.crps(targets)
        nll = -predictions.log_prob(targets)
        median = predictions.median
        negative_mass = predictions.cdf(0.0)
        output = []
        for position, dataset_index in enumerate(order):
            metadata = dataset.metadata(int(dataset_index))
            output.append(
                {
                    **metadata,
                    "source_id": metadata.get("source_id", metadata["sample_id"]),
                    "model_fold_id": fold_id,
                    "model_id": model_id,
                    "calibrated": False,
                    "calibration_id": None,
                    "distribution": "gaussian_mixture",
                    "components": predictions.components,
                    "component_weights": predictions.weights[position].tolist(),
                    "component_locations_N": predictions.component_locations[
                        position
                    ].tolist(),
                    "component_scales_N": predictions.component_scales[position].tolist(),
                    "mean_N": float(predictions.mean[position]),
                    "median_N": float(median[position]),
                    "variance_N2": float(predictions.variance[position]),
                    "crps": float(crps[position]),
                    "absolute_error": float(abs(median[position] - targets[position])),
                    "nll": float(nll[position]),
                    "negative_mass": float(negative_mass[position]),
                }
            )
        return pa.Table.from_pylist(output)

    def _diagnostics(self, predictions: GaussianMixtureDistribution) -> dict[str, Any]:
        weights = predictions.weights
        scales = predictions.component_scales
        safe_weights = np.clip(weights, 1e-15, 1.0)
        entropy = -np.sum(weights * np.log(safe_weights), axis=1)
        maximum_weight = np.max(weights, axis=1)
        weighted_location_variance = np.sum(
            weights
            * np.square(predictions.component_locations - predictions.mean[:, None]),
            axis=1,
        )
        return {
            "finite": bool(
                np.isfinite(weights).all()
                and np.isfinite(predictions.component_locations).all()
                and np.isfinite(scales).all()
            ),
            "weight_sum_max_error": float(np.max(np.abs(weights.sum(axis=1) - 1.0))),
            "mean_entropy": float(entropy.mean()),
            "mean_effective_components": float(np.exp(entropy).mean()),
            "mean_maximum_weight": float(maximum_weight.mean()),
            "p95_maximum_weight": float(np.quantile(maximum_weight, 0.95)),
            "dominant_weight_gt_0_95_fraction": float(np.mean(maximum_weight > 0.95)),
            "mean_active_components_gt_0_05": float(np.mean(np.sum(weights > 0.05, axis=1))),
            "mean_component_weights": weights.mean(axis=0).tolist(),
            "component_scale_min_N": float(scales.min()),
            "component_scale_p01_N": float(np.quantile(scales, 0.01)),
            "component_scale_median_N": float(np.median(scales)),
            "component_scale_p99_N": float(np.quantile(scales, 0.99)),
            "component_scale_max_N": float(scales.max()),
            "mean_between_component_variance_N2": float(
                weighted_location_variance.mean()
            ),
        }

    def fit(
        self,
        fold_id: str,
        seed: int,
        *,
        sample_limit: int | None = None,
        max_epochs: int | None = None,
        artifact_suffix: str | None = None,
    ) -> GMMRunResult:
        if seed not in self.protocol.run["seeds"]:
            raise ValueError("seed is not frozen in the GMM protocol")
        started = time.perf_counter()
        _set_seed(seed)
        fold = self.stage0.for_fold(fold_id)
        train_table = fold.forecast_samples("train")
        validation_table = fold.forecast_samples("validation")
        calibration_table = fold.forecast_samples("calibration")
        train_dataset = ForecastFeatureDataset(
            train_table,
            self.feature_store,
            mode="temporal_gru",
            sample_limit=sample_limit,
        )
        evaluation_limit = None if sample_limit is None else max(64, sample_limit // 2)
        validation_dataset = ForecastFeatureDataset(
            validation_table,
            self.feature_store,
            mode="temporal_gru",
            sample_limit=evaluation_limit,
        )
        calibration_dataset = ForecastFeatureDataset(
            calibration_table,
            self.feature_store,
            mode="temporal_gru",
            sample_limit=evaluation_limit,
        )
        standardizer = TargetStandardizer.fit(train_dataset.targets.astype(np.float64))
        model = self._model().to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(self.protocol.training["learning_rate"]),
            weight_decay=float(self.protocol.training["weight_decay"]),
        )
        scaler = torch.amp.GradScaler(
            self.device.type, enabled=self.device.type == "cuda"
        )
        train_loader = self._loader(train_dataset, shuffle=True, seed=seed)
        maximum_epochs = int(
            max_epochs if max_epochs is not None else self.protocol.training["max_epochs"]
        )
        patience = int(self.protocol.training["early_stopping_patience"])
        minimum_delta = float(self.protocol.training["early_stopping_min_delta"])
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = -1
        best_crps = float("inf")
        stale_epochs = 0
        optimizer_steps = 0
        attempted_steps = 0
        skipped_nonfinite_gradient_steps = 0
        nonfinite_gradient_count = 0
        maximum_preclip_gradient_norm = 0.0
        scaler_initial_scale = float(scaler.get_scale())
        scaler_minimum_scale = scaler_initial_scale
        scaler_maximum_scale = scaler_initial_scale
        skip_events: list[dict[str, Any]] = []
        stop_reason = "maximum_epochs_completed"
        history: list[dict[str, Any]] = []
        for epoch in range(1, maximum_epochs + 1):
            model.train()
            loss_sum = 0.0
            seen = 0
            epoch_attempted_steps = 0
            epoch_optimizer_steps = 0
            epoch_skipped_steps = 0
            epoch_maximum_preclip_gradient_norm = 0.0
            for features, targets_N, _ in train_loader:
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
                    weights, locations, scales = model(features, mask)
                    loss = gaussian_mixture_nll(
                        weights.float(), locations.float(), scales.float(), targets
                    )
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("GMM training produced a non-finite loss")
                if not (
                    bool(torch.isfinite(weights).all())
                    and bool(torch.isfinite(locations).all())
                    and bool(torch.isfinite(scales).all())
                    and bool((scales > 0).all())
                ):
                    raise RuntimeError("GMM training produced an invalid distribution")
                scale_before = float(scaler.get_scale())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                attempted_steps += 1
                epoch_attempted_steps += 1
                nonfinite_parameters = [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.grad is not None
                    and not bool(torch.isfinite(parameter.grad).all())
                ]
                if nonfinite_parameters:
                    nonfinite_gradient_count += 1
                    skipped_nonfinite_gradient_steps += 1
                    epoch_skipped_steps += 1
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = float(scaler.get_scale())
                    scaler_minimum_scale = min(scaler_minimum_scale, scale_after)
                    scaler_maximum_scale = max(scaler_maximum_scale, scale_after)
                    skip_events.append(
                        {
                            "epoch": epoch,
                            "attempted_step": attempted_steps,
                            "scale_before": scale_before,
                            "scale_after": scale_after,
                            "nonfinite_parameter_groups": sorted(
                                {name.split(".", maxsplit=1)[0] for name in nonfinite_parameters}
                            ),
                        }
                    )
                    count = int(targets.numel())
                    loss_sum += float(loss.detach()) * count
                    seen += count
                    continue
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(self.protocol.training["gradient_clip_norm"]),
                )
                if not bool(torch.isfinite(gradient_norm)):
                    raise RuntimeError("GMM training produced a non-finite gradient norm")
                gradient_norm_value = float(gradient_norm.detach())
                epoch_maximum_preclip_gradient_norm = max(
                    epoch_maximum_preclip_gradient_norm, gradient_norm_value
                )
                maximum_preclip_gradient_norm = max(
                    maximum_preclip_gradient_norm, gradient_norm_value
                )
                scaler.step(optimizer)
                scaler.update()
                scale_after = float(scaler.get_scale())
                scaler_minimum_scale = min(scaler_minimum_scale, scale_after)
                scaler_maximum_scale = max(scaler_maximum_scale, scale_after)
                optimizer_steps += 1
                epoch_optimizer_steps += 1
                count = int(targets.numel())
                loss_sum += float(loss.detach()) * count
                seen += count
            validation_prediction, validation_order = self._predict(
                model, validation_dataset, standardizer
            )
            validation_target = validation_dataset.targets[validation_order]
            validation_crps = float(validation_prediction.crps(validation_target).mean())
            history.append(
                {
                    "epoch": epoch,
                    "train_standardized_constant_free_mixture_nll": loss_sum / seen,
                    "validation_crps": validation_crps,
                    "attempted_steps": epoch_attempted_steps,
                    "optimizer_steps": epoch_optimizer_steps,
                    "skipped_nonfinite_gradient_steps": epoch_skipped_steps,
                    "maximum_preclip_gradient_norm": (
                        epoch_maximum_preclip_gradient_norm
                    ),
                    "grad_scaler_scale_end": float(scaler.get_scale()),
                }
            )
            if validation_crps < best_crps - minimum_delta:
                best_crps = validation_crps
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    stop_reason = "early_stopping_patience_exhausted"
                    break
        if best_state is None:
            raise RuntimeError("E1.4b training did not produce a checkpoint")

        suffix = f"_{artifact_suffix}" if artifact_suffix else ""
        model_name = f"temporal_gru_gmm_k{self.components}"
        model_prefix = str(self.protocol.run.get("model_id_prefix", "e1"))
        model_id = (
            f"{model_prefix}-{model_name}-{fold_id}-seed{seed}"
            f"{suffix.replace('_', '-')}"
        )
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
                "components": self.components,
                "best_epoch": best_epoch,
                "model_state_dict": best_state,
                "target_standardizer": asdict(standardizer),
                "feature_encoder_fingerprint": self.feature_store.cache.metadata[
                    "encoder_fingerprint"
                ],
            },
            artifact_dir / "best.pt",
        )
        checkpoint = torch.load(
            artifact_dir / "best.pt", map_location=self.device, weights_only=True
        )
        restored = self._model().to(self.device)
        restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
        checkpoint_restore_exact = all(
            torch.equal(restored.state_dict()[name], value)
            for name, value in best_state.items()
        )
        if not checkpoint_restore_exact:
            raise RuntimeError("checkpoint restore changed GMM model parameters")
        validation_prediction, validation_order = self._predict(
            restored, validation_dataset, standardizer
        )
        calibration_prediction, calibration_order = self._predict(
            restored, calibration_dataset, standardizer
        )
        validation_metrics = self.evaluator.evaluate(
            validation_prediction, validation_dataset.targets[validation_order]
        )
        calibration_metrics = self.evaluator.evaluate(
            calibration_prediction, calibration_dataset.targets[calibration_order]
        )
        pq.write_table(
            self._prediction_table(
                validation_dataset,
                validation_prediction,
                validation_order,
                model_id=model_id,
                fold_id=fold_id,
            ),
            artifact_dir / "validation_raw.parquet",
            compression="zstd",
        )
        pq.write_table(
            self._prediction_table(
                calibration_dataset,
                calibration_prediction,
                calibration_order,
                model_id=model_id,
                fold_id=fold_id,
            ),
            artifact_dir / "calibration_raw.parquet",
            compression="zstd",
        )
        diagnostics = self._diagnostics(validation_prediction)
        diagnostics["checkpoint_restore_exact"] = checkpoint_restore_exact
        diagnostics["training_numerics"] = {
            "nonfinite_loss_count": 0,
            "nonfinite_gradient_count": nonfinite_gradient_count,
            "nonfinite_prediction_count": 0,
            "attempted_steps": attempted_steps,
            "optimizer_steps": optimizer_steps,
            "skipped_nonfinite_gradient_steps": skipped_nonfinite_gradient_steps,
            "maximum_preclip_gradient_norm": maximum_preclip_gradient_norm,
            "grad_scaler_enabled": self.device.type == "cuda",
            "autocast_dtype": "float16" if self.device.type == "cuda" else "disabled",
            "grad_scaler_initial_scale": scaler_initial_scale,
            "grad_scaler_final_scale": float(scaler.get_scale()),
            "grad_scaler_minimum_scale": scaler_minimum_scale,
            "grad_scaler_maximum_scale": scaler_maximum_scale,
            "skip_events": skip_events,
        }
        _write_json(
            artifact_dir / "training_history.json",
            {"epochs": history, "skip_events": skip_events},
        )
        _write_json(
            artifact_dir / "metrics.json",
            {
                "raw_validation": dict(validation_metrics.metrics),
                "raw_calibration": dict(calibration_metrics.metrics),
                "diagnostics": diagnostics,
                "best_epoch": best_epoch,
                "epochs_completed": len(history),
                "stop_reason": stop_reason,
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
        result = GMMRunResult(
            model_name=model_name,
            model_id=model_id,
            fold_id=fold_id,
            seed=seed,
            components=self.components,
            artifact_dir=str(artifact_dir),
            best_epoch=best_epoch,
            validation_crps_raw=float(validation_metrics.metrics["crps"]),
            validation_nll_raw=float(validation_metrics.metrics["mean_nll"]),
            elapsed_seconds=time.perf_counter() - started,
            epochs_completed=len(history),
            optimizer_steps=optimizer_steps,
            skipped_nonfinite_gradient_steps=skipped_nonfinite_gradient_steps,
            stop_reason=stop_reason,
        )
        _write_json(artifact_dir / "result.json", asdict(result))
        write_run_record(
            artifact_dir / "run.json",
            build_run_record(
                self.protocol,
                project_root=self.project_root,
                fold_id=fold_id,
                model_configuration={
                    "family": model_name,
                    "distribution": "gaussian_mixture",
                    "components": self.components,
                    "matched_gaussian_family": "temporal_gru",
                    "feature_encoder_fingerprint": self.feature_store.cache.metadata[
                        "encoder_fingerprint"
                    ],
                    "target_standardizer": asdict(standardizer),
                    "sample_limit": sample_limit,
                    "autocast_dtype": "float16"
                    if self.device.type == "cuda"
                    else "disabled",
                },
                seed=seed,
                run_id=model_id,
            ),
        )
        return result
