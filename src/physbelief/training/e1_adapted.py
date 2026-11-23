"""E1.5a partial DINOv2 adaptation with dense cutoff-safe RGB windows."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief.data.dataset import Stage0Dataset
from physbelief.evaluation import ProbabilisticRegressionEvaluator
from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models import NormalDistribution
from physbelief.models.visual import AdaptedTemporalGRUGaussian, gaussian_nll
from physbelief.vision.adaptation import PartialDinoV2Backbone
from physbelief.vision.cli import load_feature_config
from physbelief.vision.dinov2 import DinoV2Config

from .batches import TargetStandardizer
from .e1_visual import _set_seed, _write_json
from .raw_forecast import RawForecastDataset


@dataclass(frozen=True)
class AdaptedRunResult:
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
    encoded_frame_count: int
    optimizer_steps: int
    epochs_completed: int
    attempted_steps: int
    skipped_nonfinite_gradient_steps: int
    stop_reason: str


def _parameter_hash(model: torch.nn.Module, names: tuple[str, ...]) -> str:
    selected = set(names)
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name in selected:
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().float().cpu().numpy().tobytes())
    if not selected:
        raise ValueError("parameter hash requires at least one named parameter")
    return digest.hexdigest()


def _stable_gradient_norm(parameters: Any) -> float:
    squared_sum = 0.0
    found = False
    for parameter in parameters:
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        if not bool(torch.isfinite(gradient).all()):
            raise RuntimeError("E1.5a produced a non-finite gradient")
        squared_sum += float(torch.square(gradient.double()).sum().cpu())
        found = True
    if not found:
        raise RuntimeError("E1.5a produced no gradient for a trainable model section")
    return float(np.sqrt(squared_sum))


class E1AdaptedTrainer:
    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path,
        protocol: ExperimentProtocol,
        *,
        device: str = "cuda",
        data_source: Any | None = None,
    ) -> None:
        if protocol.status not in {
            "e1_5_0_resource_pilot",
            "e1_5_protocol_v1_frozen",
            "t1_2_2b_adapted_protocol_v1_frozen",
        }:
            raise ValueError("adapted training requires the E1.5 pilot or frozen protocol")
        self.project_root = Path(project_root).resolve()
        self.raw_data_root = Path(raw_data_root).resolve()
        self.protocol = protocol
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("E1.5a requested CUDA, but CUDA is unavailable")
        self.stage0 = data_source or Stage0Dataset(self.project_root, self.raw_data_root)
        self.evaluator = ProbabilisticRegressionEvaluator(
            tuple(float(value) for value in protocol.evaluation["intervals"])
        )
        feature_config_path = Path(protocol.input["encoder_config"])
        if not feature_config_path.is_absolute():
            feature_config_path = self.project_root / feature_config_path
        feature_config = load_feature_config(feature_config_path)
        dino = DinoV2Config.from_mapping(
            feature_config["encoder"], Path(feature_config["_project_root"])
        )
        self.dino_config = replace(dino, device=str(self.device))

    @property
    def model_config(self) -> dict[str, Any]:
        return dict(self.protocol.model["adapted_gru"])

    @property
    def training_config(self) -> dict[str, Any]:
        return dict(self.protocol.training["adapted_gru"])

    @property
    def autocast_dtype(self) -> torch.dtype:
        value = self.training_config["autocast_dtype"]
        if value == "bfloat16":
            return torch.bfloat16
        if value == "float16":
            return torch.float16
        raise ValueError(f"unsupported E1.5a autocast dtype: {value}")

    def _model(self) -> AdaptedTemporalGRUGaussian:
        config = self.model_config
        backbone = PartialDinoV2Backbone(
            self.dino_config,
            trainable_blocks=int(config["trainable_final_blocks"]),
        )
        return AdaptedTemporalGRUGaussian(
            backbone,
            int(config["feature_dimension"]),
            int(config["hidden_dimension"]),
            int(config["layers"]),
            dropout=float(config["dropout"]),
            head_hidden_dimension=int(config["head_hidden_dimension"]),
            minimum_scale=float(self.protocol.model["minimum_standardized_scale"]),
        ).to(self.device)

    @property
    def adaptation_input_mode(self) -> str:
        return "authorized_raw_rgb"

    @property
    def adaptation_source_fingerprint(self) -> str:
        return self.dino_config.weights_sha256

    def _dataset(
        self, table: pa.Table, *, sample_limit: int | None
    ) -> RawForecastDataset:
        config = self.training_config
        return RawForecastDataset(
            self.stage0,
            table,
            resize_shorter_edge=self.dino_config.resize_shorter_edge,
            crop_size=self.dino_config.crop_size,
            decode_workers=int(config["decode_workers"]),
            preprocess_workers=int(config["preprocess_workers"]),
            sample_limit=sample_limit,
        )

    def _predict(
        self,
        model: AdaptedTemporalGRUGaussian,
        dataset: RawForecastDataset,
        standardizer: TargetStandardizer,
    ) -> tuple[NormalDistribution, np.ndarray, int]:
        locations = np.empty(len(dataset), dtype=np.float64)
        scales = np.empty(len(dataset), dtype=np.float64)
        assigned = np.zeros(len(dataset), dtype=bool)
        encoded_frames = 0
        encoder_batch_size = int(
            self.training_config["evaluation_encoder_batch_size"]
        )
        model.eval()
        with torch.inference_mode():
            for sequence in dataset.iter_sequences(shuffle=False, seed=0):
                feature_parts: list[torch.Tensor] = []
                for start in range(0, sequence.frames.size, encoder_batch_size):
                    frame_inputs = sequence.pixels[start : start + encoder_batch_size]
                    if not frame_inputs.flags.writeable:
                        frame_inputs = np.array(frame_inputs, copy=True)
                    pixels = torch.from_numpy(frame_inputs).to(
                        self.device, non_blocking=True
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=self.autocast_dtype,
                        enabled=self.device.type == "cuda",
                    ):
                        feature_parts.append(model.encode_frames(pixels).float())
                    encoded_frames += int(pixels.shape[0])
                features = torch.cat(feature_parts, dim=0)
                for start in range(0, len(sequence.rows), 512):
                    rows = sequence.rows[start : start + 512]
                    history_positions = []
                    indices = []
                    for row in rows:
                        first = int(np.searchsorted(sequence.frames, row["history_start_frame"]))
                        positions = np.arange(first, first + 16, dtype=np.int64)
                        if int(sequence.frames[positions[-1]]) != int(row["cutoff_frame"]):
                            raise RuntimeError("adapted evaluation history exceeds its cutoff")
                        history_positions.append(positions)
                        indices.append(int(row["dataset_index"]))
                    positions_tensor = torch.as_tensor(
                        np.stack(history_positions), device=self.device
                    )
                    histories = features[positions_tensor]
                    mask = torch.ones(
                        histories.shape[:2], dtype=torch.bool, device=self.device
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=self.autocast_dtype,
                        enabled=self.device.type == "cuda",
                    ):
                        batch_location, batch_scale = model.temporal(histories, mask)
                    batch_indices = np.asarray(indices, dtype=np.int64)
                    locations[batch_indices] = batch_location.float().cpu().numpy()
                    scales[batch_indices] = batch_scale.float().cpu().numpy()
                    assigned[batch_indices] = True
        if not assigned.all():
            raise RuntimeError("adapted prediction did not cover every forecast sample")
        location_N, scale_N = standardizer.inverse_distribution(locations, scales)
        return NormalDistribution(location_N, scale_N), np.arange(len(dataset)), encoded_frames

    @staticmethod
    def _prediction_table(
        dataset: RawForecastDataset,
        predictions: NormalDistribution,
        *,
        model_id: str,
        fold_id: str,
    ) -> pa.Table:
        targets = dataset.targets.astype(np.float64)
        crps = predictions.crps(targets)
        nll = -predictions.log_prob(targets)
        negative_mass = predictions.cdf(0.0)
        rows = []
        for index in range(len(dataset)):
            metadata = dataset.metadata(index)
            rows.append(
                {
                    **metadata,
                    "target_force_N": float(targets[index]),
                    "source_id": metadata.get("source_id", metadata["sample_id"]),
                    "model_fold_id": fold_id,
                    "model_id": model_id,
                    "calibrated": False,
                    "calibration_id": None,
                    "distribution": "gaussian",
                    "location_N": float(predictions.location[index]),
                    "scale_N": float(predictions.scale[index]),
                    "median_N": float(predictions.median[index]),
                    "crps": float(crps[index]),
                    "absolute_error": float(abs(predictions.median[index] - targets[index])),
                    "nll": float(nll[index]),
                    "negative_mass": float(negative_mass[index]),
                }
            )
        return pa.Table.from_pylist(rows)

    def fit(
        self,
        fold_id: str,
        seed: int,
        *,
        sample_limit: int | None = None,
        max_epochs: int | None = None,
        artifact_suffix: str | None = None,
    ) -> AdaptedRunResult:
        if seed not in self.protocol.run["seeds"]:
            raise ValueError("seed is not frozen in the E1.5 protocol")
        started = time.perf_counter()
        _set_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        fold = self.stage0.for_fold(fold_id)
        train = self._dataset(fold.forecast_samples("train"), sample_limit=sample_limit)
        evaluation_limit = None if sample_limit is None else max(64, sample_limit // 2)
        validation = self._dataset(
            fold.forecast_samples("validation"), sample_limit=evaluation_limit
        )
        calibration = self._dataset(
            fold.forecast_samples("calibration"), sample_limit=evaluation_limit
        )
        standardizer = TargetStandardizer.fit(train.targets.astype(np.float64))
        model = self._model()
        backbone = model.backbone
        trainable_backbone_names = tuple(
            f"backbone.{name}" for name in backbone.trainable_parameter_names
        )
        frozen_backbone_names = tuple(
            f"backbone.{name}" for name in backbone.frozen_parameter_names
        )
        frozen_before = (
            _parameter_hash(model, frozen_backbone_names)
            if frozen_backbone_names
            else "not_applicable_prefix_cache"
        )
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": list(backbone.trainable_backbone_parameters()),
                    "lr": float(self.training_config["encoder_learning_rate"]),
                },
                {
                    "params": model.temporal.parameters(),
                    "lr": float(self.training_config["predictor_learning_rate"]),
                },
            ],
            weight_decay=float(self.protocol.training["weight_decay"]),
        )
        scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.device.type == "cuda"
            and self.autocast_dtype == torch.float16,
        )
        maximum_epochs = int(
            max_epochs if max_epochs is not None else self.protocol.training["max_epochs"]
        )
        patience = int(self.protocol.training["early_stopping_patience"])
        minimum_delta = float(self.protocol.training["early_stopping_min_delta"])
        block_size = int(self.training_config["window_block_size"])
        if int(self.training_config["gradient_accumulation_blocks"]) != 1:
            raise ValueError("E1.5a v1 currently freezes gradient accumulation at one block")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = -1
        best_crps = float("inf")
        stale_epochs = 0
        history: list[dict[str, Any]] = []
        total_encoded_frames = 0
        optimizer_steps = 0
        attempted_steps = 0
        skipped_nonfinite_gradient_steps = 0
        maximum_preclip_gradient_norm = 0.0
        stop_reason = "maximum_epochs_completed"
        first_backbone_gradient_norm: float | None = None
        first_predictor_gradient_norm: float | None = None
        for epoch in range(1, maximum_epochs + 1):
            model.train()
            loss_sum = 0.0
            seen = 0
            epoch_frames = 0
            epoch_steps = 0
            epoch_attempted_steps = 0
            epoch_maximum_preclip_gradient_norm = 0.0
            for block in train.iter_window_blocks(
                block_size=block_size, shuffle=True, seed=seed + epoch
            ):
                pixels = torch.from_numpy(block.pixels).to(self.device, non_blocking=True)
                positions = torch.from_numpy(block.window_positions).to(
                    self.device, non_blocking=True
                )
                targets = (
                    torch.from_numpy(block.targets).to(self.device) - standardizer.mean_N
                ) / standardizer.scale_N
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype,
                    enabled=self.device.type == "cuda",
                ):
                    location, scale = model(pixels, positions)
                    loss = gaussian_nll(location.float(), scale.float(), targets.float())
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("adapted training produced a non-finite loss")
                if not (
                    bool(torch.isfinite(location).all())
                    and bool(torch.isfinite(scale).all())
                    and bool((scale > 0).all())
                ):
                    raise RuntimeError("adapted training produced an invalid Gaussian")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                attempted_steps += 1
                epoch_attempted_steps += 1
                if first_backbone_gradient_norm is None:
                    first_backbone_gradient_norm = _stable_gradient_norm(
                        parameter
                        for parameter in backbone.parameters()
                        if parameter.requires_grad
                    )
                    first_predictor_gradient_norm = _stable_gradient_norm(
                        model.temporal.parameters()
                    )
                    if first_backbone_gradient_norm <= 0 or first_predictor_gradient_norm <= 0:
                        raise RuntimeError("E1.5a gradients did not reach both model sections")
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(self.protocol.training["gradient_clip_norm"]),
                )
                if not bool(torch.isfinite(gradient_norm)):
                    raise RuntimeError("adapted training produced a non-finite gradient norm")
                gradient_norm_value = float(gradient_norm.detach())
                maximum_preclip_gradient_norm = max(
                    maximum_preclip_gradient_norm, gradient_norm_value
                )
                epoch_maximum_preclip_gradient_norm = max(
                    epoch_maximum_preclip_gradient_norm, gradient_norm_value
                )
                scaler.step(optimizer)
                scaler.update()
                count = int(targets.numel())
                loss_sum += float(loss.detach()) * count
                seen += count
                epoch_frames += int(pixels.shape[0])
                epoch_steps += 1
            validation_prediction, _, validation_frames = self._predict(
                model, validation, standardizer
            )
            validation_crps = float(
                validation_prediction.crps(validation.targets.astype(np.float64)).mean()
            )
            total_encoded_frames += epoch_frames + validation_frames
            optimizer_steps += epoch_steps
            history.append(
                {
                    "epoch": epoch,
                    "train_standardized_constant_free_nll": loss_sum / seen,
                    "validation_crps": validation_crps,
                    "train_windows": seen,
                    "train_encoded_frames": epoch_frames,
                    "validation_encoded_frames": validation_frames,
                    "optimizer_steps": epoch_steps,
                    "attempted_steps": epoch_attempted_steps,
                    "skipped_nonfinite_gradient_steps": 0,
                    "maximum_preclip_gradient_norm": epoch_maximum_preclip_gradient_norm,
                    "grad_scaler_enabled": bool(scaler.is_enabled()),
                }
            )
            if validation_crps < best_crps - minimum_delta:
                best_crps = validation_crps
                best_epoch = epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    stop_reason = "early_stopping_patience_exhausted"
                    break
        if best_state is None:
            raise RuntimeError("E1.5a did not produce a checkpoint")
        frozen_after = (
            _parameter_hash(model, frozen_backbone_names)
            if frozen_backbone_names
            else "not_applicable_prefix_cache"
        )
        if frozen_after != frozen_before:
            raise RuntimeError("a frozen DINOv2 parameter changed during E1.5a")

        suffix = f"_{artifact_suffix}" if artifact_suffix else ""
        model_name = "adapted_temporal_gru_gaussian"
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
                "best_epoch": best_epoch,
                "model_state_dict": best_state,
                "target_standardizer": asdict(standardizer),
                "encoder_weights_sha256": self.dino_config.weights_sha256,
                "adaptation_input_mode": self.adaptation_input_mode,
                "adaptation_source_fingerprint": self.adaptation_source_fingerprint,
                "trainable_backbone_parameter_names": trainable_backbone_names,
                "frozen_backbone_parameter_hash": frozen_before,
            },
            artifact_dir / "best.pt",
        )
        restored_checkpoint = torch.load(
            artifact_dir / "best.pt", map_location="cpu", weights_only=True
        )
        restored = self._model()
        restored.load_state_dict(restored_checkpoint["model_state_dict"], strict=True)
        checkpoint_restore_exact = all(
            torch.equal(restored.state_dict()[name].cpu(), value)
            for name, value in best_state.items()
        )
        if not checkpoint_restore_exact:
            raise RuntimeError("E1.5a checkpoint restore changed parameters")
        validation_prediction, _, final_validation_frames = self._predict(
            restored, validation, standardizer
        )
        calibration_prediction, _, final_calibration_frames = self._predict(
            restored, calibration, standardizer
        )
        total_encoded_frames += final_validation_frames + final_calibration_frames
        validation_metrics = self.evaluator.evaluate(
            validation_prediction, validation.targets.astype(np.float64)
        )
        calibration_metrics = self.evaluator.evaluate(
            calibration_prediction, calibration.targets.astype(np.float64)
        )
        pq.write_table(
            self._prediction_table(
                validation,
                validation_prediction,
                model_id=model_id,
                fold_id=fold_id,
            ),
            artifact_dir / "validation_raw.parquet",
            compression="zstd",
        )
        pq.write_table(
            self._prediction_table(
                calibration,
                calibration_prediction,
                model_id=model_id,
                fold_id=fold_id,
            ),
            artifact_dir / "calibration_raw.parquet",
            compression="zstd",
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
        diagnostics = {
            "finite": bool(
                np.isfinite(validation_prediction.location).all()
                and np.isfinite(validation_prediction.scale).all()
            ),
            "checkpoint_restore_exact": checkpoint_restore_exact,
            "frozen_backbone_unchanged": frozen_after == frozen_before,
            "first_backbone_gradient_norm": first_backbone_gradient_norm,
            "first_predictor_gradient_norm": first_predictor_gradient_norm,
            "trainable_backbone_parameter_count": int(
                sum(
                    parameter.numel()
                    for parameter in restored.backbone.parameters()
                    if parameter.requires_grad
                )
            ),
            "frozen_backbone_parameter_count": int(
                sum(
                    parameter.numel()
                    for parameter in restored.backbone.parameters()
                    if not parameter.requires_grad
                )
            ),
            "peak_cuda_allocated_bytes": peak_allocated,
            "peak_cuda_reserved_bytes": peak_reserved,
            "encoded_frame_count": total_encoded_frames,
            "optimizer_steps": optimizer_steps,
            "training_numerics": {
                "nonfinite_loss_count": 0,
                "nonfinite_gradient_count": 0,
                "nonfinite_prediction_count": 0,
                "attempted_steps": attempted_steps,
                "optimizer_steps": optimizer_steps,
                "skipped_nonfinite_gradient_steps": skipped_nonfinite_gradient_steps,
                "maximum_preclip_gradient_norm": maximum_preclip_gradient_norm,
                "grad_scaler_enabled": bool(scaler.is_enabled()),
                "autocast_dtype": (
                    str(self.training_config["autocast_dtype"])
                    if self.device.type == "cuda"
                    else "disabled"
                ),
                "grad_scaler_scale_diagnostics": None,
                "skip_events": [],
            },
        }
        _write_json(artifact_dir / "training_history.json", {"epochs": history})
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
        result = AdaptedRunResult(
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
            encoded_frame_count=total_encoded_frames,
            optimizer_steps=optimizer_steps,
            epochs_completed=len(history),
            attempted_steps=attempted_steps,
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
                    "distribution": "gaussian",
                    "encoder_weights_sha256": self.dino_config.weights_sha256,
                    "adaptation_input_mode": self.adaptation_input_mode,
                    "adaptation_source_fingerprint": self.adaptation_source_fingerprint,
                    "trainable_final_blocks": self.model_config[
                        "trainable_final_blocks"
                    ],
                    "trainable_backbone_parameter_names": trainable_backbone_names,
                    "target_standardizer": asdict(standardizer),
                    "window_block_size": block_size,
                    "dense_window_weighting": "uniform",
                    "autocast_dtype": self.training_config["autocast_dtype"],
                    "grad_scaler_enabled": bool(scaler.is_enabled()),
                    "optimizer_groups": {
                        "backbone_tail_learning_rate": float(
                            self.training_config["encoder_learning_rate"]
                        ),
                        "gru_head_learning_rate": float(
                            self.training_config["predictor_learning_rate"]
                        ),
                    },
                    "sample_limit": sample_limit,
                },
                seed=seed,
                run_id=model_id,
            ),
        )
        return result
