"""E1 Prior and Causal Time-only Gaussian baseline fitting."""

from __future__ import annotations

import copy
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import pi
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset

from physbelief.data.dataset import Stage0Dataset
from physbelief.evaluation import ProbabilisticRegressionEvaluator
from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models import NormalDistribution
from physbelief.models.baselines import TimeOnlyGaussian
from physbelief.models.visual import gaussian_nll

from .batches import TargetStandardizer
from .calibration import GaussianDispersionCalibrator
from .e1_visual import _set_seed, _write_json
from .selection import checkpoint_aggregation, episode_macro_mean


@dataclass(frozen=True)
class BaselineRunResult:
    model_name: str
    model_id: str
    fold_id: str
    seed: int
    artifact_dir: str
    best_epoch: int | None
    validation_crps_raw: float
    validation_crps_calibrated: float
    calibration_factor: float
    elapsed_seconds: float


def _targets(table: pa.Table) -> np.ndarray:
    return np.asarray(table["target_force_N"], dtype=np.float64)


def _prediction_table(
    source: pa.Table,
    predictions: NormalDistribution,
    *,
    model_id: str,
    fold_id: str,
    calibrated: bool,
    calibration_id: str | None,
) -> pa.Table:
    rows = source.to_pylist()
    targets = _targets(source)
    crps = predictions.crps(targets)
    nll = -predictions.log_prob(targets)
    negative_mass = predictions.cdf(0.0)
    output = []
    for index, row in enumerate(rows):
        output.append(
            {
                **row,
                "source_id": row.get("source_id", row["sample_id"]),
                "model_fold_id": fold_id,
                "model_id": model_id,
                "calibrated": calibrated,
                "calibration_id": calibration_id,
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
    return pa.Table.from_pylist(output)


class E1BaselineTrainer:
    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path,
        protocol: ExperimentProtocol,
        *,
        device: str = "cuda",
        data_source: Any | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.protocol = protocol
        self.stage0 = data_source or Stage0Dataset(project_root, raw_data_root)
        self.device = torch.device(device)
        self.evaluator = ProbabilisticRegressionEvaluator(
            tuple(float(value) for value in protocol.evaluation["intervals"])
        )
        sequence_rows = pq.read_table(
            self.project_root / "01_preprocessed/sequence_manifest.parquet",
            columns=["participant", "sequence", "first_frame"],
        ).to_pylist()
        self.first_frames = {
            (row["participant"], row["sequence"]): int(row["first_frame"])
            for row in sequence_rows
        }

    def _artifact_dir(self, model_name: str, fold_id: str, seed: int) -> Path:
        return (
            self.project_root
            / self.protocol.run["artifact_root"]
            / "models"
            / model_name
            / fold_id
            / f"seed_{seed}"
        )

    def _model_id(self, model_name: str, fold_id: str, seed: int) -> str:
        prefix = str(self.protocol.run.get("model_id_prefix", "e1"))
        return f"{prefix}-{model_name}-{fold_id}-seed{seed}"

    def _freeze(
        self,
        model_name: str,
        fold_id: str,
        seed: int,
        raw_validation: NormalDistribution,
        raw_calibration: NormalDistribution,
        validation_table: pa.Table,
        calibration_table: pa.Table,
        *,
        parameters: Mapping[str, Any],
        best_epoch: int | None,
        started: float,
    ) -> BaselineRunResult:
        model_id = self._model_id(model_name, fold_id, seed)
        use_dispersion = self.protocol.calibration.get("method") == "gaussian_dispersion_scaling"
        if use_dispersion:
            calibrator = GaussianDispersionCalibrator().fit(
                raw_calibration, _targets(calibration_table)
            )
            calibrated_validation = calibrator.apply(raw_validation)
            calibration_id = f"{model_id}-dispersion-v1"
            calibration_factor = float(calibrator.factor)
        else:
            calibrated_validation = raw_validation
            calibration_id = None
            calibration_factor = 1.0
        raw_metrics = self.evaluator.evaluate(raw_validation, _targets(validation_table))
        calibrated_metrics = self.evaluator.evaluate(
            calibrated_validation, _targets(validation_table)
        )
        artifact_dir = self._artifact_dir(model_name, fold_id, seed)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        tables = [
            (
                "validation_raw.parquet",
                _prediction_table(
                    validation_table,
                    raw_validation,
                    model_id=model_id,
                    fold_id=fold_id,
                    calibrated=False,
                    calibration_id=None,
                ),
            ),
            (
                "calibration_raw.parquet",
                _prediction_table(
                    calibration_table,
                    raw_calibration,
                    model_id=model_id,
                    fold_id=fold_id,
                    calibrated=False,
                    calibration_id=None,
                ),
            ),
        ]
        if use_dispersion:
            tables.append(
                (
                    "validation_calibrated.parquet",
                    _prediction_table(
                        validation_table,
                        calibrated_validation,
                        model_id=model_id,
                        fold_id=fold_id,
                        calibrated=True,
                        calibration_id=calibration_id,
                    ),
                )
            )
        for name, table in tables:
            pq.write_table(table, artifact_dir / name, compression="zstd")
        _write_json(artifact_dir / "parameters.json", dict(parameters))
        _write_json(
            artifact_dir / "calibration.json",
            {
                "calibration_id": calibration_id,
                "method": "gaussian_dispersion_scaling" if use_dispersion else "none",
                "factor": calibration_factor,
                "fit_split": "calibration" if use_dispersion else None,
                "model_selection_access": False,
                "applied": use_dispersion,
            },
        )
        _write_json(
            artifact_dir / "metrics.json",
            {
                "raw_validation": dict(raw_metrics.metrics),
                "calibrated_validation": (
                    dict(calibrated_metrics.metrics) if use_dispersion else None
                ),
                "best_epoch": best_epoch,
                "calibration_was_used_for_selection": False,
            },
        )
        result = BaselineRunResult(
            model_name=model_name,
            model_id=model_id,
            fold_id=fold_id,
            seed=seed,
            artifact_dir=str(artifact_dir),
            best_epoch=best_epoch,
            validation_crps_raw=float(raw_metrics.metrics["crps"]),
            validation_crps_calibrated=float(calibrated_metrics.metrics["crps"]),
            calibration_factor=calibration_factor,
            elapsed_seconds=time.perf_counter() - started,
        )
        _write_json(artifact_dir / "result.json", asdict(result))
        write_run_record(
            artifact_dir / "run.json",
            build_run_record(
                self.protocol,
                project_root=self.project_root,
                fold_id=fold_id,
                model_configuration={"family": model_name, **dict(parameters)},
                seed=seed,
                run_id=model_id,
            ),
        )
        return result

    def fit_prior(self, fold_id: str) -> BaselineRunResult:
        started = time.perf_counter()
        fold = self.stage0.for_fold(fold_id)
        train = fold.forecast_samples("train")
        validation = fold.forecast_samples("validation")
        calibration = fold.forecast_samples("calibration")
        by_sequence: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in train.select(
            ["participant", "sequence", "target_force_N"]
        ).to_pylist():
            by_sequence[(row["participant"], row["sequence"])].append(
                float(row["target_force_N"])
            )
        sequence_means = np.asarray(
            [np.mean(values) for values in by_sequence.values()], dtype=np.float64
        )
        sequence_second_moments = np.asarray(
            [np.mean(np.square(values)) for values in by_sequence.values()],
            dtype=np.float64,
        )
        location = float(np.mean(sequence_means))
        variance = float(np.mean(sequence_second_moments) - location * location)
        scale = float(np.sqrt(max(variance, 1e-12)))
        raw_validation = NormalDistribution(
            np.full(validation.num_rows, location), np.full(validation.num_rows, scale)
        )
        raw_calibration = NormalDistribution(
            np.full(calibration.num_rows, location), np.full(calibration.num_rows, scale)
        )
        return self._freeze(
            "prior",
            fold_id,
            0,
            raw_validation,
            raw_calibration,
            validation,
            calibration,
            parameters={
                "location_N": location,
                "scale_N": scale,
                "episode_balanced": True,
                "train_sequences": len(by_sequence),
                "train_rows": train.num_rows,
            },
            best_epoch=None,
            started=started,
        )

    def _time_features(
        self, table: pa.Table, normalizer: Mapping[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        participants = table["participant"].to_pylist()
        sequences = table["sequence"].to_pylist()
        cutoffs = np.asarray(table["cutoff_frame"], dtype=np.float64)
        elapsed = np.asarray(
            [
                cutoff - self.first_frames[(participant, sequence)]
                for participant, sequence, cutoff in zip(
                    participants, sequences, cutoffs, strict=True
                )
            ],
            dtype=np.float64,
        )
        continuous = np.column_stack((elapsed, np.log1p(elapsed)))
        if normalizer is None:
            normalizer = {
                "mean": continuous.mean(axis=0),
                "scale": continuous.std(axis=0),
            }
        normalized = (continuous - normalizer["mean"]) / normalizer["scale"]
        periodic = []
        periods = self.protocol.model["baselines"]["time_only"][
            "elapsed_periods_frames"
        ]
        for period in periods:
            phase = 2.0 * pi * elapsed / float(period)
            periodic.extend((np.sin(phase), np.cos(phase)))
        features = np.column_stack((normalized, *periodic)).astype(np.float32)
        return features, dict(normalizer)

    def fit_time_only(self, fold_id: str, seed: int) -> BaselineRunResult:
        started = time.perf_counter()
        _set_seed(seed)
        fold = self.stage0.for_fold(fold_id)
        train = fold.forecast_samples("train")
        validation = fold.forecast_samples("validation")
        calibration = fold.forecast_samples("calibration")
        train_x, time_normalizer = self._time_features(train)
        validation_x, _ = self._time_features(validation, time_normalizer)
        calibration_x, _ = self._time_features(calibration, time_normalizer)
        standardizer = TargetStandardizer.fit(_targets(train))
        train_y = standardizer.transform(_targets(train)).astype(np.float32)
        model = TimeOnlyGaussian(
            train_x.shape[1],
            self.protocol.model["baselines"]["time_only"]["hidden_dimensions"],
            minimum_scale=float(self.protocol.model["minimum_standardized_scale"]),
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(self.protocol.training["learning_rate"]["time_only"]),
            weight_decay=float(self.protocol.training["weight_decay"]),
        )
        batch_size = int(self.protocol.training["batch_size"]["time_only"])
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            pin_memory=self.device.type == "cuda",
        )
        best_state = None
        best_epoch = -1
        best_crps = float("inf")
        stale = 0
        history = []
        selection_aggregation = checkpoint_aggregation(self.protocol.training)
        validation_targets = _targets(validation)
        validation_participants = validation["participant"].to_pylist()
        validation_sequences = validation["sequence"].to_pylist()

        def predict(features: np.ndarray) -> NormalDistribution:
            locations = []
            scales = []
            model.eval()
            with torch.inference_mode():
                for start in range(0, features.shape[0], batch_size):
                    batch = torch.from_numpy(features[start : start + batch_size]).to(
                        self.device
                    )
                    location, scale = model(batch)
                    locations.append(location.cpu().numpy())
                    scales.append(scale.cpu().numpy())
            location_N, scale_N = standardizer.inverse_distribution(
                np.concatenate(locations), np.concatenate(scales)
            )
            return NormalDistribution(location_N, scale_N)

        for epoch in range(1, int(self.protocol.training["max_epochs"]) + 1):
            model.train()
            loss_sum = 0.0
            seen = 0
            for features, targets in loader:
                features = features.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                location, scale = model(features)
                loss = gaussian_nll(location, scale, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(self.protocol.training["gradient_clip_norm"]),
                    error_if_nonfinite=True,
                )
                optimizer.step()
                loss_sum += float(loss.detach()) * targets.numel()
                seen += int(targets.numel())
            validation_prediction = predict(validation_x)
            # Identical to the evaluator's "crps": np.mean over per-window scores.
            validation_rows = validation_prediction.crps(validation_targets)
            micro_crps = float(np.mean(validation_rows))
            episode_crps = episode_macro_mean(
                validation_rows, validation_participants, validation_sequences
            )
            crps = micro_crps if selection_aggregation == "window_micro" else episode_crps
            history.append(
                {
                    "epoch": epoch,
                    "train_constant_free_nll": loss_sum / seen,
                    "crps": micro_crps,
                    "validation_episode_macro_crps": episode_crps,
                    "checkpoint_aggregation": selection_aggregation,
                }
            )
            if crps < best_crps - float(
                self.protocol.training["early_stopping_min_delta"]
            ):
                best_crps = crps
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= int(self.protocol.training["early_stopping_patience"]):
                    break
        if best_state is None:
            raise RuntimeError("time-only baseline did not produce a checkpoint")
        model.load_state_dict(best_state)
        artifact_dir = self._artifact_dir("time_only", fold_id, seed)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "target_standardizer": asdict(standardizer),
                "time_normalizer": {
                    key: value.tolist() for key, value in time_normalizer.items()
                },
                "best_epoch": best_epoch,
            },
            artifact_dir / "best.pt",
        )
        restored_checkpoint = torch.load(
            artifact_dir / "best.pt", map_location=self.device, weights_only=True
        )
        restored_model = TimeOnlyGaussian(
            train_x.shape[1],
            self.protocol.model["baselines"]["time_only"]["hidden_dimensions"],
            minimum_scale=float(self.protocol.model["minimum_standardized_scale"]),
        ).to(self.device)
        restored_model.load_state_dict(
            restored_checkpoint["model_state_dict"], strict=True
        )
        checkpoint_restore_exact = all(
            torch.equal(restored_model.state_dict()[name], value)
            for name, value in best_state.items()
        )
        if not checkpoint_restore_exact:
            raise RuntimeError("checkpoint restore changed time-only model parameters")
        model = restored_model
        _write_json(artifact_dir / "training_history.json", {"epochs": history})
        raw_validation = predict(validation_x)
        raw_calibration = predict(calibration_x)
        return self._freeze(
            "time_only",
            fold_id,
            seed,
            raw_validation,
            raw_calibration,
            validation,
            calibration,
            parameters={
                "hidden_dimensions": self.protocol.model["baselines"]["time_only"][
                    "hidden_dimensions"
                ],
                "elapsed_periods_frames": self.protocol.model["baselines"]["time_only"][
                    "elapsed_periods_frames"
                ],
                "forbidden_inputs": [
                    "participant_id",
                    "sequence_id",
                    "sequence_final_length",
                    "pressure",
                    "future_frames",
                ],
                "target_standardizer": asdict(standardizer),
                "time_normalizer": {
                    key: value.tolist() for key, value in time_normalizer.items()
                },
                "checkpoint_restore_exact": checkpoint_restore_exact,
            },
            best_epoch=best_epoch,
            started=started,
        )
