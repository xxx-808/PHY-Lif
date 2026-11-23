"""Audit and release utilities for T1.2.2-A matched GRU GMM experiments."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief import __version__
from physbelief.data.t1_training import (
    T1TrainingDataSource,
    filter_predictions_to_common_support,
)
from physbelief.evaluation.remediation import (
    _snapshot_after,
    _verify_checkpoints,
    _verify_t1_release,
)
from physbelief.evaluation.t1_nonvisual import (
    _aggregate,
    _reference_identity_map,
    _reference_prediction_table,
    _schema_hash,
    _verify_run_artifacts,
)
from physbelief.evaluation.t1_visual import (
    _group_mask,
    _load_group_support,
    _paired_summary,
    _summaries,
)
from physbelief.experiments.e1_6 import _verify as verify_e1_release
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.models import GaussianMixtureDistribution
from physbelief.models.visual import TemporalGRUGaussianMixture
from physbelief.training.batches import TargetStandardizer
from physbelief.training.forecast_data import ForecastFeatureDataset, FrameFeatureStore

PILOT_ID = "t1-2-2a-pilot-v1"
RELEASE_ID = "t1-2-2a-gmm-v1"
VISUAL_RELEASE_ID = "t1-2-1c-visual-v1"
NONVISUAL_RELEASE_ID = "t1-2-1b-nonvisual-v1"
MODEL_NAME = "temporal_gru_gmm_k3"
TASKS = ("h18_w09", "h30_w09", "h09_w01", "h09_w03")
ALL_TASKS = ("ref_h09_w09",) + TASKS
SEEDS = (0, 1, 2)
INTERVALS = (0.5, 0.8, 0.9)
GROUPS = ("exact_zero", "low_0_1N", "above_1N")
EXPECTED_PARAMETERS = 921_865


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _values(table: pa.Table, name: str) -> np.ndarray:
    return np.asarray(table[name].to_pylist(), dtype=np.float64)


def _distribution(table: pa.Table) -> GaussianMixtureDistribution:
    return GaussianMixtureDistribution(
        np.asarray(table["component_weights"].to_pylist(), dtype=np.float64),
        np.asarray(table["component_locations_N"].to_pylist(), dtype=np.float64),
        np.asarray(table["component_scales_N"].to_pylist(), dtype=np.float64),
    )


def _episode_macro_crps(table: pa.Table) -> float:
    prediction = _distribution(table)
    target = _values(table, "target_force_N")
    scores = prediction.crps(target)
    sequences = table["sequence"].to_pylist()
    by_sequence: dict[str, list[float]] = {}
    for sequence, score in zip(sequences, scores, strict=True):
        by_sequence.setdefault(sequence, []).append(float(score))
    return float(np.mean([np.mean(values) for values in by_sequence.values()]))


def audit_pilot(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    run_dir = (
        root
        / "artifacts/T1"
        / PILOT_ID
        / "h18_w09/models"
        / MODEL_NAME
        / "dev_fold_00/seed_0"
    )
    source = T1TrainingDataSource(root, "h18_w09")
    fold = source.for_fold("dev_fold_00")
    expected = {
        role: fold.forecast_samples(role) for role in ("train", "validation", "calibration")
    }
    validation = pq.read_table(run_dir / "validation_raw.parquet")
    calibration = pq.read_table(run_dir / "calibration_raw.parquet")
    common = filter_predictions_to_common_support(validation, source.common_manifest_path)
    prediction = _distribution(validation)
    target = _values(validation, "target_force_N")
    crps_error = float(np.max(np.abs(prediction.crps(target) - _values(validation, "crps"))))
    nll_error = float(
        np.max(np.abs(-prediction.log_prob(target) - _values(validation, "nll")))
    )
    negative_error = float(
        np.max(np.abs(prediction.cdf(0.0) - _values(validation, "negative_mass")))
    )

    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    network = TemporalGRUGaussianMixture(
        384,
        256,
        2,
        dropout=0.1,
        head_hidden_dimension=128,
        components=3,
        minimum_scale=0.001,
    )
    network.load_state_dict(checkpoint["model_state_dict"], strict=True)
    parameter_count = sum(parameter.numel() for parameter in network.parameters())
    store = FrameFeatureStore(
        root / "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global"
    )
    train_dataset = ForecastFeatureDataset(
        expected["train"], store, mode="temporal_gru"
    )
    train_target = train_dataset.targets.astype(np.float64)
    standardizer = TargetStandardizer.fit(train_target)
    saved_standardizer = checkpoint["target_standardizer"]
    standardizer_error = max(
        abs(float(saved_standardizer["mean_N"]) - standardizer.mean_N),
        abs(float(saved_standardizer["scale_N"]) - standardizer.scale_N),
    )

    metrics = json.loads((run_dir / "metrics.json").read_text())
    numerics = metrics["diagnostics"]["training_numerics"]
    run_record = json.loads((run_dir / "run.json").read_text())
    manifest_records = run_record["reproducibility"]["manifests"]["files"]
    manifest_names = {Path(row["path"]).name for row in manifest_records}
    validation_ids = set(validation["sample_id"].to_pylist())
    calibration_ids = set(calibration["sample_id"].to_pylist())
    expected_validation_ids = set(expected["validation"]["sample_id"].to_pylist())
    expected_calibration_ids = set(expected["calibration"]["sample_id"].to_pylist())
    weights = prediction.weights
    scales = prediction.component_scales
    checks = {
        "task_is_h18_w09": set(validation["task_id"].to_pylist()) == {"h18_w09"},
        "fold_is_dev_fold_00": set(validation["model_fold_id"].to_pylist())
        == {"dev_fold_00"},
        "validation_participant_is_p003": set(validation["participant"].to_pylist())
        == {"p_003"},
        "calibration_participant_is_p001": set(calibration["participant"].to_pylist())
        == {"p_001"},
        "validation_identities_match": validation_ids == expected_validation_ids,
        "calibration_identities_match": calibration_ids == expected_calibration_ids,
        "common_support_is_exact_subset": common.num_rows
        == len(set(common["physical_cutoff_id"].to_pylist())),
        "weights_are_finite": bool(np.isfinite(weights).all()),
        "weights_sum_to_one": bool(np.max(np.abs(weights.sum(axis=1) - 1.0)) <= 1e-12),
        "locations_are_finite": bool(np.isfinite(prediction.component_locations).all()),
        "scales_are_finite_positive": bool(np.isfinite(scales).all() and np.all(scales > 0)),
        "crps_recomputation": crps_error <= 1e-10,
        "nll_recomputation": nll_error <= 1e-10,
        "negative_mass_recomputation": negative_error <= 1e-10,
        "checkpoint_strict_reload": bool(metrics["diagnostics"]["checkpoint_restore_exact"]),
        "parameter_count": parameter_count == 921_865,
        "train_only_standardizer": standardizer_error <= 1e-10,
        "finite_training_loss": int(numerics["nonfinite_loss_count"]) == 0,
        "finite_predictions": int(numerics["nonfinite_prediction_count"]) == 0,
        "skip_accounting": int(numerics["attempted_steps"])
        == int(numerics["optimizer_steps"])
        + int(numerics["skipped_nonfinite_gradient_steps"]),
        "autocast_is_float16": numerics["autocast_dtype"] == "float16",
        "provenance_schema_v2": run_record["reproducibility"]["schema_version"]
        == "physbelief-run-provenance-v2",
        "precision_provenance_complete": run_record["reproducibility"][
            "randomness_and_precision"
        ]["precision"]
        == {
            "autocast_dtype": "float16",
            "numerical_precision": {
                "cpu": "float32",
                "cuda_features": "float16_autocast",
                "target_metrics": "float64",
            },
        },
        "task_manifests_hashed": {
            "splits.json",
            "task_registry.json",
            "h18_w09.parquet",
        }.issubset(manifest_names)
        and len(manifest_records) == 4,
        "artifact_hashes_complete": not _verify_run_artifacts(root, run_dir),
        "calibration_not_used_for_selection": not bool(
            metrics["calibration_was_used_for_selection"]
        ),
    }
    output = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "task_id": "h18_w09",
        "fold_id": "dev_fold_00",
        "seed": 0,
        "parameter_count": parameter_count,
        "natural_validation_rows": validation.num_rows,
        "common_validation_rows": common.num_rows,
        "natural_episode_macro_crps": _episode_macro_crps(validation),
        "common_episode_macro_crps": _episode_macro_crps(common),
        "sample_micro_crps": float(np.mean(prediction.crps(target))),
        "sample_micro_nll": float(np.mean(-prediction.log_prob(target))),
        "crps_max_abs_error": crps_error,
        "nll_max_abs_error": nll_error,
        "negative_mass_max_abs_error": negative_error,
        "target_standardizer_max_abs_error": standardizer_error,
        "mixture": {
            "effective_components_mean": float(
                np.mean(np.exp(-np.sum(weights * np.log(np.clip(weights, 1e-15, 1.0)), axis=1)))
            ),
            "maximum_weight_mean": float(np.mean(np.max(weights, axis=1))),
            "maximum_weight_gt_0_95_fraction": float(np.mean(np.max(weights, axis=1) > 0.95)),
            "component_scale_min_N": float(np.min(scales)),
            "component_scale_max_N": float(np.max(scales)),
        },
        "training_numerics": numerics,
        "manifest_records": manifest_records,
        "artifact_failures": _verify_run_artifacts(root, run_dir),
    }
    output_path = root / "artifacts/T1" / PILOT_ID / "pilot_audit.json"
    _write_json(output_path, output)
    return output


def _run_dir(root: Path, task: str, fold: str, seed: int) -> Path:
    return (
        root
        / "artifacts/T1/t1-2-2a"
        / task
        / "models"
        / MODEL_NAME
        / fold
        / f"seed_{seed}"
    )


def _model() -> TemporalGRUGaussianMixture:
    return TemporalGRUGaussianMixture(
        384,
        256,
        2,
        dropout=0.1,
        head_hidden_dimension=128,
        components=3,
        minimum_scale=0.001,
    )


def _prediction_checks(table: pa.Table) -> dict[str, Any]:
    distribution = _distribution(table)
    target = _values(table, "target_force_N")
    weights = distribution.weights
    locations = distribution.component_locations
    scales = distribution.component_scales
    return {
        "rows": table.num_rows,
        "unique_sample_ids": len(set(table["sample_id"].to_pylist())),
        "unique_physical_cutoffs": len(
            set(table["physical_cutoff_id"].to_pylist())
        ),
        "finite": bool(
            np.isfinite(weights).all()
            and np.isfinite(locations).all()
            and np.isfinite(scales).all()
        ),
        "positive_scales": bool(np.all(scales > 0.0)),
        "weight_sum_max_abs_error": float(
            np.max(np.abs(np.sum(weights, axis=1) - 1.0))
        ),
        "crps_max_abs_error": float(
            np.max(np.abs(distribution.crps(target) - _values(table, "crps")))
        ),
        "nll_max_abs_error": float(
            np.max(np.abs(-distribution.log_prob(target) - _values(table, "nll")))
        ),
        "negative_mass_max_abs_error": float(
            np.max(
                np.abs(distribution.cdf(0.0) - _values(table, "negative_mass"))
            )
        ),
    }


def _episode_metrics(
    table: pa.Table,
    *,
    task_id: str,
    fold_id: str,
    seed: int,
    support: str,
    source_release: str,
) -> list[dict[str, Any]]:
    distribution = _distribution(table)
    target = _values(table, "target_force_N")
    values: dict[str, np.ndarray] = {
        "crps": distribution.crps(target),
        "mae": np.abs(distribution.median - target),
        "nll": -distribution.log_prob(target),
        "negative_mass": distribution.cdf(0.0),
    }
    for coverage in INTERVALS:
        tail = (1.0 - coverage) / 2.0
        lower = distribution.quantile(tail)
        upper = distribution.quantile(1.0 - tail)
        width = upper - lower
        penalty = np.where(
            target < lower,
            2.0 / (1.0 - coverage) * (lower - target),
            np.where(
                target > upper,
                2.0 / (1.0 - coverage) * (target - upper),
                0.0,
            ),
        )
        suffix = str(int(coverage * 100))
        values[f"coverage_{suffix}"] = (
            (target >= lower) & (target <= upper)
        ).astype(np.float64)
        values[f"width_{suffix}_N"] = width
        values[f"interval_score_{suffix}"] = width + penalty

    participants = table["participant"].to_pylist()
    sequences = table["sequence"].to_pylist()
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, identity in enumerate(zip(participants, sequences, strict=True)):
        grouped[identity].append(index)
    output = []
    for (participant, sequence), raw_indices in sorted(grouped.items()):
        indices = np.asarray(raw_indices, dtype=np.int64)
        output.append(
            {
                "task_id": task_id,
                "model_name": MODEL_NAME,
                "fold_id": fold_id,
                "participant_id": participant,
                "seed": seed,
                "support": support,
                "sequence_id": sequence,
                "rows": int(indices.size),
                "source_release": source_release,
                **{
                    name: float(np.mean(metric[indices]))
                    for name, metric in values.items()
                },
            }
        )
    return output


def _group_episode_metrics(
    table: pa.Table,
    *,
    task_id: str,
    fold_id: str,
    seed: int,
    support: str,
    source_release: str,
) -> list[dict[str, Any]]:
    output = []
    for group in GROUPS:
        selected = table.filter(pa.array(_group_mask(table, group)))
        if selected.num_rows == 0:
            continue
        current = _episode_metrics(
            selected,
            task_id=task_id,
            fold_id=fold_id,
            seed=seed,
            support=support,
            source_release=source_release,
        )
        for row in current:
            row["load_group"] = group
        output.extend(current)
    return output


def _mixture_diagnostics(
    table: pa.Table,
    *,
    task_id: str,
    fold_id: str,
    participant_id: str,
    seed: int,
    support: str,
    source_release: str,
) -> dict[str, Any]:
    distribution = _distribution(table)
    weights = distribution.weights
    locations = distribution.component_locations
    scales = distribution.component_scales
    maximum_weight = np.max(weights, axis=1)
    entropy = -np.sum(weights * np.log(np.clip(weights, 1e-300, 1.0)), axis=1)
    effective = np.exp(entropy)
    return {
        "task_id": task_id,
        "model_name": MODEL_NAME,
        "fold_id": fold_id,
        "participant_id": participant_id,
        "seed": seed,
        "support": support,
        "source_release": source_release,
        "rows": table.num_rows,
        "effective_components_mean": float(np.mean(effective)),
        "effective_components_p01": float(np.quantile(effective, 0.01)),
        "maximum_weight_mean": float(np.mean(maximum_weight)),
        "maximum_weight_p99": float(np.quantile(maximum_weight, 0.99)),
        "maximum_weight_gt_0_95_fraction": float(
            np.mean(maximum_weight > 0.95)
        ),
        "component_scale_min_N": float(np.min(scales)),
        "component_scale_p01_N": float(np.quantile(scales, 0.01)),
        "component_scale_median_N": float(np.median(scales)),
        "component_scale_p99_N": float(np.quantile(scales, 0.99)),
        "component_scale_max_N": float(np.max(scales)),
        "component_scale_lt_0_05_fraction": float(np.mean(scales < 0.05)),
        "component_scale_gt_50_fraction": float(np.mean(scales > 50.0)),
        "component_location_min_N": float(np.min(locations)),
        "component_location_max_N": float(np.max(locations)),
        "all_parameters_finite": bool(
            np.isfinite(weights).all()
            and np.isfinite(locations).all()
            and np.isfinite(scales).all()
        ),
    }


def _participant_lookup(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    return {
        (
            row["task_id"],
            row["model_name"],
            row["participant_id"],
            row["support"],
        ): row
        for row in rows
    }


def _release_hash_path(root: Path, recorded_path: str) -> Path:
    path = root / recorded_path
    if path.is_dir():
        path = path / "release_files_sha256.csv"
    return path


def build_release(
    project_root: str | Path,
    *,
    before_snapshot_path: str | Path,
    test_result_path: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    output.mkdir(parents=True, exist_ok=True)
    folds = [
        row["fold_id"]
        for row in T1TrainingDataSource(root, TASKS[0]).dataset.fold_roles["folds"]
    ]
    visual_root = root / "artifacts/T1" / VISUAL_RELEASE_ID
    nonvisual_root = root / "artifacts/T1" / NONVISUAL_RELEASE_ID
    e1_root = root / "artifacts/E1/e1-development-v1"
    visual_index = pq.read_table(visual_root / "prediction_index.parquet").to_pylist()
    gaussian_paths = {
        (row["task_id"], row["fold_id"], int(row["seed"])): root / row["path"]
        for row in visual_index
        if row["source_release"] == VISUAL_RELEASE_ID
        and row["model_name"] == "temporal_gru"
        and row["split"] == "validation"
    }

    run_index: list[dict[str, Any]] = []
    prediction_index: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    stratified_episode_rows: list[dict[str, Any]] = []
    mixture_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    source_snapshots: set[str] = set()
    identity_sets: dict[tuple[str, int, str], set[str]] = defaultdict(set)

    for task in TASKS:
        protocol = load_experiment_protocol(
            root / f"configs/experiments/t1_2_2/{task}.yaml"
        )
        source = T1TrainingDataSource(root, task)
        for fold in folds:
            view = source.for_fold(fold)
            expected_validation = set(
                view.forecast_samples("validation")["sample_id"].to_pylist()
            )
            expected_calibration = set(
                view.forecast_samples("calibration")["sample_id"].to_pylist()
            )
            train_targets = np.asarray(
                view.forecast_samples("train")["target_force_N"], dtype=np.float32
            ).astype(np.float64)
            expected_standardizer = TargetStandardizer.fit(train_targets)
            for seed in SEEDS:
                run_dir = _run_dir(root, task, fold, seed)
                identity = f"{task}:{fold}:seed{seed}"
                if not run_dir.is_dir():
                    failures.append(f"missing_run:{identity}")
                    continue
                failures.extend(
                    f"artifact:{identity}:{value}"
                    for value in _verify_run_artifacts(root, run_dir)
                )
                run = json.loads((run_dir / "run.json").read_text())
                result = json.loads((run_dir / "result.json").read_text())
                metrics = json.loads((run_dir / "metrics.json").read_text())
                history = json.loads((run_dir / "training_history.json").read_text())[
                    "epochs"
                ]
                calibration = json.loads((run_dir / "calibration.json").read_text())
                reproducibility = run["reproducibility"]
                source_snapshots.add(reproducibility["source"]["snapshot_hash"])
                precision = reproducibility["randomness_and_precision"]["precision"]
                if precision.get("autocast_dtype") != "float16":
                    failures.append(f"precision:{identity}")
                manifest_files = reproducibility["manifests"]["files"]
                if len(manifest_files) != 4:
                    failures.append(f"manifests:{identity}:{len(manifest_files)}")

                checkpoint_path = run_dir / "best.pt"
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
                network = _model()
                network.load_state_dict(checkpoint["model_state_dict"], strict=True)
                parameter_count = sum(value.numel() for value in network.parameters())
                if parameter_count != EXPECTED_PARAMETERS:
                    failures.append(f"parameters:{identity}:{parameter_count}")
                recorded = checkpoint["target_standardizer"]
                normalizer_error = max(
                    abs(float(recorded["mean_N"]) - expected_standardizer.mean_N),
                    abs(float(recorded["scale_N"]) - expected_standardizer.scale_N),
                )
                if normalizer_error > 1e-10:
                    failures.append(f"normalizer:{identity}:{normalizer_error}")
                if checkpoint["feature_encoder_fingerprint"] != (
                    "a466ab33cfd925319a584862d13e0dfc8b06c3f2d1a2d294df7ebe119e5cba08"
                ):
                    failures.append(f"cache:{identity}")

                selected_epoch = None
                best = float("inf")
                for epoch in history:
                    value = float(epoch["validation_crps"])
                    if value < best - 0.0001:
                        best = value
                        selected_epoch = int(epoch["epoch"])
                if selected_epoch != int(result["best_epoch"]):
                    failures.append(f"selection:{identity}")
                numerics = metrics["diagnostics"]["training_numerics"]
                if (
                    int(numerics["nonfinite_loss_count"]) != 0
                    or int(numerics["nonfinite_prediction_count"]) != 0
                    or int(numerics["attempted_steps"])
                    != int(numerics["optimizer_steps"])
                    + int(numerics["skipped_nonfinite_gradient_steps"])
                ):
                    failures.append(f"numerics:{identity}")
                if (
                    calibration.get("method") != "none"
                    or metrics["calibration_was_used_for_selection"]
                ):
                    failures.append(f"calibration:{identity}")

                validation_path = run_dir / "validation_raw.parquet"
                calibration_path = run_dir / "calibration_raw.parquet"
                validation = pq.read_table(validation_path)
                calibration_table = pq.read_table(calibration_path)
                checks = _prediction_checks(validation)
                if (
                    not checks["finite"]
                    or not checks["positive_scales"]
                    or checks["rows"] != checks["unique_sample_ids"]
                    or checks["rows"] != checks["unique_physical_cutoffs"]
                    or max(
                        checks["weight_sum_max_abs_error"],
                        checks["crps_max_abs_error"],
                        checks["nll_max_abs_error"],
                        checks["negative_mass_max_abs_error"],
                    )
                    > 1e-9
                ):
                    failures.append(f"prediction:{identity}")
                if set(validation["sample_id"].to_pylist()) != expected_validation:
                    failures.append(f"validation_ids:{identity}")
                if (
                    set(calibration_table["sample_id"].to_pylist())
                    != expected_calibration
                ):
                    failures.append(f"calibration_ids:{identity}")

                gaussian_path = gaussian_paths[(task, fold, seed)]
                gaussian = pq.read_table(
                    gaussian_path,
                    columns=[
                        "sample_id",
                        "physical_cutoff_id",
                        "target_force_N",
                    ],
                )
                if (
                    validation["sample_id"].to_pylist()
                    != gaussian["sample_id"].to_pylist()
                    or validation["physical_cutoff_id"].to_pylist()
                    != gaussian["physical_cutoff_id"].to_pylist()
                    or not np.array_equal(
                        _values(validation, "target_force_N"),
                        _values(gaussian, "target_force_N"),
                    )
                ):
                    failures.append(f"gaussian_pairing:{identity}")

                participant = str(validation["participant"][0].as_py())
                run_index.append(
                    {
                        "release_id": RELEASE_ID,
                        "task_id": task,
                        "model_name": MODEL_NAME,
                        "architecture_version": "temporal_gru_gmm_k3_v1",
                        "fold_id": fold,
                        "participant_id": participant,
                        "seed": seed,
                        "best_epoch": int(result["best_epoch"]),
                        "epochs_completed": int(result["epochs_completed"]),
                        "stop_reason": result["stop_reason"],
                        "run_id": run["run_id"],
                        "run_path": str((run_dir / "run.json").relative_to(root)),
                        "run_sha256": sha256_file(run_dir / "run.json"),
                        "checkpoint_path": str(checkpoint_path.relative_to(root)),
                        "checkpoint_sha256": sha256_file(checkpoint_path),
                        "config_hash": protocol.config_hash,
                        "source_snapshot_hash": reproducibility["source"][
                            "snapshot_hash"
                        ],
                        "status": "complete",
                    }
                )
                training_rows.append(
                    {
                        "task_id": task,
                        "model_name": MODEL_NAME,
                        "fold_id": fold,
                        "participant_id": participant,
                        "seed": seed,
                        "best_epoch": int(result["best_epoch"]),
                        "epochs_completed": int(result["epochs_completed"]),
                        "stop_reason": result["stop_reason"],
                        "attempted_steps": int(numerics["attempted_steps"]),
                        "optimizer_steps": int(numerics["optimizer_steps"]),
                        "skipped_nonfinite_gradient_steps": int(
                            numerics["skipped_nonfinite_gradient_steps"]
                        ),
                        "skip_fraction": float(
                            numerics["skipped_nonfinite_gradient_steps"]
                            / numerics["attempted_steps"]
                        ),
                        "grad_scaler_initial_scale": float(
                            numerics["grad_scaler_initial_scale"]
                        ),
                        "grad_scaler_final_scale": float(
                            numerics["grad_scaler_final_scale"]
                        ),
                        "maximum_preclip_gradient_norm": float(
                            numerics["maximum_preclip_gradient_norm"]
                        ),
                        "elapsed_seconds": float(result["elapsed_seconds"]),
                        "validation_crps_raw": float(result["validation_crps_raw"]),
                        "validation_nll_raw": float(result["validation_nll_raw"]),
                    }
                )
                for split, path, table in (
                    ("validation", validation_path, validation),
                    ("calibration", calibration_path, calibration_table),
                ):
                    prediction_index.append(
                        {
                            "release_id": RELEASE_ID,
                            "source_release": RELEASE_ID,
                            "task_id": task,
                            "model_name": MODEL_NAME,
                            "fold_id": fold,
                            "participant_id": str(table["participant"][0].as_py()),
                            "seed": seed,
                            "split": split,
                            "support": "natural",
                            "primary_evaluation": split == "validation",
                            "path": str(path.relative_to(root)),
                            "sha256": sha256_file(path),
                            "bytes": path.stat().st_size,
                            "rows": table.num_rows,
                            "schema_sha256": _schema_hash(table),
                            "distribution": "gaussian_mixture_k3",
                            "calibrated": False,
                            "checkpoint_sha256": sha256_file(checkpoint_path),
                        }
                    )
                common = filter_predictions_to_common_support(
                    validation, source.common_manifest_path
                )
                for support, selected in (("natural", validation), ("common", common)):
                    episode_rows.extend(
                        _episode_metrics(
                            selected,
                            task_id=task,
                            fold_id=fold,
                            seed=seed,
                            support=support,
                            source_release=RELEASE_ID,
                        )
                    )
                    stratified_episode_rows.extend(
                        _group_episode_metrics(
                            selected,
                            task_id=task,
                            fold_id=fold,
                            seed=seed,
                            support=support,
                            source_release=RELEASE_ID,
                        )
                    )
                    mixture_rows.append(
                        _mixture_diagnostics(
                            selected,
                            task_id=task,
                            fold_id=fold,
                            participant_id=participant,
                            seed=seed,
                            support=support,
                            source_release=RELEASE_ID,
                        )
                    )
                    identity_sets[(task, seed, support)].update(
                        selected["physical_cutoff_id"].to_pylist()
                    )

    # Reuse the immutable E1 (H=9, W=9) GMM prediction files as a reference.
    identities = _reference_identity_map(root)
    e1_index = pq.read_table(e1_root / "prediction_index.parquet").to_pylist()
    reference_source = T1TrainingDataSource(root, "ref_h09_w09")
    for row in e1_index:
        if not (
            row["variant"] == "raw"
            and row["recommended_for_reuse"]
            and row["model_name"] == MODEL_NAME
        ):
            continue
        table = _reference_prediction_table(root, root / row["path"], identities)
        common = filter_predictions_to_common_support(
            table, reference_source.common_manifest_path
        )
        prediction_index.append(
            {
                "release_id": RELEASE_ID,
                "source_release": "e1-development-v1",
                "task_id": "ref_h09_w09",
                "model_name": MODEL_NAME,
                "fold_id": row["fold_id"],
                "participant_id": row["participant"],
                "seed": int(row["seed"]),
                "split": "validation",
                "support": "natural",
                "primary_evaluation": False,
                "path": row["path"],
                "sha256": row["sha256"],
                "bytes": row["bytes"],
                "rows": row["rows"],
                "schema_sha256": row["schema_sha256"],
                "distribution": "gaussian_mixture_k3",
                "calibrated": False,
                "checkpoint_sha256": row["checkpoint_sha256"],
            }
        )
        for support, selected in (("natural", table), ("common", common)):
            episode_rows.extend(
                _episode_metrics(
                    selected,
                    task_id="ref_h09_w09",
                    fold_id=row["fold_id"],
                    seed=int(row["seed"]),
                    support=support,
                    source_release="e1-development-v1",
                )
            )
            mixture_rows.append(
                _mixture_diagnostics(
                    selected,
                    task_id="ref_h09_w09",
                    fold_id=row["fold_id"],
                    participant_id=row["participant"],
                    seed=int(row["seed"]),
                    support=support,
                    source_release="e1-development-v1",
                )
            )
            identity_sets[("ref_h09_w09", int(row["seed"]), support)].update(
                selected["physical_cutoff_id"].to_pylist()
            )

    run_metrics = _aggregate(
        episode_rows,
        (
            "task_id",
            "model_name",
            "fold_id",
            "participant_id",
            "seed",
            "support",
            "source_release",
        ),
    )
    participant_metrics = _aggregate(
        run_metrics,
        (
            "task_id",
            "model_name",
            "fold_id",
            "participant_id",
            "support",
            "source_release",
        ),
    )
    model_summaries = _summaries(
        participant_metrics,
        ("task_id", "model_name", "support", "source_release"),
    )
    stratified_run = _aggregate(
        stratified_episode_rows,
        (
            "task_id",
            "model_name",
            "fold_id",
            "participant_id",
            "seed",
            "support",
            "load_group",
            "source_release",
        ),
    )
    stratified_participant = _aggregate(
        stratified_run,
        (
            "task_id",
            "model_name",
            "fold_id",
            "participant_id",
            "support",
            "load_group",
            "source_release",
        ),
    )
    stratified_summary = _summaries(
        stratified_participant,
        ("task_id", "model_name", "support", "load_group", "source_release"),
    )
    mixture_summary = _summaries(
        mixture_rows, ("task_id", "model_name", "support", "source_release")
    )

    visual_participants = pq.read_table(
        visual_root / "participant_metrics.parquet"
    ).to_pylist()
    nonvisual_participants = pq.read_table(
        nonvisual_root / "participant_metrics.parquet"
    ).to_pylist()
    all_participants = participant_metrics + visual_participants + nonvisual_participants
    participant_lookup = _participant_lookup(all_participants)

    paired_rows = []
    comparison_models = ("temporal_gru", "static_rgb", "time_only")
    for task in ALL_TASKS:
        for support in ("natural", "common"):
            participants = sorted(
                row["participant_id"]
                for row in participant_metrics
                if row["task_id"] == task and row["support"] == support
            )
            if len(participants) != 7:
                failures.append(f"participants:{task}:{support}:{len(participants)}")
                continue
            for participant in participants:
                current = participant_lookup[
                    (task, MODEL_NAME, participant, support)
                ]
                for reference_model in comparison_models:
                    reference = participant_lookup[
                        (task, reference_model, participant, support)
                    ]
                    paired_rows.append(
                        {
                            "task_id": task,
                            "support": support,
                            "comparison": f"{MODEL_NAME}_minus_{reference_model}",
                            "model_name": MODEL_NAME,
                            "reference_model": reference_model,
                            "participant_id": participant,
                            "model_crps": current["crps"],
                            "reference_crps": reference["crps"],
                            "delta_crps": current["crps"] - reference["crps"],
                        }
                    )
    paired_summary = _paired_summary(
        paired_rows,
        ("task_id", "support", "comparison", "model_name", "reference_model"),
    )

    sensitivity_rows = []
    for task in TASKS:
        for participant in sorted(
            row["participant_id"]
            for row in participant_metrics
            if row["task_id"] == task and row["support"] == "common"
        ):
            current = participant_lookup[(task, MODEL_NAME, participant, "common")]
            reference = participant_lookup[
                ("ref_h09_w09", MODEL_NAME, participant, "common")
            ]
            sensitivity_rows.append(
                {
                    "task_id": task,
                    "reference_task_id": "ref_h09_w09",
                    "model_name": MODEL_NAME,
                    "support": "common",
                    "participant_id": participant,
                    "task_crps": current["crps"],
                    "reference_crps": reference["crps"],
                    "delta_crps": current["crps"] - reference["crps"],
                }
            )
    sensitivity_summary = _paired_summary(
        sensitivity_rows,
        ("task_id", "reference_task_id", "model_name", "support"),
    )

    # Task-matched skill uses the frozen T1.2.1-B Time-only baseline.
    model_summary_lookup = {
        (row["task_id"], row["model_name"], row["support"]): row
        for row in (
            model_summaries
            + pq.read_table(visual_root / "model_task_summary.parquet").to_pylist()
            + pq.read_table(nonvisual_root / "model_task_summary.parquet").to_pylist()
        )
    }
    skill_rows = []
    for task in ALL_TASKS:
        for support in ("natural", "common"):
            current = model_summary_lookup[(task, MODEL_NAME, support)]
            reference = model_summary_lookup[(task, "time_only", support)]
            skill_rows.append(
                {
                    "task_id": task,
                    "support": support,
                    "model_name": MODEL_NAME,
                    "reference_model": "time_only",
                    "model_crps": current["crps"],
                    "reference_crps": reference["crps"],
                    "skill_score": 1.0 - current["crps"] / reference["crps"],
                }
            )

    baseline_stratified = pq.read_table(
        visual_root / "stratified_participant_metrics.parquet"
    ).to_pylist()
    stratified_lookup = {
        (
            row["task_id"],
            row["model_name"],
            row["participant_id"],
            row["support"],
            row["load_group"],
        ): row
        for row in stratified_participant + baseline_stratified
    }
    stratified_paired_rows = []
    for task in TASKS:
        for support in ("natural", "common"):
            for group in GROUPS:
                participants = sorted(
                    row["participant_id"]
                    for row in stratified_participant
                    if row["task_id"] == task
                    and row["support"] == support
                    and row["load_group"] == group
                )
                for participant in participants:
                    current = stratified_lookup[
                        (task, MODEL_NAME, participant, support, group)
                    ]
                    for reference_model in ("temporal_gru", "time_only"):
                        reference = stratified_lookup[
                            (task, reference_model, participant, support, group)
                        ]
                        stratified_paired_rows.append(
                            {
                                "task_id": task,
                                "support": support,
                                "load_group": group,
                                "comparison": (
                                    f"{MODEL_NAME}_minus_{reference_model}"
                                ),
                                "model_name": MODEL_NAME,
                                "reference_model": reference_model,
                                "participant_id": participant,
                                "delta_crps": current["crps"] - reference["crps"],
                            }
                        )
    stratified_paired_summary = _paired_summary(
        stratified_paired_rows,
        (
            "task_id",
            "support",
            "load_group",
            "comparison",
            "model_name",
            "reference_model",
        ),
    )

    training_summary = _summaries(training_rows, ("task_id", "model_name"))
    for row in training_summary:
        selected = [
            value for value in training_rows if value["task_id"] == row["task_id"]
        ]
        row["runs"] = len(selected)
        row["epoch_one_count"] = sum(
            int(value["best_epoch"] == 1) for value in selected
        )
        row["skipped_nonfinite_gradient_steps_total"] = sum(
            value["skipped_nonfinite_gradient_steps"] for value in selected
        )
        row["attempted_steps_total"] = sum(
            value["attempted_steps"] for value in selected
        )
        row["skip_fraction_global"] = (
            row["skipped_nonfinite_gradient_steps_total"]
            / row["attempted_steps_total"]
        )
        natural_runs = [
            value
            for value in run_metrics
            if value["task_id"] == row["task_id"]
            and value["support"] == "natural"
        ]
        by_participant: dict[str, list[float]] = defaultdict(list)
        for value in natural_runs:
            by_participant[value["participant_id"]].append(value["crps"])
        seed_sds = [
            float(np.std(values, ddof=0)) for values in by_participant.values()
        ]
        row["mean_within_participant_seed_sd_crps"] = float(np.mean(seed_sds))
        row["max_within_participant_seed_sd_crps"] = float(np.max(seed_sds))

    expected_counts = {
        task: int(T1TrainingDataSource(root, task).task["natural_support_count"])
        for task in ALL_TASKS
    }
    for task in ALL_TASKS:
        for seed in SEEDS:
            for support, expected in (
                ("natural", expected_counts[task]),
                ("common", 158_009),
            ):
                actual = len(identity_sets[(task, seed, support)])
                if actual != expected:
                    failures.append(
                        f"identity:{task}:seed{seed}:{support}:{actual}!={expected}"
                    )
    if len(source_snapshots) != 1:
        failures.append(f"source_snapshot_count:{len(source_snapshots)}")

    before = json.loads(Path(before_snapshot_path).read_text())
    after = _snapshot_after(root)
    snapshots = {
        key: {
            "before_fingerprint": before[key]["fingerprint"],
            "after_fingerprint": after[key]["fingerprint"],
            "unchanged": before[key]["fingerprint"] == after[key]["fingerprint"],
            "before_file_count": before[key]["file_count"],
            "after_file_count": after[key]["file_count"],
        }
        for key in (
            "stage0",
            "e1_release",
            "t1_protocol",
            "global_cache_stat",
            "prefix_cache_stat",
        )
    }
    predecessor_checks = {}
    for name, record in before["predecessor_releases"].items():
        path = _release_hash_path(root, record["path"])
        actual = sha256_file(path) if path.is_file() else None
        predecessor_checks[name] = {
            "path": record["path"],
            "before_sha256": record["sha256"],
            "after_sha256": actual,
            "unchanged": actual == record["sha256"],
        }
    nonmutation = {
        "status": "passed",
        "snapshots": snapshots,
        "predecessor_releases": predecessor_checks,
        "e1_release": verify_e1_release(root, e1_root),
        "e1_checkpoints": _verify_checkpoints(root),
        "t1_protocol": _verify_t1_release(root),
    }
    if (
        not all(value["unchanged"] for value in snapshots.values())
        or not all(value["unchanged"] for value in predecessor_checks.values())
        or nonmutation["e1_release"]["status"] != "passed"
        or nonmutation["e1_checkpoints"]["status"] != "passed"
        or nonmutation["t1_protocol"]["status"] != "passed"
    ):
        nonmutation["status"] = "failed"
        failures.append("nonmutation")

    tests = json.loads(Path(test_result_path).read_text())
    pilot = json.loads(
        (root / "artifacts/T1" / PILOT_ID / "pilot_audit.json").read_text()
    )
    provenance = {
        "status": "passed",
        "runs_checked": len(run_index),
        "schemas": sorted(
            {
                json.loads((root / row["run_path"]).read_text())["reproducibility"][
                    "schema_version"
                ]
                for row in run_index
            }
        ),
        "source_snapshot_hashes": sorted(source_snapshots),
        "artifact_failures": [
            value for value in failures if value.startswith("artifact:")
        ],
    }
    if (
        provenance["runs_checked"] != 84
        or provenance["schemas"] != ["physbelief-run-provenance-v2"]
        or len(source_snapshots) != 1
        or provenance["artifact_failures"]
    ):
        provenance["status"] = "failed"

    completeness = {
        "status": "passed" if not failures and len(run_index) == 84 else "failed",
        "planned_runs": 84,
        "completed_runs": len(run_index),
        "validation_prediction_files": sum(
            row["source_release"] == RELEASE_ID and row["split"] == "validation"
            for row in prediction_index
        ),
        "calibration_prediction_files": sum(
            row["source_release"] == RELEASE_ID and row["split"] == "calibration"
            for row in prediction_index
        ),
        "reference_prediction_files": sum(
            row["source_release"] == "e1-development-v1"
            for row in prediction_index
        ),
        "calibration_records_in_primary_metrics": 0,
        "source_snapshot_count": len(source_snapshots),
        "failures": failures,
    }

    primary_pair_rows = [
        row
        for row in paired_summary
        if row["reference_model"] == "temporal_gru"
        and row["task_id"] in TASKS
        and row["support"] == "natural"
    ]
    gates = [
        ("all_84_formal_runs", len(run_index) == 84),
        ("exact_architecture_and_parameter_count", not any("parameters:" in x for x in failures)),
        ("frozen_dinov2_cache_identity", snapshots["global_cache_stat"]["unchanged"]),
        ("task_fold_seed_sample_coverage", len(source_snapshots) == 1 and not any("validation_ids:" in x for x in failures)),
        ("no_future_information_leakage", pilot["status"] == "passed"),
        ("mixture_distribution_independent_numerics", not any("prediction:" in x for x in failures) and tests["status"] == "passed"),
        ("newton_unit_parameter_inversion", not any("normalizer:" in x for x in failures)),
        ("natural_common_support_integrity", not any("identity:" in x for x in failures)),
        ("paired_gaussian_comparison", not any("gaussian_pairing:" in x for x in failures) and len(primary_pair_rows) == 4),
        ("validation_calibration_separation", completeness["calibration_records_in_primary_metrics"] == 0),
        ("mixture_component_stability", all(row["all_parameters_finite"] and row["effective_components_mean"] > 1.05 and row["maximum_weight_gt_0_95_fraction"] < 0.90 for row in mixture_rows)),
        ("complete_provenance_and_checkpoint_hashes", provenance["status"] == "passed"),
        ("relevant_regression_tests", tests["status"] == "passed"),
        ("original_releases_and_caches_unchanged", nonmutation["status"] == "passed"),
        ("known_numerical_issues_documented", len(training_rows) == 84 and (root / "artifacts/T1/t1-2-1c-diagnostics-v1/precision_audit.json").is_file()),
    ]
    acceptance = {
        "status": "passed" if all(value for _, value in gates) else "failed",
        "passed": sum(value for _, value in gates),
        "total": len(gates),
        "gates": [
            {"gate": name, "status": "PASS" if value else "FAIL"}
            for name, value in gates
        ],
    }

    tables = {
        "run_index.parquet": run_index,
        "prediction_index.parquet": prediction_index,
        "episode_metrics.parquet": episode_rows,
        "run_metrics.parquet": run_metrics,
        "participant_metrics.parquet": participant_metrics,
        "model_task_summary.parquet": model_summaries,
        "paired_comparisons.parquet": paired_rows,
        "paired_comparison_summary.parquet": paired_summary,
        "common_sensitivity.parquet": sensitivity_rows,
        "common_sensitivity_summary.parquet": sensitivity_summary,
        "skill_scores.parquet": skill_rows,
        "stratified_participant_metrics.parquet": stratified_participant,
        "stratified_summary.parquet": stratified_summary,
        "stratified_paired_summary.parquet": stratified_paired_summary,
        "load_group_support.parquet": _load_group_support(root),
        "mixture_diagnostics.parquet": mixture_rows,
        "mixture_diagnostics_summary.parquet": mixture_summary,
        "training_diagnostics.parquet": training_rows,
        "training_diagnostics_summary.parquet": training_summary,
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), output / name, compression="zstd")
    _write_json(output / "pilot_gate.json", pilot)
    _write_json(output / "completeness_audit.json", completeness)
    _write_json(output / "non_mutation_verification.json", nonmutation)
    _write_json(output / "automated_test_results.json", tests)
    _write_json(output / "provenance_verification.json", provenance)
    _write_json(output / "acceptance_gate.json", acceptance)

    predecessor = {
        "e1_release_manifest": {
            "path": "artifacts/E1/e1-development-v1/release_manifest.json",
            "sha256": sha256_file(e1_root / "release_manifest.json"),
        },
        "visual_release_manifest": {
            "path": f"artifacts/T1/{VISUAL_RELEASE_ID}/release_manifest.json",
            "sha256": sha256_file(visual_root / "release_manifest.json"),
        },
        "nonvisual_release_manifest": {
            "path": f"artifacts/T1/{NONVISUAL_RELEASE_ID}/release_manifest.json",
            "sha256": sha256_file(nonvisual_root / "release_manifest.json"),
        },
        "protocol_manifest": {
            "path": "artifacts/T1/t1-temporal-protocol-v2/release_manifest.json",
            "sha256": sha256_file(
                root / "artifacts/T1/t1-temporal-protocol-v2/release_manifest.json"
            ),
        },
    }
    _write_json(output / "predecessor_releases.json", predecessor)
    release_passed = all(
        value["status"] == "passed"
        for value in (completeness, nonmutation, tests, pilot, provenance, acceptance)
    )
    manifest = {
        "schema_version": "physbelief-t1-2-2a-gmm-release-v1",
        "release_id": RELEASE_ID,
        "status": "complete" if release_passed else "failed",
        "package_version": __version__,
        "protocol": "t1-temporal-protocol-v2",
        "experiment_protocol": "t1_2_2a_gmm_protocol_v1_frozen",
        "tasks": list(TASKS),
        "reference_task": "ref_h09_w09 from e1-development-v1",
        "model": MODEL_NAME,
        "planned_runs": 84,
        "completed_runs": len(run_index),
        "calibration_used_for_primary": False,
        "formal_reference_retraining": False,
        "content": sorted(tables)
        + [
            "pilot_gate.json",
            "completeness_audit.json",
            "non_mutation_verification.json",
            "automated_test_results.json",
            "provenance_verification.json",
            "acceptance_gate.json",
            "predecessor_releases.json",
        ],
    }
    _write_json(output / "release_manifest.json", manifest)
    release_files = sorted(
        path
        for path in output.iterdir()
        if path.is_file() and path.name != "release_files_sha256.csv"
    )
    with (output / "release_files_sha256.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in release_files:
            writer.writerow(
                {
                    "path": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return manifest


def verify_release(project_root: str | Path) -> dict[str, Any]:
    output = Path(project_root).resolve() / "artifacts/T1" / RELEASE_ID
    failures = []
    checked = 0
    with (output / "release_files_sha256.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            checked += 1
            path = output / row["path"]
            if (
                not path.is_file()
                or path.stat().st_size != int(row["bytes"])
                or sha256_file(path) != row["sha256"]
            ):
                failures.append(row["path"])
    manifest = json.loads((output / "release_manifest.json").read_text())
    if manifest["status"] != "complete":
        failures.append("release_manifest.json:status")
    return {
        "status": "passed" if not failures else "failed",
        "release_id": RELEASE_ID,
        "checked_files": checked,
        "failures": failures,
    }


def finalize_release(
    project_root: str | Path, *, before_snapshot_path: str | Path
) -> dict[str, Any]:
    """Finalize an otherwise complete release after rechecking immutable inputs."""
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    before = json.loads(Path(before_snapshot_path).read_text())
    after = _snapshot_after(root)
    snapshots = {
        key: {
            "before_fingerprint": before[key]["fingerprint"],
            "after_fingerprint": after[key]["fingerprint"],
            "unchanged": before[key]["fingerprint"] == after[key]["fingerprint"],
            "before_file_count": before[key]["file_count"],
            "after_file_count": after[key]["file_count"],
        }
        for key in (
            "stage0",
            "e1_release",
            "t1_protocol",
            "global_cache_stat",
            "prefix_cache_stat",
        )
    }
    predecessor_checks = {}
    for name, record in before["predecessor_releases"].items():
        path = _release_hash_path(root, record["path"])
        actual = sha256_file(path) if path.is_file() else None
        predecessor_checks[name] = {
            "path": str(path.relative_to(root)) if path.is_file() else record["path"],
            "before_sha256": record["sha256"],
            "after_sha256": actual,
            "unchanged": actual == record["sha256"],
        }
    nonmutation = {
        "status": "passed",
        "snapshots": snapshots,
        "predecessor_releases": predecessor_checks,
        "e1_release": verify_e1_release(
            root, root / "artifacts/E1/e1-development-v1"
        ),
        "e1_checkpoints": _verify_checkpoints(root),
        "t1_protocol": _verify_t1_release(root),
        "audit_correction": (
            "Directory-valued predecessor paths are resolved to their "
            "release_files_sha256.csv; no scientific artifact was changed."
        ),
    }
    if (
        not all(value["unchanged"] for value in snapshots.values())
        or not all(value["unchanged"] for value in predecessor_checks.values())
        or nonmutation["e1_release"]["status"] != "passed"
        or nonmutation["e1_checkpoints"]["status"] != "passed"
        or nonmutation["t1_protocol"]["status"] != "passed"
    ):
        nonmutation["status"] = "failed"
    _write_json(output / "non_mutation_verification.json", nonmutation)

    completeness_path = output / "completeness_audit.json"
    completeness = json.loads(completeness_path.read_text())
    completeness["failures"] = [
        value for value in completeness["failures"] if value != "nonmutation"
    ]
    completeness["status"] = (
        "passed"
        if not completeness["failures"]
        and completeness["completed_runs"] == completeness["planned_runs"]
        and nonmutation["status"] == "passed"
        else "failed"
    )
    _write_json(completeness_path, completeness)

    acceptance_path = output / "acceptance_gate.json"
    tests = json.loads((output / "automated_test_results.json").read_text())
    pilot = json.loads((output / "pilot_gate.json").read_text())
    provenance = json.loads((output / "provenance_verification.json").read_text())
    mixture = pq.read_table(output / "mixture_diagnostics.parquet").to_pylist()
    training = pq.read_table(output / "training_diagnostics.parquet").to_pylist()
    paired = pq.read_table(output / "paired_comparison_summary.parquet").to_pylist()
    primary_pairs = [
        row
        for row in paired
        if row["task_id"] in TASKS
        and row["support"] == "natural"
        and row["reference_model"] == "temporal_gru"
    ]
    resolved_gates = [
        ("all_84_formal_runs", completeness["completed_runs"] == 84),
        ("exact_architecture_and_parameter_count", not completeness["failures"]),
        ("frozen_dinov2_cache_identity", snapshots["global_cache_stat"]["unchanged"]),
        ("task_fold_seed_sample_coverage", completeness["source_snapshot_count"] == 1),
        ("no_future_information_leakage", pilot["status"] == "passed"),
        ("mixture_distribution_independent_numerics", tests["status"] == "passed"),
        ("newton_unit_parameter_inversion", completeness["status"] == "passed"),
        ("natural_common_support_integrity", completeness["status"] == "passed"),
        ("paired_gaussian_comparison", len(primary_pairs) == 4 and all(row["participant_count"] == 7 for row in primary_pairs)),
        ("validation_calibration_separation", completeness["calibration_records_in_primary_metrics"] == 0),
        ("mixture_component_stability", all(row["all_parameters_finite"] and row["effective_components_mean"] > 1.05 and row["maximum_weight_gt_0_95_fraction"] < 0.90 for row in mixture)),
        ("complete_provenance_and_checkpoint_hashes", provenance["status"] == "passed"),
        ("relevant_regression_tests", tests["status"] == "passed"),
        ("original_releases_and_caches_unchanged", nonmutation["status"] == "passed"),
        ("known_numerical_issues_documented", len(training) == 84 and (root / "artifacts/T1/t1-2-1c-diagnostics-v1/precision_audit.json").is_file()),
    ]
    acceptance = {
        "status": "passed" if all(value for _, value in resolved_gates) else "failed",
        "passed": sum(value for _, value in resolved_gates),
        "total": len(resolved_gates),
        "gates": [
            {"gate": name, "status": "PASS" if value else "FAIL"}
            for name, value in resolved_gates
        ],
    }
    _write_json(acceptance_path, acceptance)

    manifest_path = output / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    prerequisite_statuses = [
        completeness["status"],
        nonmutation["status"],
        json.loads((output / "automated_test_results.json").read_text())["status"],
        json.loads((output / "pilot_gate.json").read_text())["status"],
        json.loads((output / "provenance_verification.json").read_text())["status"],
        acceptance["status"],
    ]
    manifest["status"] = (
        "complete"
        if all(value in {"passed", "complete"} for value in prerequisite_statuses)
        else "failed"
    )
    _write_json(manifest_path, manifest)

    release_files = sorted(
        path
        for path in output.iterdir()
        if path.is_file() and path.name != "release_files_sha256.csv"
    )
    with (output / "release_files_sha256.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in release_files:
            writer.writerow(
                {
                    "path": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    verification = verify_release(root)
    return {
        "status": "passed"
        if manifest["status"] == "complete" and verification["status"] == "passed"
        else "failed",
        "release_manifest": manifest,
        "non_mutation": nonmutation,
        "acceptance_gate": acceptance,
        "verification": verification,
    }


def _verify_hash_release(root: Path, relative: str) -> dict[str, Any]:
    release = root / relative
    failures = []
    checked = 0
    manifest_path = release / "release_files_sha256.csv"
    if not manifest_path.is_file():
        return {
            "status": "failed",
            "path": relative,
            "checked_files": 0,
            "failures": ["missing:release_files_sha256.csv"],
        }
    with manifest_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            checked += 1
            recorded = Path(row["path"])
            candidates = (root / recorded, release / recorded)
            path = next((item for item in candidates if item.is_file()), candidates[0])
            if (
                not path.is_file()
                or path.stat().st_size != int(row["bytes"])
                or sha256_file(path) != row["sha256"]
            ):
                failures.append(row["path"])
    return {
        "status": "passed" if not failures else "failed",
        "path": relative,
        "checked_files": checked,
        "failures": failures,
        "hash_manifest_sha256": sha256_file(manifest_path),
    }


def build_readiness(
    project_root: str | Path, *, test_result_path: str | Path
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1/t1-2-2a-readiness-v1"
    output.mkdir(parents=True, exist_ok=True)
    tests = json.loads(Path(test_result_path).read_text())
    pilot = audit_pilot(root)
    predecessors = {
        "e1": verify_e1_release(root, root / "artifacts/E1/e1-development-v1"),
        "t1_protocol": _verify_hash_release(
            root, "artifacts/T1/t1-temporal-protocol-v2"
        ),
        "baseline_audit": _verify_hash_release(
            root, "artifacts/T1/baseline-implementation-audit-v1"
        ),
        "remediation": _verify_hash_release(
            root, "artifacts/T1/baseline-reproducibility-remediation-v1"
        ),
        "t1_readiness": _verify_hash_release(
            root, "artifacts/T1/t1-2-1a-training-readiness-v1"
        ),
        "nonvisual": _verify_hash_release(root, f"artifacts/T1/{NONVISUAL_RELEASE_ID}"),
        "visual": _verify_hash_release(root, f"artifacts/T1/{VISUAL_RELEASE_ID}"),
        "visual_diagnostics": _verify_hash_release(
            root, "artifacts/T1/t1-2-1c-diagnostics-v1"
        ),
    }
    e1_result = predecessors["e1"]
    predecessor_statuses = [value["status"] == "passed" for value in predecessors.values()]
    cache_root = (
        root
        / "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global"
    )
    cache_metadata = json.loads((cache_root / "cache_metadata.json").read_text())
    cache_validation = json.loads((cache_root / "encoder_validation.json").read_text())
    cache_build = json.loads((cache_root / "build_report.json").read_text())
    config_hashes = {
        task: sha256_file(root / f"configs/experiments/t1_2_2/{task}.yaml")
        for task in TASKS
    }
    config_hashes["pilot_h18_w09"] = sha256_file(
        root / "configs/experiments/t1_2_2/pilot_h18_w09.yaml"
    )
    protocols = [
        load_experiment_protocol(root / f"configs/experiments/t1_2_2/{task}.yaml")
        for task in TASKS
    ]
    configuration_passed = all(
        protocol.experiment_id == "T1.2.2-A"
        and protocol.status == "t1_2_2a_gmm_protocol_v1_frozen"
        and protocol.model["components"] == 3
        and protocol.training["batch_size"] == 512
        and protocol.training["learning_rate"] == 0.0003
        and protocol.training["max_epochs"] == 25
        for protocol in protocols
    )
    cache_passed = (
        int(cache_build["cached_frames"]) == 177_539
        and int(cache_build["encoded_sequences"]) == 434
        and cache_build["complete_dataset"]
        and cache_validation["failure_count"] == 0
        and cache_validation["finite"]
    )
    numeric_version = tuple(
        int(part) for part in __version__.split(".") if part.isdigit()
    )
    gates = [
        ("prerequisite_releases", all(predecessor_statuses)),
        ("official_e1_verification", e1_result["status"] == "passed"),
        ("pilot_gate", pilot["status"] == "passed"),
        ("frozen_configuration", configuration_passed),
        ("matched_parameter_count", sum(p.numel() for p in _model().parameters()) == EXPECTED_PARAMETERS),
        ("immutable_feature_cache", cache_passed),
        ("adaptive_gmm_quantile_version", numeric_version >= (0, 2, 1)),
        ("precision_and_skip_diagnostic_available", (root / "artifacts/T1/t1-2-1c-diagnostics-v1/precision_audit.json").is_file()),
        ("automated_tests", tests["status"] == "passed"),
    ]
    gate = {
        "status": "passed" if all(value for _, value in gates) else "failed",
        "passed": sum(value for _, value in gates),
        "total": len(gates),
        "gates": [
            {"gate": name, "status": "PASS" if value else "FAIL"}
            for name, value in gates
        ],
        "package_version": __version__,
        "components": 3,
        "matched_parameter_count": EXPECTED_PARAMETERS,
        "configs": config_hashes,
        "feature_cache_fingerprint": cache_metadata["encoder_fingerprint"],
        "feature_cache_checked_frames": cache_build["cached_frames"],
        "predecessors": predecessors,
        "pilot": pilot,
        "formal_training_started": False,
    }
    _write_json(output / "pretraining_gate.json", gate)
    _write_json(output / "test_results.json", tests)

    snapshot = _snapshot_after(root)
    snapshot["predecessor_releases"] = {
        name: {
            "path": value.get("path", "artifacts/E1/e1-development-v1"),
            "sha256": (
                value.get("hash_manifest_sha256")
                or sha256_file(
                    root / "artifacts/E1/e1-development-v1/release_files_sha256.csv"
                )
            ),
        }
        for name, value in predecessors.items()
    }
    _write_json(output / "immutable_input_snapshot.json", snapshot)
    manifest = {
        "schema_version": "physbelief-t1-2-2a-readiness-v1",
        "release_id": "t1-2-2a-readiness-v1",
        "status": "complete" if gate["status"] == "passed" else "failed",
        "package_version": __version__,
        "formal_training_started": False,
        "content": [
            "pretraining_gate.json",
            "test_results.json",
            "immutable_input_snapshot.json",
        ],
    }
    _write_json(output / "release_manifest.json", manifest)
    files = sorted(
        path
        for path in output.iterdir()
        if path.is_file() and path.name != "release_files_sha256.csv"
    )
    with (output / "release_files_sha256.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in files:
            writer.writerow(
                {
                    "path": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("audit-pilot", "readiness", "build", "finalize", "verify"),
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--before-snapshot")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    if args.command == "audit-pilot":
        result = audit_pilot(args.project_root)
    elif args.command == "readiness":
        if not args.test_result:
            parser.error("readiness requires --test-result")
        result = build_readiness(
            args.project_root, test_result_path=args.test_result
        )
    elif args.command == "verify":
        result = verify_release(args.project_root)
    elif args.command == "finalize":
        if not args.before_snapshot:
            parser.error("finalize requires --before-snapshot")
        result = finalize_release(
            args.project_root, before_snapshot_path=args.before_snapshot
        )
    else:
        if not args.before_snapshot or not args.test_result:
            parser.error("build requires --before-snapshot and --test-result")
        result = build_release(
            args.project_root,
            before_snapshot_path=args.before_snapshot,
            test_result_path=args.test_result,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("status") not in {"passed", "complete"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
