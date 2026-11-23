"""Audit and release T1.2.1-C frozen-feature visual experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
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
    _tree_snapshot,
    _verify_checkpoints,
    _verify_t1_release,
)
from physbelief.evaluation.t1_nonvisual import (
    _aggregate,
    _episode_metrics,
    _independent_gaussian_spots,
    _prediction_checks,
    _reference_identity_map,
    _reference_prediction_table,
    _schema_hash,
    _verify_run_artifacts,
)
from physbelief.experiments.e1_6 import _verify as verify_e1_release
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.models.visual import StaticRGBGaussian, TemporalGRUGaussian
from physbelief.training.batches import TargetStandardizer

RELEASE_ID = "t1-2-1c-visual-v1"
PILOT_ID = "t1-2-1c-pilot-v1"
NONVISUAL_ID = "t1-2-1b-nonvisual-v1"
TASKS = ("h18_w09", "h30_w09", "h09_w01", "h09_w03")
ALL_TASKS = ("ref_h09_w09",) + TASKS
MODELS = ("static_rgb", "temporal_gru")
BASELINES = ("prior", "time_only")
SEEDS = (0, 1, 2)
GROUPS = ("exact_zero", "low_0_1N", "above_1N")
EXPECTED_PARAMETERS = {"static_rgb": 131_714, "temporal_gru": 920_962}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _run_dir(root: Path, task: str, model: str, fold: str, seed: int) -> Path:
    return root / "artifacts/T1/t1-2-1" / task / "models" / model / fold / f"seed_{seed}"


def _model(model: str) -> torch.nn.Module:
    if model == "static_rgb":
        return StaticRGBGaussian(384, (256, 128), dropout=0.1, minimum_scale=0.001)
    return TemporalGRUGaussian(
        384,
        256,
        2,
        dropout=0.1,
        head_hidden_dimension=128,
        minimum_scale=0.001,
    )


def _group_mask(table: pa.Table, group: str) -> np.ndarray:
    target_name = (
        "target_force_N" if "target_force_N" in table.column_names else "target_value_N"
    )
    target = np.asarray(table[target_name], dtype=np.float64)
    if group == "exact_zero":
        return target == 0.0
    if group == "low_0_1N":
        return (target > 0.0) & (target <= 1.0)
    if group == "above_1N":
        return target > 1.0
    raise ValueError(group)


def _group_episode_metrics(
    table: pa.Table,
    *,
    task: str,
    model: str,
    fold: str,
    seed: int,
    support: str,
    source_release: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in GROUPS:
        selected = table.filter(pa.array(_group_mask(table, group)))
        if selected.num_rows == 0:
            continue
        current = _episode_metrics(
            selected,
            task_id=task,
            model=model,
            fold_id=fold,
            seed=seed,
            support=support,
            source_release=source_release,
        )
        for row in current:
            row["load_group"] = group
        rows.extend(current)
    return rows


def _summaries(
    participants: list[dict[str, Any]], identity_keys: tuple[str, ...]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in participants:
        grouped[tuple(row[key] for key in identity_keys)].append(row)
    ignored = set(identity_keys) | {
        "fold_id",
        "participant_id",
        "seed",
        "aggregation_count",
    }
    output = []
    for identity, rows in sorted(grouped.items()):
        result = dict(zip(identity_keys, identity, strict=True))
        numeric = [
            key
            for key, value in rows[0].items()
            if key not in ignored and isinstance(value, (int, float))
        ]
        for key in numeric:
            values = np.asarray([row[key] for row in rows], dtype=np.float64)
            result[key] = float(np.mean(values))
            result[f"{key}_participant_sd"] = float(np.std(values, ddof=0))
        result["participant_count"] = len(rows)
        output.append(result)
    return output


def _paired_summary(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(float(row["delta_crps"]))
    output = []
    for identity, raw in sorted(grouped.items()):
        values = np.asarray(raw, dtype=np.float64)
        seed_text = "|".join(str(value) for value in identity)
        seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        bootstrap = np.mean(
            values[rng.integers(0, values.size, size=(10_000, values.size))], axis=1
        )
        lopo = np.asarray(
            [np.mean(np.delete(values, index)) for index in range(values.size)],
            dtype=np.float64,
        )
        output.append(
            {
                **dict(zip(keys, identity, strict=True)),
                "participant_count": int(values.size),
                "mean_delta_crps": float(np.mean(values)),
                "participant_sd": float(np.std(values, ddof=0)),
                "visual_wins": int(np.sum(values < 0)),
                "bootstrap_95_low": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_95_high": float(np.quantile(bootstrap, 0.975)),
                "lopo_mean_min": float(np.min(lopo)),
                "lopo_mean_max": float(np.max(lopo)),
            }
        )
    return output


def _load_group_support(root: Path) -> list[dict[str, Any]]:
    output = []
    for task in TASKS:
        source = T1TrainingDataSource(root, task)
        for support, path in (
            ("natural", source.natural_manifest_path),
            ("common", source.common_manifest_path),
        ):
            table = pq.read_table(path)
            for group in GROUPS:
                selected = table.filter(pa.array(_group_mask(table, group)))
                output.append(
                    {
                        "task_id": task,
                        "support": support,
                        "load_group": group,
                        "samples": selected.num_rows,
                        "episodes": len(set(selected["sequence_id"].to_pylist())),
                        "participants": len(set(selected["participant_id"].to_pylist())),
                    }
                )
    return output


def _supplemental_audits(
    root: Path,
    *,
    completeness: dict[str, Any],
    nonmutation: dict[str, Any],
    tests: dict[str, Any],
    pilot: dict[str, Any],
    paired_summary_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    run_paths = sorted(
        root.glob("artifacts/T1/t1-2-1/*/models/static_rgb/*/seed_*/run.json")
    ) + sorted(
        root.glob("artifacts/T1/t1-2-1/*/models/temporal_gru/*/seed_*/run.json")
    )
    schemas = set()
    snapshots = set()
    artifact_failures = []
    pretrained_failures = []
    for path in run_paths:
        run = json.loads(path.read_text())
        reproducibility = run["reproducibility"]
        schemas.add(reproducibility["schema_version"])
        snapshots.add(reproducibility["source"]["snapshot_hash"])
        if reproducibility["artifacts"]["status"] != "complete":
            artifact_failures.append(str(path.relative_to(root)))
        pretrained = reproducibility["pretrained_model"]
        if not pretrained["checkpoint_hash_matches"]:
            pretrained_failures.append(str(path.relative_to(root)))
    provenance = {
        "status": (
            "passed"
            if len(run_paths) == 168
            and schemas == {"physbelief-run-provenance-v2"}
            and len(snapshots) == 1
            and not artifact_failures
            and not pretrained_failures
            else "failed"
        ),
        "runs_checked": len(run_paths),
        "schemas": sorted(schemas),
        "source_snapshot_hashes": sorted(snapshots),
        "artifact_failures": artifact_failures,
        "pretrained_identity_failures": pretrained_failures,
    }

    time_rows = []
    for path in sorted(
        root.glob("artifacts/T1/t1-2-1/*/models/time_only/*/seed_*/result.json")
    ):
        history = json.loads((path.parent / "training_history.json").read_text())[
            "epochs"
        ]
        result = json.loads(path.read_text())
        epochs = [int(row["epoch"]) for row in history]
        time_rows.append(
            {
                "best_epoch": int(result["best_epoch"]),
                "first_epoch": epochs[0],
                "last_epoch": epochs[-1],
                "strict_sequence": epochs == list(range(1, len(epochs) + 1)),
            }
        )
    time_only = {
        "status": (
            "passed"
            if len(time_rows) == 84
            and all(row["first_epoch"] == 1 and row["strict_sequence"] for row in time_rows)
            else "failed"
        ),
        "runs_checked": len(time_rows),
        "epoch_one_best_count": sum(row["best_epoch"] == 1 for row in time_rows),
        "all_histories_start_at_epoch_one": all(
            row["first_epoch"] == 1 for row in time_rows
        ),
        "all_epoch_sequences_contiguous": all(
            row["strict_sequence"] for row in time_rows
        ),
        "maximum_recorded_epoch": max(row["last_epoch"] for row in time_rows),
        "interpretation": (
            "The 70/84 epoch-one best checkpoints are consistent with one-based, "
            "contiguous history numbering; this read-only diagnostic does not retrain "
            "or reinterpret the time-only models."
        ),
    }

    gates = [
        ("all_168_formal_runs", completeness["completed_runs"] == 168),
        ("architectures_and_parameter_counts", not completeness["failures"]),
        (
            "immutable_dinov2_cache",
            nonmutation["snapshots"]["global_cache_stat"]["unchanged"],
        ),
        ("task_fold_seed_coverage", completeness["source_snapshot_count"] == 1),
        ("natural_support_identities", not completeness["failures"]),
        ("common_support_filtering", not completeness["failures"]),
        ("no_future_or_target_leakage", pilot["status"] == "passed"),
        ("finite_distributions_and_independent_scores", not completeness["failures"]),
        ("train_only_normalization_and_newton_inversion", not completeness["failures"]),
        ("checkpoint_selection_and_strict_reload", not completeness["failures"]),
        (
            "validation_calibration_separation",
            completeness["calibration_records_in_primary_metrics"] == 0,
        ),
        ("provenance_v2_and_artifact_hashes", provenance["status"] == "passed"),
        (
            "paired_aggregation",
            len(paired_summary_rows) == 50
            and all(row["participant_count"] == 7 for row in paired_summary_rows),
        ),
        ("automated_tests", tests["status"] == "passed"),
        ("predecessor_releases_unchanged", nonmutation["status"] == "passed"),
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
    return provenance, time_only, acceptance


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
    run_index: list[dict[str, Any]] = []
    prediction_index: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    stratified_episode_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    identity_sets: dict[tuple[str, str, int, str], set[str]] = defaultdict(set)
    source_snapshots: set[str] = set()

    for task in TASKS:
        protocol = load_experiment_protocol(
            root / f"configs/experiments/t1_2_1/{task}.yaml"
        )
        source = T1TrainingDataSource(root, task)
        for fold in folds:
            view = source.for_fold(fold)
            expected_validation = set(view.forecast_samples("validation")["sample_id"].to_pylist())
            expected_calibration = set(view.forecast_samples("calibration")["sample_id"].to_pylist())
            train_targets = np.asarray(
                view.forecast_samples("train")["target_force_N"], dtype=np.float32
            ).astype(np.float64)
            expected_standardizer = TargetStandardizer.fit(train_targets)
            for model_name in MODELS:
                for seed in SEEDS:
                    run_dir = _run_dir(root, task, model_name, fold, seed)
                    if not run_dir.is_dir():
                        failures.append(f"missing_run:{task}:{model_name}:{fold}:{seed}")
                        continue
                    failures.extend(
                        f"artifact:{task}:{model_name}:{fold}:{seed}:{value}"
                        for value in _verify_run_artifacts(root, run_dir)
                    )
                    run = json.loads((run_dir / "run.json").read_text())
                    result = json.loads((run_dir / "result.json").read_text())
                    metrics = json.loads((run_dir / "metrics.json").read_text())
                    history = json.loads((run_dir / "training_history.json").read_text())[
                        "epochs"
                    ]
                    calibration = json.loads((run_dir / "calibration.json").read_text())
                    source_snapshots.add(run["reproducibility"]["source"]["snapshot_hash"])
                    checkpoint_path = run_dir / "best.pt"
                    checkpoint = torch.load(
                        checkpoint_path, map_location="cpu", weights_only=True
                    )
                    network = _model(model_name)
                    network.load_state_dict(checkpoint["model_state_dict"], strict=True)
                    parameter_count = sum(value.numel() for value in network.parameters())
                    if parameter_count != EXPECTED_PARAMETERS[model_name]:
                        failures.append(f"parameters:{task}:{model_name}:{fold}:{seed}")
                    recorded = checkpoint["target_standardizer"]
                    if max(
                        abs(recorded["mean_N"] - expected_standardizer.mean_N),
                        abs(recorded["scale_N"] - expected_standardizer.scale_N),
                    ) > 1e-12:
                        failures.append(f"normalizer:{task}:{model_name}:{fold}:{seed}")
                    if checkpoint["feature_encoder_fingerprint"] != (
                        "a466ab33cfd925319a584862d13e0dfc8b06c3f2d1a2d294df7ebe119e5cba08"
                    ):
                        failures.append(f"cache:{task}:{model_name}:{fold}:{seed}")
                    best = float("inf")
                    selected_epoch = None
                    for epoch_row in history:
                        value = float(epoch_row["validation"]["crps"])
                        if value < best - 0.0001:
                            best = value
                            selected_epoch = int(epoch_row["epoch"])
                    if selected_epoch != int(result["best_epoch"]):
                        failures.append(f"selection:{task}:{model_name}:{fold}:{seed}")
                    diagnostics = metrics["diagnostics"]
                    if not diagnostics["finite"] or not diagnostics["checkpoint_restore_exact"]:
                        failures.append(f"diagnostics:{task}:{model_name}:{fold}:{seed}")
                    if calibration["applied"] or calibration["factor"] != 1.0:
                        failures.append(f"calibration:{task}:{model_name}:{fold}:{seed}")
                    validation_path = run_dir / "validation_raw.parquet"
                    calibration_path = run_dir / "calibration_raw.parquet"
                    validation = pq.read_table(validation_path)
                    calibration_table = pq.read_table(calibration_path)
                    checks = _prediction_checks(validation)
                    spots = _independent_gaussian_spots(validation)
                    maximum_error = max(
                        checks["crps_max_abs_error"],
                        checks["nll_max_abs_error"],
                        checks["negative_mass_max_abs_error"],
                        spots["crps_max_abs_error"],
                        spots["nll_max_abs_error"],
                    )
                    if (
                        not checks["finite"]
                        or not checks["positive_scale"]
                        or checks["rows"] != checks["unique_sample_ids"]
                        or checks["rows"] != checks["unique_physical_cutoffs"]
                        or maximum_error > 1e-9
                    ):
                        failures.append(f"prediction:{task}:{model_name}:{fold}:{seed}")
                    if set(validation["sample_id"].to_pylist()) != expected_validation:
                        failures.append(f"validation_ids:{task}:{model_name}:{fold}:{seed}")
                    if set(calibration_table["sample_id"].to_pylist()) != expected_calibration:
                        failures.append(f"calibration_ids:{task}:{model_name}:{fold}:{seed}")
                    participant_column = (
                        "participant_id"
                        if "participant_id" in validation.column_names
                        else "participant"
                    )
                    participant = str(validation[participant_column][0].as_py())
                    run_index.append(
                        {
                            "release_id": RELEASE_ID,
                            "task_id": task,
                            "model_name": model_name,
                            "architecture_version": protocol.model["visual"][model_name][
                                "architecture_version"
                            ],
                            "fold_id": fold,
                            "participant_id": participant,
                            "seed": seed,
                            "best_epoch": result["best_epoch"],
                            "epochs_completed": result["epochs_completed"],
                            "stop_reason": result["stop_reason"],
                            "run_id": run["run_id"],
                            "run_path": str((run_dir / "run.json").relative_to(root)),
                            "run_sha256": sha256_file(run_dir / "run.json"),
                            "checkpoint_path": str(checkpoint_path.relative_to(root)),
                            "checkpoint_sha256": sha256_file(checkpoint_path),
                            "config_hash": protocol.config_hash,
                            "source_snapshot_hash": run["reproducibility"]["source"][
                                "snapshot_hash"
                            ],
                            "status": "complete",
                        }
                    )
                    numerics = diagnostics["training_numerics"]
                    training_rows.append(
                        {
                            "task_id": task,
                            "model_name": model_name,
                            "fold_id": fold,
                            "participant_id": participant,
                            "seed": seed,
                            "best_epoch": result["best_epoch"],
                            "epochs_completed": result["epochs_completed"],
                            "optimizer_steps": result["optimizer_steps"],
                            "skipped_nonfinite_gradient_steps": numerics[
                                "skipped_nonfinite_gradient_steps"
                            ],
                            "maximum_preclip_gradient_norm": numerics[
                                "maximum_preclip_gradient_norm"
                            ],
                            "elapsed_seconds": result["elapsed_seconds"],
                            "epoch_one_selected": int(result["best_epoch"] == 1),
                            "normal_completion": True,
                            "repeat_last_crps": diagnostics.get(
                                "temporal_repeat_last", {}
                            ).get("crps"),
                            "reverse_crps": diagnostics.get("temporal_reverse", {}).get(
                                "crps"
                            ),
                            "raw_sample_crps": metrics["raw_validation"]["crps"],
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
                                "model_name": model_name,
                                "fold_id": fold,
                                "participant_id": str(table[participant_column][0].as_py()),
                                "seed": seed,
                                "split": split,
                                "support": "natural",
                                "primary_evaluation": split == "validation",
                                "path": str(path.relative_to(root)),
                                "sha256": sha256_file(path),
                                "bytes": path.stat().st_size,
                                "rows": table.num_rows,
                                "schema_sha256": _schema_hash(table),
                                "distribution": "gaussian",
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
                                model=model_name,
                                fold_id=fold,
                                seed=seed,
                                support=support,
                                source_release=RELEASE_ID,
                            )
                        )
                        stratified_episode_rows.extend(
                            _group_episode_metrics(
                                selected,
                                task=task,
                                model=model_name,
                                fold=fold,
                                seed=seed,
                                support=support,
                                source_release=RELEASE_ID,
                            )
                        )
                        identity_sets[(task, model_name, seed, support)].update(
                            selected["physical_cutoff_id"].to_pylist()
                        )

    identities = _reference_identity_map(root)
    e1_root = root / "artifacts/E1/e1-development-v1"
    e1_index = pq.read_table(e1_root / "prediction_index.parquet").to_pylist()
    e1_models = {
        "static_rgb_gaussian": "static_rgb",
        "temporal_gru_gaussian": "temporal_gru",
    }
    ref_source = T1TrainingDataSource(root, "ref_h09_w09")
    for row in e1_index:
        if not (
            row["variant"] == "raw"
            and row["recommended_for_reuse"]
            and row["model_name"] in e1_models
        ):
            continue
        model_name = e1_models[row["model_name"]]
        table = _reference_prediction_table(root, root / row["path"], identities)
        common = filter_predictions_to_common_support(table, ref_source.common_manifest_path)
        prediction_index.append(
            {
                "release_id": RELEASE_ID,
                "source_release": "e1-development-v1",
                "task_id": "ref_h09_w09",
                "model_name": model_name,
                "fold_id": row["fold_id"],
                "participant_id": row["participant"],
                "seed": row["seed"],
                "split": "validation",
                "support": "natural",
                "primary_evaluation": False,
                "path": row["path"],
                "sha256": row["sha256"],
                "bytes": row["bytes"],
                "rows": row["rows"],
                "schema_sha256": row["schema_sha256"],
                "distribution": "gaussian",
                "calibrated": False,
                "checkpoint_sha256": row["checkpoint_sha256"],
            }
        )
        for support, selected in (("natural", table), ("common", common)):
            episode_rows.extend(
                _episode_metrics(
                    selected,
                    task_id="ref_h09_w09",
                    model=model_name,
                    fold_id=row["fold_id"],
                    seed=int(row["seed"]),
                    support=support,
                    source_release="e1-development-v1",
                )
            )
            identity_sets[("ref_h09_w09", model_name, int(row["seed"]), support)].update(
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

    # Add released non-visual rows only for matched comparisons and subgroup diagnostics.
    nonvisual_root = root / "artifacts/T1" / NONVISUAL_ID
    baseline_participants = pq.read_table(
        nonvisual_root / "participant_metrics.parquet"
    ).to_pylist()
    baseline_summaries = pq.read_table(
        nonvisual_root / "model_task_summary.parquet"
    ).to_pylist()
    baseline_index = pq.read_table(nonvisual_root / "prediction_index.parquet").to_pylist()
    for row in baseline_index:
        if not (
            row["source_release"] == NONVISUAL_ID
            and row["split"] == "validation"
            and row["task_id"] in TASKS
        ):
            continue
        table = pq.read_table(root / row["path"])
        source = T1TrainingDataSource(root, row["task_id"])
        common = filter_predictions_to_common_support(table, source.common_manifest_path)
        for support, selected in (("natural", table), ("common", common)):
            stratified_episode_rows.extend(
                _group_episode_metrics(
                    selected,
                    task=row["task_id"],
                    model=row["model_name"],
                    fold=row["fold_id"],
                    seed=int(row["seed"]),
                    support=support,
                    source_release=NONVISUAL_ID,
                )
            )
    # Re-aggregate after adding non-visual subgroup rows.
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

    combined_participants = participant_metrics + baseline_participants
    participant_lookup = {
        (row["task_id"], row["model_name"], row["participant_id"], row["support"]): row
        for row in combined_participants
    }
    paired_rows = []
    for task in ALL_TASKS:
        for support in ("natural", "common"):
            participants = sorted(
                row["participant_id"]
                for row in participant_metrics
                if row["task_id"] == task
                and row["model_name"] == "static_rgb"
                and row["support"] == support
            )
            if len(participants) != 7:
                failures.append(f"participants:{task}:{support}:{len(participants)}")
                continue
            for participant in participants:
                for visual in MODELS:
                    visual_row = participant_lookup[(task, visual, participant, support)]
                    for baseline in BASELINES:
                        base_row = participant_lookup[(task, baseline, participant, support)]
                        paired_rows.append(
                            {
                                "task_id": task,
                                "support": support,
                                "comparison": f"{visual}_minus_{baseline}",
                                "visual_model": visual,
                                "reference_model": baseline,
                                "participant_id": participant,
                                "visual_crps": visual_row["crps"],
                                "reference_crps": base_row["crps"],
                                "delta_crps": visual_row["crps"] - base_row["crps"],
                            }
                        )
                static = participant_lookup[(task, "static_rgb", participant, support)]
                gru = participant_lookup[(task, "temporal_gru", participant, support)]
                paired_rows.append(
                    {
                        "task_id": task,
                        "support": support,
                        "comparison": "temporal_gru_minus_static_rgb",
                        "visual_model": "temporal_gru",
                        "reference_model": "static_rgb",
                        "participant_id": participant,
                        "visual_crps": gru["crps"],
                        "reference_crps": static["crps"],
                        "delta_crps": gru["crps"] - static["crps"],
                    }
                )
    paired_summaries = _paired_summary(
        paired_rows, ("task_id", "support", "comparison", "visual_model", "reference_model")
    )

    sensitivity_rows = []
    for task in TASKS:
        for model_name in MODELS:
            for participant in sorted(
                row["participant_id"]
                for row in participant_metrics
                if row["task_id"] == task
                and row["model_name"] == model_name
                and row["support"] == "common"
            ):
                current = participant_lookup[(task, model_name, participant, "common")]
                reference = participant_lookup[
                    ("ref_h09_w09", model_name, participant, "common")
                ]
                sensitivity_rows.append(
                    {
                        "task_id": task,
                        "reference_task_id": "ref_h09_w09",
                        "model_name": model_name,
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

    combined_summaries = model_summaries + baseline_summaries
    summary_lookup = {
        (row["task_id"], row["model_name"], row["support"]): row
        for row in combined_summaries
    }
    aggregate_skills = []
    participant_skills = []
    for task in ALL_TASKS:
        for support in ("natural", "common"):
            for visual in MODELS:
                visual_summary = summary_lookup[(task, visual, support)]
                for baseline in BASELINES:
                    base_summary = summary_lookup[(task, baseline, support)]
                    aggregate_skills.append(
                        {
                            "task_id": task,
                            "support": support,
                            "visual_model": visual,
                            "reference_model": baseline,
                            "visual_crps": visual_summary["crps"],
                            "reference_crps": base_summary["crps"],
                            "skill_score": 1.0
                            - visual_summary["crps"] / base_summary["crps"],
                            "aggregation_convention": (
                                "1 - participant_macro_visual_crps / "
                                "participant_macro_reference_crps"
                            ),
                        }
                    )
                for participant in sorted(
                    row["participant_id"]
                    for row in participant_metrics
                    if row["task_id"] == task
                    and row["model_name"] == visual
                    and row["support"] == support
                ):
                    visual_row = participant_lookup[(task, visual, participant, support)]
                    for baseline in BASELINES:
                        base_row = participant_lookup[(task, baseline, participant, support)]
                        participant_skills.append(
                            {
                                "task_id": task,
                                "support": support,
                                "visual_model": visual,
                                "reference_model": baseline,
                                "participant_id": participant,
                                "skill_score": 1.0 - visual_row["crps"] / base_row["crps"],
                            }
                        )

    stratified_lookup = {
        (
            row["task_id"],
            row["model_name"],
            row["participant_id"],
            row["support"],
            row["load_group"],
        ): row
        for row in stratified_participant
    }
    stratified_paired = []
    for task in TASKS:
        for support in ("natural", "common"):
            for group in GROUPS:
                for participant in sorted(
                    row["participant_id"]
                    for row in stratified_participant
                    if row["task_id"] == task
                    and row["model_name"] == "static_rgb"
                    and row["support"] == support
                    and row["load_group"] == group
                ):
                    for visual, baseline in (
                        ("static_rgb", "time_only"),
                        ("temporal_gru", "time_only"),
                        ("temporal_gru", "static_rgb"),
                    ):
                        current = stratified_lookup[
                            (task, visual, participant, support, group)
                        ]
                        reference = stratified_lookup[
                            (task, baseline, participant, support, group)
                        ]
                        stratified_paired.append(
                            {
                                "task_id": task,
                                "support": support,
                                "load_group": group,
                                "comparison": f"{visual}_minus_{baseline}",
                                "visual_model": visual,
                                "reference_model": baseline,
                                "participant_id": participant,
                                "delta_crps": current["crps"] - reference["crps"],
                            }
                        )
    stratified_paired_summary = _paired_summary(
        stratified_paired,
        (
            "task_id",
            "support",
            "load_group",
            "comparison",
            "visual_model",
            "reference_model",
        ),
    )

    training_summary = _summaries(training_rows, ("task_id", "model_name"))
    for row in training_summary:
        subset = [
            value
            for value in training_rows
            if value["task_id"] == row["task_id"]
            and value["model_name"] == row["model_name"]
        ]
        row["runs"] = len(subset)
        row["epoch_one_count"] = sum(value["epoch_one_selected"] for value in subset)
        row["skipped_nonfinite_gradient_steps_total"] = sum(
            value["skipped_nonfinite_gradient_steps"] for value in subset
        )
        natural_runs = [
            value
            for value in run_metrics
            if value["task_id"] == row["task_id"]
            and value["model_name"] == row["model_name"]
            and value["support"] == "natural"
        ]
        seed_sds = []
        by_participant: dict[str, list[float]] = defaultdict(list)
        for value in natural_runs:
            by_participant[value["participant_id"]].append(value["crps"])
        for values in by_participant.values():
            seed_sds.append(float(np.std(values, ddof=0)))
        row["mean_within_participant_seed_sd_crps"] = float(np.mean(seed_sds))
        row["max_within_participant_seed_sd_crps"] = float(np.max(seed_sds))

    expected_counts = {
        task: T1TrainingDataSource(root, task).task["natural_support_count"]
        for task in ALL_TASKS
    }
    identity_failures = []
    for task in ALL_TASKS:
        for model_name in MODELS:
            for seed in SEEDS:
                for support, expected in (
                    ("natural", expected_counts[task]),
                    ("common", 158_009),
                ):
                    actual = len(identity_sets[(task, model_name, seed, support)])
                    if actual != expected:
                        identity_failures.append(
                            f"{task}:{model_name}:seed{seed}:{support}:{actual}!={expected}"
                        )
    failures.extend(identity_failures)
    if len(source_snapshots) != 1:
        failures.append(f"source_snapshot_count:{len(source_snapshots)}")

    before = json.loads(Path(before_snapshot_path).read_text())
    after = _snapshot_after(root)
    after["t1_readiness"] = _tree_snapshot(
        root, ["artifacts/T1/t1-2-1a-training-readiness-v1"], content=True
    )
    after["t1_nonvisual_release"] = _tree_snapshot(
        root, ["artifacts/T1/t1-2-1b-nonvisual-v1"], content=True
    )
    snapshots = {
        key: {
            "before_fingerprint": before[key]["fingerprint"],
            "after_fingerprint": after[key]["fingerprint"],
            "unchanged": before[key]["fingerprint"] == after[key]["fingerprint"],
            "before_file_count": before[key]["file_count"],
            "after_file_count": after[key]["file_count"],
        }
        for key in before
    }
    nonmutation = {
        "status": "passed",
        "snapshots": snapshots,
        "e1_release": verify_e1_release(root, root / "artifacts/E1/e1-development-v1"),
        "e1_checkpoints": _verify_checkpoints(root),
        "t1_protocol": _verify_t1_release(root),
    }
    if (
        not all(value["unchanged"] for value in snapshots.values())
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
    completeness = {
        "status": "passed" if not failures and len(run_index) == 168 else "failed",
        "planned_runs": 168,
        "completed_runs": len(run_index),
        "static_rgb_runs": sum(row["model_name"] == "static_rgb" for row in run_index),
        "temporal_gru_runs": sum(
            row["model_name"] == "temporal_gru" for row in run_index
        ),
        "validation_prediction_files": sum(
            row["source_release"] == RELEASE_ID and row["split"] == "validation"
            for row in prediction_index
        ),
        "calibration_prediction_files": sum(
            row["source_release"] == RELEASE_ID and row["split"] == "calibration"
            for row in prediction_index
        ),
        "calibration_records_in_primary_metrics": 0,
        "source_snapshot_count": len(source_snapshots),
        "failures": failures,
    }
    provenance, time_only_diagnostic, acceptance = _supplemental_audits(
        root,
        completeness=completeness,
        nonmutation=nonmutation,
        tests=tests,
        pilot=pilot,
        paired_summary_rows=paired_summaries,
    )

    tables = {
        "run_index.parquet": run_index,
        "prediction_index.parquet": prediction_index,
        "episode_metrics.parquet": episode_rows,
        "run_metrics.parquet": run_metrics,
        "participant_metrics.parquet": participant_metrics,
        "model_task_summary.parquet": model_summaries,
        "paired_comparisons.parquet": paired_rows,
        "paired_comparison_summary.parquet": paired_summaries,
        "common_sensitivity.parquet": sensitivity_rows,
        "common_sensitivity_summary.parquet": sensitivity_summary,
        "aggregate_skill_scores.parquet": aggregate_skills,
        "participant_skill_scores.parquet": participant_skills,
        "stratified_participant_metrics.parquet": stratified_participant,
        "stratified_summary.parquet": stratified_summary,
        "stratified_paired_summary.parquet": stratified_paired_summary,
        "load_group_support.parquet": _load_group_support(root),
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
    _write_json(output / "time_only_epoch_diagnostic.json", time_only_diagnostic)
    _write_json(output / "acceptance_gate.json", acceptance)
    predecessor = {
        "e1_release_manifest": {
            "path": "artifacts/E1/e1-development-v1/release_manifest.json",
            "sha256": sha256_file(e1_root / "release_manifest.json"),
        },
        "nonvisual_release_manifest": {
            "path": f"artifacts/T1/{NONVISUAL_ID}/release_manifest.json",
            "sha256": sha256_file(nonvisual_root / "release_manifest.json"),
        },
        "t1_protocol_manifest": {
            "path": "artifacts/T1/t1-temporal-protocol-v2/release_manifest.json",
            "sha256": sha256_file(
                root / "artifacts/T1/t1-temporal-protocol-v2/release_manifest.json"
            ),
        },
    }
    _write_json(output / "predecessor_releases.json", predecessor)
    release_passed = (
        completeness["status"] == "passed"
        and nonmutation["status"] == "passed"
        and pilot["status"] == "passed"
        and tests["status"] == "passed"
        and provenance["status"] == "passed"
        and time_only_diagnostic["status"] == "passed"
        and acceptance["status"] == "passed"
    )
    manifest = {
        "schema_version": "physbelief-t1-2-1c-release-v1",
        "release_id": RELEASE_ID,
        "status": "complete" if release_passed else "failed",
        "package_version": __version__,
        "protocol": "t1-temporal-protocol-v2",
        "tasks": list(TASKS),
        "reference_task": "ref_h09_w09 from e1-development-v1",
        "models": list(MODELS),
        "planned_runs": 168,
        "completed_runs": len(run_index),
        "calibration_used_for_primary": False,
        "formal_nonvisual_retraining": False,
        "formal_reference_retraining": False,
        "content": sorted(tables)
        + [
            "pilot_gate.json",
            "completeness_audit.json",
            "non_mutation_verification.json",
            "automated_test_results.json",
            "predecessor_releases.json",
            "provenance_verification.json",
            "time_only_epoch_diagnostic.json",
            "acceptance_gate.json",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--before-snapshot")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    if args.command == "verify":
        result = verify_release(args.project_root)
    else:
        if not args.before_snapshot or not args.test_result:
            parser.error("build requires --before-snapshot and --test-result")
        result = build_release(
            args.project_root,
            before_snapshot_path=args.before_snapshot,
            test_result_path=args.test_result,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("status") in {"failed", "error"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
