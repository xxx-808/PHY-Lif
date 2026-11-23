"""Audit and release T1.2.1-B non-visual baseline experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
from physbelief.experiments.e1_6 import _verify as verify_e1_release
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.models import NormalDistribution
from physbelief.models.baselines import TimeOnlyGaussian
from physbelief.training.batches import TargetStandardizer
from physbelief.training.e1_baselines import E1BaselineTrainer

RELEASE_ID = "t1-2-1b-nonvisual-v1"
PILOT_ID = "t1-2-1b-pilot-v1"
TASKS = ("h18_w09", "h30_w09", "h09_w01", "h09_w03")
ALL_TASKS = ("ref_h09_w09",) + TASKS
MODELS = ("prior", "time_only")
SEEDS = {"prior": (0,), "time_only": (0, 1, 2)}
INTERVALS = (0.5, 0.8, 0.9)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _schema_hash(table: pa.Table) -> str:
    return hashlib.sha256(str(table.schema).encode("utf-8")).hexdigest()


def _run_dir(root: Path, task: str, model: str, fold: str, seed: int) -> Path:
    return root / "artifacts/T1/t1-2-1" / task / "models" / model / fold / f"seed_{seed}"


def _pilot_run_dir(root: Path, model: str) -> Path:
    return (
        root
        / "artifacts/T1"
        / PILOT_ID
        / "h18_w09/models"
        / model
        / "dev_fold_00/seed_0"
    )


def _verify_run_artifacts(root: Path, run_dir: Path) -> list[str]:
    payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    failures = []
    if payload["reproducibility"]["schema_version"] != "physbelief-run-provenance-v2":
        failures.append("provenance_schema")
    recorded_names = set()
    for record in payload["reproducibility"]["artifacts"]["files"]:
        path = root / record["path"]
        recorded_names.add(path.name)
        if not path.is_file():
            failures.append(f"missing:{record['path']}")
        elif path.stat().st_size != int(record["bytes"]):
            failures.append(f"bytes:{record['path']}")
        elif sha256_file(path) != record["sha256"]:
            failures.append(f"sha256:{record['path']}")
    actual_names = {
        path.name
        for path in run_dir.iterdir()
        if path.is_file() and path.name != "run.json" and not path.name.endswith(".tmp")
    }
    if recorded_names != actual_names:
        failures.append(
            f"artifact_set:missing={sorted(actual_names - recorded_names)}:"
            f"extra={sorted(recorded_names - actual_names)}"
        )
    return failures


def _prediction_checks(table: pa.Table) -> dict[str, Any]:
    location = np.asarray(table["location_N"], dtype=np.float64)
    scale = np.asarray(table["scale_N"], dtype=np.float64)
    target = np.asarray(table["target_force_N"], dtype=np.float64)
    prediction = NormalDistribution(location, scale)
    crps_error = float(np.max(np.abs(prediction.crps(target) - np.asarray(table["crps"]))))
    nll_error = float(
        np.max(np.abs(-prediction.log_prob(target) - np.asarray(table["nll"], dtype=np.float64)))
    )
    negative_error = float(
        np.max(
            np.abs(
                prediction.cdf(0.0)
                - np.asarray(table["negative_mass"], dtype=np.float64)
            )
        )
    )
    return {
        "rows": table.num_rows,
        "unique_sample_ids": len(set(table["sample_id"].to_pylist())),
        "unique_physical_cutoffs": len(set(table["physical_cutoff_id"].to_pylist())),
        "finite": bool(np.isfinite(location).all() and np.isfinite(scale).all()),
        "positive_scale": bool(np.all(scale > 0)),
        "crps_max_abs_error": crps_error,
        "nll_max_abs_error": nll_error,
        "negative_mass_max_abs_error": negative_error,
    }


def _episode_metrics(
    table: pa.Table,
    *,
    task_id: str,
    model: str,
    fold_id: str,
    seed: int,
    support: str,
    source_release: str,
) -> list[dict[str, Any]]:
    rows = table.to_pylist()
    by_episode: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        participant = row.get("participant_id", row.get("participant"))
        sequence = row.get("sequence_id", row.get("sequence"))
        by_episode[(participant, sequence)].append(index)
    location = np.asarray(table["location_N"], dtype=np.float64)
    scale = np.asarray(table["scale_N"], dtype=np.float64)
    target_name = "target_force_N" if "target_force_N" in table.column_names else "target_value_N"
    target = np.asarray(table[target_name], dtype=np.float64)
    distribution = NormalDistribution(location, scale)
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
        values[f"coverage_{suffix}"] = ((target >= lower) & (target <= upper)).astype(float)
        values[f"width_{suffix}_N"] = width
        values[f"interval_score_{suffix}"] = width + penalty
    output = []
    for (participant, sequence), indices in sorted(by_episode.items()):
        selected = np.asarray(indices, dtype=np.int64)
        output.append(
            {
                "task_id": task_id,
                "model_name": model,
                "fold_id": fold_id,
                "participant_id": participant,
                "seed": seed,
                "support": support,
                "sequence_id": sequence,
                "rows": selected.size,
                "source_release": source_release,
                **{name: float(np.mean(metric[selected])) for name, metric in values.items()},
            }
        )
    return output


def _aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    ignored = set(keys) | {
        "sequence_id",
        "source_release",
        "fold_id",
        "participant_id",
        "seed",
    }
    output = []
    for identity, values in sorted(grouped.items()):
        result = dict(zip(keys, identity, strict=True))
        numeric = [
            name
            for name, value in values[0].items()
            if name not in ignored and isinstance(value, (int, float))
        ]
        result.update({name: float(np.mean([row[name] for row in values])) for name in numeric})
        result["aggregation_count"] = len(values)
        output.append(result)
    return output


def audit_pilot(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    source = T1TrainingDataSource(root, "h18_w09")
    expected_natural = source.for_fold("dev_fold_00").forecast_samples("validation")
    expected_ids = set(expected_natural["sample_id"].to_pylist())
    model_rows = []
    failures = []
    for model in MODELS:
        run_dir = _pilot_run_dir(root, model)
        if not run_dir.is_dir():
            failures.append(f"missing_run:{model}")
            continue
        table = pq.read_table(run_dir / "validation_raw.parquet")
        common = filter_predictions_to_common_support(table, source.common_manifest_path)
        checks = _prediction_checks(table)
        artifact_failures = _verify_run_artifacts(root, run_dir)
        actual_ids = set(table["sample_id"].to_pylist())
        natural_episode = _episode_metrics(
            table,
            task_id="h18_w09",
            model=model,
            fold_id="dev_fold_00",
            seed=0,
            support="natural",
            source_release=PILOT_ID,
        )
        common_episode = _episode_metrics(
            common,
            task_id="h18_w09",
            model=model,
            fold_id="dev_fold_00",
            seed=0,
            support="common",
            source_release=PILOT_ID,
        )
        checkpoint_reload = True
        inverse_error = 0.0
        parameter_count = 0
        if model == "time_only":
            checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            network = TimeOnlyGaussian(8, (32, 32), minimum_scale=0.001)
            network.load_state_dict(checkpoint["model_state_dict"], strict=True)
            parameter_count = sum(parameter.numel() for parameter in network.parameters())
            checkpoint_reload = all(torch.isfinite(value).all() for value in network.state_dict().values())
            parameters = json.loads((run_dir / "parameters.json").read_text(encoding="utf-8"))
            trainer = E1BaselineTrainer(
                root,
                root.parent / "Phy-data",
                __import__("physbelief.experiments.protocols", fromlist=["load_experiment_protocol"]).load_experiment_protocol(
                    root / "configs/experiments/t1_2_1/pilot_h18_w09.yaml"
                ),
                device="cpu",
                data_source=source,
            )
            time_norm = {
                name: np.asarray(value, dtype=np.float64)
                for name, value in parameters["time_normalizer"].items()
            }
            features, _ = trainer._time_features(expected_natural.slice(0, 256), time_norm)
            network.eval()
            with torch.inference_mode():
                location_z, scale_z = network(torch.from_numpy(features))
            standardizer = TargetStandardizer(**checkpoint["target_standardizer"])
            location_N, scale_N = standardizer.inverse_distribution(
                location_z.numpy(), scale_z.numpy()
            )
            inverse_error = max(
                float(np.max(np.abs(location_N - np.asarray(table["location_N"][:256])))),
                float(np.max(np.abs(scale_N - np.asarray(table["scale_N"][:256])))),
            )
        passed = (
            actual_ids == expected_ids
            and checks["rows"] == checks["unique_sample_ids"] == checks["unique_physical_cutoffs"]
            and checks["finite"]
            and checks["positive_scale"]
            and max(checks["crps_max_abs_error"], checks["nll_max_abs_error"], checks["negative_mass_max_abs_error"]) <= 1e-10
            and not artifact_failures
            and checkpoint_reload
            and inverse_error <= 1e-5
            and len(natural_episode) == 62
            and len(common_episode) == 62
        )
        if not passed:
            failures.append(f"pilot_check:{model}")
        model_rows.append(
            {
                "model": model,
                "status": "passed" if passed else "failed",
                "prediction_checks": checks,
                "artifact_failures": artifact_failures,
                "checkpoint_reload": checkpoint_reload,
                "parameter_count": parameter_count,
                "inverse_prediction_max_abs_error_N": inverse_error,
                "natural_episode_macro_crps": float(np.mean([row["crps"] for row in natural_episode])),
                "common_episode_macro_crps": float(np.mean([row["crps"] for row in common_episode])),
                "natural_rows": table.num_rows,
                "common_rows": common.num_rows,
            }
        )
    result = {
        "schema_version": "physbelief-t1-2-1b-pilot-audit-v1",
        "status": "passed" if not failures else "failed",
        "task_id": "h18_w09",
        "fold_id": "dev_fold_00",
        "seed": 0,
        "models": model_rows,
        "failures": failures,
        "protocol_changed": False,
        "promoted_to_formal": False,
    }
    _write_json(root / "artifacts/T1" / PILOT_ID / "pilot_audit.json", result)
    return result


def _reference_identity_map(root: Path) -> dict[tuple[str, str, int], dict[str, str]]:
    table = pq.read_table(
        root
        / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural/ref_h09_w09.parquet",
        columns=[
            "participant_id",
            "sequence_id",
            "cutoff_frame",
            "physical_cutoff_id",
            "sample_id",
        ],
    )
    return {
        (row["participant_id"], row["sequence_id"], int(row["cutoff_frame"])): {
            "physical_cutoff_id": row["physical_cutoff_id"],
            "t1_sample_id": row["sample_id"],
        }
        for row in table.to_pylist()
    }


def _reference_prediction_table(
    root: Path, path: Path, identities: dict[tuple[str, str, int], dict[str, str]]
) -> pa.Table:
    table = pq.read_table(path)
    rows = table.to_pylist()
    physical = []
    t1_samples = []
    for row in rows:
        identity = identities[(row["participant"], row["sequence"], int(row["cutoff_frame"]))]
        physical.append(identity["physical_cutoff_id"])
        t1_samples.append(identity["t1_sample_id"])
    output = table
    output = output.append_column("task_id", pa.array(["ref_h09_w09"] * table.num_rows))
    output = output.append_column("participant_id", output["participant"])
    output = output.append_column("sequence_id", output["sequence"])
    output = output.append_column("physical_cutoff_id", pa.array(physical))
    output = output.append_column("t1_sample_id", pa.array(t1_samples))
    return output


def _summary_rows(participants: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in participants:
        grouped[
            (row["task_id"], row["model_name"], row["support"], row["source_release"])
        ].append(row)
    output = []
    ignored = {
        "task_id",
        "model_name",
        "support",
        "source_release",
        "fold_id",
        "participant_id",
        "aggregation_count",
    }
    for identity, rows in sorted(grouped.items()):
        result = dict(
            zip(
                ("task_id", "model_name", "support", "source_release"),
                identity,
                strict=True,
            )
        )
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


def _independent_gaussian_spots(table: pa.Table) -> dict[str, float]:
    indices = sorted({0, table.num_rows // 2, table.num_rows - 1})
    location = np.asarray(table["location_N"], dtype=np.float64)[indices]
    scale = np.asarray(table["scale_N"], dtype=np.float64)[indices]
    target = np.asarray(table["target_force_N"], dtype=np.float64)[indices]
    z = (target - location) / scale
    density_nll = 0.5 * z * z + np.log(scale) + 0.5 * np.log(2.0 * np.pi)
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    cdf = np.asarray([0.5 * math.erfc(-float(value) / np.sqrt(2.0)) for value in z])
    crps = scale * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    return {
        "nll_max_abs_error": float(
            np.max(np.abs(density_nll - np.asarray(table["nll"], dtype=np.float64)[indices]))
        ),
        "crps_max_abs_error": float(
            np.max(np.abs(crps - np.asarray(table["crps"], dtype=np.float64)[indices]))
        ),
    }


def _target_distribution(root: Path) -> list[dict[str, Any]]:
    rows = []
    for task_id in ALL_TASKS:
        source = T1TrainingDataSource(root, task_id)
        for support, path in (
            ("natural", source.natural_manifest_path),
            ("common", source.common_manifest_path),
        ):
            values = np.asarray(pq.read_table(path, columns=["target_value_N"])["target_value_N"])
            rows.append(
                {
                    "task_id": task_id,
                    "support": support,
                    "rows": values.size,
                    "mean_N": float(np.mean(values)),
                    "std_N": float(np.std(values)),
                    "median_N": float(np.median(values)),
                    "exact_zero_fraction": float(np.mean(values == 0.0)),
                    "above_1N_fraction": float(np.mean(values > 1.0)),
                    "p90_N": float(np.quantile(values, 0.9)),
                    "p99_N": float(np.quantile(values, 0.99)),
                }
            )
    return rows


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
    run_index = []
    prediction_index = []
    episode_rows: list[dict[str, Any]] = []
    provenance_failures = []
    numerical_failures = []
    architecture_failures = []
    identity_sets: dict[tuple[str, str, int, str], set[str]] = defaultdict(set)
    common_sets: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    expected_runs = 0
    completed_runs = 0
    target_stats_cache: dict[tuple[str, str], TargetStandardizer] = {}

    for task_id in TASKS:
        protocol = load_experiment_protocol(root / f"configs/experiments/t1_2_1/{task_id}.yaml")
        source = T1TrainingDataSource(root, task_id)
        for fold_id in folds:
            train = source.for_fold(fold_id).forecast_samples("train")
            target_stats_cache[(task_id, fold_id)] = TargetStandardizer.fit(
                np.asarray(train["target_force_N"], dtype=np.float64)
            )
            for model in MODELS:
                for seed in SEEDS[model]:
                    expected_runs += 1
                    run_dir = _run_dir(root, task_id, model, fold_id, seed)
                    if not run_dir.is_dir():
                        provenance_failures.append(f"missing_run:{task_id}:{model}:{fold_id}:{seed}")
                        continue
                    completed_runs += 1
                    artifact_failures = _verify_run_artifacts(root, run_dir)
                    provenance_failures.extend(
                        f"{task_id}:{model}:{fold_id}:{seed}:{value}"
                        for value in artifact_failures
                    )
                    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
                    parameters = json.loads((run_dir / "parameters.json").read_text(encoding="utf-8"))
                    checkpoint = run_dir / ("best.pt" if model == "time_only" else "parameters.json")
                    validation_path = run_dir / "validation_raw.parquet"
                    calibration_path = run_dir / "calibration_raw.parquet"
                    validation = pq.read_table(validation_path)
                    calibration = pq.read_table(calibration_path)
                    participant = str(validation["participant_id"][0].as_py())
                    prediction_checks = _prediction_checks(validation)
                    spots = _independent_gaussian_spots(validation)
                    if (
                        not prediction_checks["finite"]
                        or not prediction_checks["positive_scale"]
                        or prediction_checks["rows"] != prediction_checks["unique_sample_ids"]
                        or prediction_checks["rows"] != prediction_checks["unique_physical_cutoffs"]
                        or max(
                            prediction_checks["crps_max_abs_error"],
                            prediction_checks["nll_max_abs_error"],
                            prediction_checks["negative_mass_max_abs_error"],
                            spots["crps_max_abs_error"],
                            spots["nll_max_abs_error"],
                        )
                        > 1e-9
                    ):
                        numerical_failures.append(f"prediction:{task_id}:{model}:{fold_id}:{seed}")
                    standardizer = target_stats_cache[(task_id, fold_id)]
                    recorded_standardizer = parameters.get("target_standardizer")
                    if recorded_standardizer and (
                        abs(recorded_standardizer["mean_N"] - standardizer.mean_N) > 1e-12
                        or abs(recorded_standardizer["scale_N"] - standardizer.scale_N) > 1e-12
                    ):
                        numerical_failures.append(f"standardizer:{task_id}:{model}:{fold_id}:{seed}")
                    if model == "time_only":
                        saved = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
                        network = TimeOnlyGaussian(8, (32, 32), minimum_scale=0.001)
                        network.load_state_dict(saved["model_state_dict"], strict=True)
                        if sum(value.numel() for value in network.parameters()) != 1_410:
                            architecture_failures.append(f"parameters:{task_id}:{fold_id}:{seed}")
                        if not parameters.get("checkpoint_restore_exact", False):
                            architecture_failures.append(f"reload:{task_id}:{fold_id}:{seed}")
                    else:
                        by_episode: dict[tuple[str, str], list[float]] = defaultdict(list)
                        for row in train.select(
                            ["participant", "sequence", "target_force_N"]
                        ).to_pylist():
                            by_episode[(row["participant"], row["sequence"])].append(
                                float(row["target_force_N"])
                            )
                        means = np.asarray([np.mean(value) for value in by_episode.values()])
                        seconds = np.asarray(
                            [np.mean(np.square(value)) for value in by_episode.values()]
                        )
                        location = float(np.mean(means))
                        scale = float(np.sqrt(max(float(np.mean(seconds) - location * location), 1e-12)))
                        if (
                            abs(location - parameters["location_N"]) > 1e-12
                            or abs(scale - parameters["scale_N"]) > 1e-12
                        ):
                            numerical_failures.append(f"prior_fit:{task_id}:{fold_id}")
                    run_index.append(
                        {
                            "release_id": RELEASE_ID,
                            "task_id": task_id,
                            "model_name": model,
                            "architecture_version": (
                                protocol.model["baselines"][model]["architecture_version"]
                            ),
                            "fold_id": fold_id,
                            "participant_id": participant,
                            "seed": seed,
                            "best_epoch": result["best_epoch"],
                            "run_id": run["run_id"],
                            "run_path": str((run_dir / "run.json").relative_to(root)),
                            "run_sha256": sha256_file(run_dir / "run.json"),
                            "checkpoint_path": str(checkpoint.relative_to(root)),
                            "checkpoint_sha256": sha256_file(checkpoint),
                            "config_path": str(protocol.config_path.relative_to(root)),
                            "config_hash": protocol.config_hash,
                            "provenance_schema": run["reproducibility"]["schema_version"],
                            "status": "complete",
                        }
                    )
                    for split, path, table in (
                        ("validation", validation_path, validation),
                        ("calibration", calibration_path, calibration),
                    ):
                        prediction_index.append(
                            {
                                "release_id": RELEASE_ID,
                                "source_release": RELEASE_ID,
                                "task_id": task_id,
                                "model_name": model,
                                "fold_id": fold_id,
                                "participant_id": str(table["participant_id"][0].as_py()),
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
                                "checkpoint_sha256": sha256_file(checkpoint),
                            }
                        )
                    common = filter_predictions_to_common_support(
                        validation, source.common_manifest_path
                    )
                    for support, table in (("natural", validation), ("common", common)):
                        episode_rows.extend(
                            _episode_metrics(
                                table,
                                task_id=task_id,
                                model=model,
                                fold_id=fold_id,
                                seed=seed,
                                support=support,
                                source_release=RELEASE_ID,
                            )
                        )
                        ids = set(table["physical_cutoff_id"].to_pylist())
                        identity_sets[(task_id, model, seed, support)].update(ids)
                        if support == "common":
                            common_sets[(task_id, model, seed)].update(ids)

    identities = _reference_identity_map(root)
    e1_index = pq.read_table(root / "artifacts/E1/e1-development-v1/prediction_index.parquet")
    e1_rows = [
        row
        for row in e1_index.to_pylist()
        if row["variant"] == "raw"
        and row["recommended_for_reuse"]
        and row["model_name"] in {"prior_gaussian", "causal_time_gaussian"}
    ]
    ref_source = T1TrainingDataSource(root, "ref_h09_w09")
    for row in e1_rows:
        model = "prior" if row["model_name"] == "prior_gaussian" else "time_only"
        path = root / row["path"]
        table = _reference_prediction_table(root, path, identities)
        common = filter_predictions_to_common_support(table, ref_source.common_manifest_path)
        prediction_index.append(
            {
                "release_id": RELEASE_ID,
                "source_release": "e1-development-v1",
                "task_id": "ref_h09_w09",
                "model_name": model,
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
                    model=model,
                    fold_id=row["fold_id"],
                    seed=int(row["seed"]),
                    support=support,
                    source_release="e1-development-v1",
                )
            )
            identity_sets[("ref_h09_w09", model, int(row["seed"]), support)].update(
                selected["physical_cutoff_id"].to_pylist()
            )

    run_metrics = _aggregate(
        episode_rows,
        ("task_id", "model_name", "fold_id", "participant_id", "seed", "support", "source_release"),
    )
    participant_metrics = _aggregate(
        run_metrics,
        ("task_id", "model_name", "fold_id", "participant_id", "support", "source_release"),
    )
    summaries = _summary_rows(participant_metrics)

    participant_lookup = {
        (row["task_id"], row["model_name"], row["participant_id"], row["support"]): row
        for row in participant_metrics
    }
    participants_by_task_model_support = defaultdict(set)
    for row in participant_metrics:
        participants_by_task_model_support[
            (row["task_id"], row["model_name"], row["support"])
        ].add(row["participant_id"])
    paired_rows = []
    for task_id in TASKS:
        for model in MODELS:
            participants = participants_by_task_model_support[(task_id, model, "common")]
            reference_participants = participants_by_task_model_support[
                ("ref_h09_w09", model, "common")
            ]
            if participants != reference_participants or len(participants) != 7:
                raise RuntimeError(
                    f"participant mismatch for {task_id}/{model}: "
                    f"task={sorted(participants)}, reference={sorted(reference_participants)}"
                )
            for participant in sorted(participants):
                current = participant_lookup[(task_id, model, participant, "common")]
                reference = participant_lookup[("ref_h09_w09", model, participant, "common")]
                paired_rows.append(
                    {
                        "comparison": f"{task_id}-minus-ref_h09_w09",
                        "task_id": task_id,
                        "reference_task_id": "ref_h09_w09",
                        "model_name": model,
                        "participant_id": participant,
                        "support": "common",
                        "crps_task": current["crps"],
                        "crps_reference": reference["crps"],
                        "delta_crps": current["crps"] - reference["crps"],
                    }
                )
    skill_rows = []
    for task_id in ALL_TASKS:
        for support in ("natural", "common"):
            prior_participants = participants_by_task_model_support[
                (task_id, "prior", support)
            ]
            time_participants = participants_by_task_model_support[
                (task_id, "time_only", support)
            ]
            if prior_participants != time_participants or len(prior_participants) != 7:
                raise RuntimeError(
                    f"participant mismatch for {task_id}/{support}: "
                    f"prior={sorted(prior_participants)}, time={sorted(time_participants)}"
                )
            for participant in sorted(prior_participants):
                prior = participant_lookup[(task_id, "prior", participant, support)]
                time = participant_lookup[(task_id, "time_only", participant, support)]
                skill_rows.append(
                    {
                        "task_id": task_id,
                        "participant_id": participant,
                        "support": support,
                        "prior_crps": prior["crps"],
                        "time_only_crps": time["crps"],
                        "time_only_skill_vs_prior": 1.0 - time["crps"] / prior["crps"],
                    }
                )

    expected_identity_counts = {
        task: T1TrainingDataSource(root, task).task["natural_support_count"]
        for task in ALL_TASKS
    }
    identity_failures = []
    for task in ALL_TASKS:
        for model in MODELS:
            for seed in SEEDS[model]:
                for support, expected in (
                    ("natural", expected_identity_counts[task]),
                    ("common", 158_009),
                ):
                    actual = len(identity_sets[(task, model, seed, support)])
                    if actual != expected:
                        identity_failures.append(
                            f"{task}:{model}:seed{seed}:{support}:{actual}!={expected}"
                        )

    provenance = {
        "status": "passed" if not provenance_failures else "failed",
        "runs_checked": completed_runs,
        "failure_count": len(provenance_failures),
        "failures": provenance_failures,
        "schema": "physbelief-run-provenance-v2",
    }
    completeness = {
        "status": (
            "passed"
            if completed_runs == expected_runs == 112
            and not provenance_failures
            and not numerical_failures
            and not architecture_failures
            and not identity_failures
            else "failed"
        ),
        "planned_runs": expected_runs,
        "completed_runs": completed_runs,
        "prior_fits": sum(row["model_name"] == "prior" for row in run_index),
        "time_only_runs": sum(row["model_name"] == "time_only" for row in run_index),
        "validation_prediction_files": sum(
            row["source_release"] == RELEASE_ID and row["split"] == "validation"
            for row in prediction_index
        ),
        "calibration_prediction_files": sum(
            row["source_release"] == RELEASE_ID and row["split"] == "calibration"
            for row in prediction_index
        ),
        "reference_prediction_files": sum(
            row["source_release"] == "e1-development-v1" for row in prediction_index
        ),
        "calibration_records_in_primary_metrics": 0,
        "numerical_failures": numerical_failures,
        "architecture_failures": architecture_failures,
        "identity_failures": identity_failures,
    }

    before = json.loads(Path(before_snapshot_path).read_text(encoding="utf-8"))
    after = _snapshot_after(root)
    after["t1_readiness"] = _tree_snapshot(
        root, ["artifacts/T1/t1-2-1a-training-readiness-v1"], content=True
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
    non_mutation = {
        "snapshots": snapshots,
        "e1_release": verify_e1_release(root, root / "artifacts/E1/e1-development-v1"),
        "e1_checkpoints": _verify_checkpoints(root),
        "t1_protocol": _verify_t1_release(root),
        "raw_data_modified": False,
        "cache_regenerated": False,
    }
    non_mutation["status"] = (
        "passed"
        if all(row["unchanged"] for row in snapshots.values())
        and non_mutation["e1_release"]["status"] == "passed"
        and non_mutation["e1_checkpoints"]["status"] == "passed"
        and non_mutation["t1_protocol"]["status"] == "passed"
        else "failed"
    )
    tests = json.loads(Path(test_result_path).read_text(encoding="utf-8"))

    tables = {
        "run_index.parquet": run_index,
        "prediction_index.parquet": prediction_index,
        "episode_metrics.parquet": episode_rows,
        "run_metrics.parquet": run_metrics,
        "participant_metrics.parquet": participant_metrics,
        "model_task_summary.parquet": summaries,
        "paired_task_comparisons.parquet": paired_rows,
        "skill_score_inputs.parquet": skill_rows,
        "target_distribution.parquet": _target_distribution(root),
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), output / name, compression="zstd")
    _write_json(output / "provenance_verification.json", provenance)
    _write_json(output / "completeness_audit.json", completeness)
    _write_json(output / "non_mutation_verification.json", non_mutation)
    _write_json(output / "automated_test_results.json", tests)
    pilot = json.loads(
        (root / "artifacts/T1" / PILOT_ID / "pilot_audit.json").read_text(encoding="utf-8")
    )
    _write_json(output / "pilot_gate.json", pilot)
    release_passed = (
        completeness["status"] == "passed"
        and provenance["status"] == "passed"
        and non_mutation["status"] == "passed"
        and tests.get("status") == "passed"
        and pilot["status"] == "passed"
    )
    manifest = {
        "schema_version": "physbelief-t1-2-1b-release-v1",
        "release_id": RELEASE_ID,
        "status": "complete" if release_passed else "failed",
        "package_version": __version__,
        "protocol": "t1-temporal-protocol-v2",
        "tasks": list(TASKS),
        "reference_task": "ref_h09_w09 from e1-development-v1",
        "models": list(MODELS),
        "planned_runs": 112,
        "completed_runs": completed_runs,
        "formal_visual_training": False,
        "calibration_used_for_primary": False,
        "natural_support": "within-task primary",
        "common_support": "cross-task sensitivity",
        "content": sorted(tables) + [
            "provenance_verification.json",
            "completeness_audit.json",
            "non_mutation_verification.json",
            "automated_test_results.json",
            "pilot_gate.json",
        ],
    }
    _write_json(output / "release_manifest.json", manifest)
    release_files = sorted(path for path in output.iterdir() if path.is_file() and path.name != "release_files_sha256.csv")
    with (output / "release_files_sha256.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in release_files:
            writer.writerow(
                {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    return manifest


def verify_release(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve() / "artifacts/T1" / RELEASE_ID
    failures = []
    checked = 0
    with (root / "release_files_sha256.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            checked += 1
            path = root / row["path"]
            if (
                not path.is_file()
                or path.stat().st_size != int(row["bytes"])
                or sha256_file(path) != row["sha256"]
            ):
                failures.append(row["path"])
    manifest = json.loads((root / "release_manifest.json").read_text(encoding="utf-8"))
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
    parser.add_argument("command", choices=("pilot-audit", "build", "verify"))
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--before-snapshot")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    if args.command == "pilot-audit":
        result = audit_pilot(args.project_root)
    elif args.command == "verify":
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


if __name__ == "__main__":
    main()
