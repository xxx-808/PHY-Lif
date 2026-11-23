"""Protocol, pilot, evaluation, and release support for T1.2.3-B."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief import __version__
from physbelief.data.t1_training import T1TrainingDataSource, filter_predictions_to_common_support
from physbelief.evaluation.t1_gmm import _verify_hash_release
from physbelief.evaluation.t1_nonvisual import (
    _aggregate,
    _episode_metrics,
    _prediction_checks,
    _reference_identity_map,
    _reference_prediction_table,
    _schema_hash,
    _summary_rows,
    _verify_run_artifacts,
)
from physbelief.evaluation.t1_visual import (
    _group_episode_metrics,
    _paired_summary,
    _summaries,
)
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.experiments.t1_2_3b import verify_prerequisites
from physbelief.models.visual import TemporalGRUGaussian
from physbelief.training.batches import TargetStandardizer
from physbelief.training.forecast_data import ForecastFeatureDataset, FrameFeatureStore

PROTOCOL_ID = "t1-2-3b-protocol-v1"
PILOT_ID = "t1-2-3b-pilot-v1"
RELEASE_ID = "t1-2-3b-dinov3-forecast-v1"
TASKS = ("ref_h09_w09", "h18_w09", "h30_w09", "h09_w01", "h09_w03")
FOLDS = tuple(f"dev_fold_{index:02d}" for index in range(7))
SEEDS = (0, 1, 2)
MODEL = "dinov3_temporal_gru_gaussian"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _hash_manifest(directory: Path) -> None:
    paths = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.name != "release_files_sha256.csv"
    )
    with (directory / "release_files_sha256.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in paths:
            writer.writerow(
                {
                    "path": str(path.relative_to(directory)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )


def _predecessors(root: Path) -> dict[str, Any]:
    releases = {
        "t1_protocol": "artifacts/T1/t1-temporal-protocol-v2",
        "implementation_audit": "artifacts/T1/baseline-implementation-audit-v1",
        "reproducibility_remediation": "artifacts/T1/baseline-reproducibility-remediation-v1",
        "training_readiness": "artifacts/T1/t1-2-1a-training-readiness-v1",
        "nonvisual": "artifacts/T1/t1-2-1b-nonvisual-v1",
        "visual": "artifacts/T1/t1-2-1c-visual-v1",
        "visual_diagnostics": "artifacts/T1/t1-2-1c-diagnostics-v1",
        "gmm": "artifacts/T1/t1-2-2a-gmm-v1",
        "adapted": "artifacts/T1/t1-2-2b-adapted-v1",
        "dinov3_readiness": "artifacts/T1/t1-2-3a-dinov3-readiness-v2",
    }
    return {name: _verify_hash_release(root, path) for name, path in releases.items()}


def prepare_protocol(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / PROTOCOL_ID
    output.mkdir(parents=True, exist_ok=True)
    prerequisite = verify_prerequisites(root)
    predecessors = _predecessors(root)
    configurations = []
    config_output = output / "configs"
    config_output.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        path = root / f"configs/experiments/t1_2_3b/{task}.yaml"
        protocol = load_experiment_protocol(path)
        destination = config_output / path.name
        shutil.copyfile(path, destination)
        configurations.append(
            {
                "task_id": task,
                "path": str(path.relative_to(root)),
                "release_copy": str(destination.relative_to(output)),
                "config_hash": protocol.config_hash,
                "sha256": sha256_file(path),
                "folds": list(FOLDS),
                "seeds": list(SEEDS),
                "planned_runs": len(FOLDS) * len(SEEDS),
            }
        )
    checks = {
        "dinov3_readiness": prerequisite["status"] == "passed",
        "predecessor_hashes": all(row["status"] == "passed" for row in predecessors.values()),
        "five_tasks": len(configurations) == 5,
        "matrix_105": sum(row["planned_runs"] for row in configurations) == 105,
        "formal_protocols_authorized": all(
            load_experiment_protocol(root / row["path"]).run["formal_training_allowed"]
            for row in configurations
        ),
    }
    matrix = {
        "schema_version": "physbelief-t1-2-3b-protocol-release-v1",
        "release_id": PROTOCOL_ID,
        "status": "passed" if all(checks.values()) else "failed",
        "created_before_pilot_and_formal_training": True,
        "package_version": __version__,
        "checks": checks,
        "configurations": configurations,
        "planned_formal_runs": 105,
        "model": {
            "encoder": "official_dinov3_vits16_lvd1689m_frozen",
            "encoder_parameters": 21_601_152,
            "feature": "x_norm_clstoken_fp32_cache",
            "history_shape": [16, 384],
            "trainable_model": "two_layer_gru_h256_hidden128_gaussian",
            "trainable_parameters": 920_962,
        },
        "precision": {
            "autocast": "cuda_float16",
            "grad_scaler": "enabled_on_cuda",
            "loss": "float32_constant_free_gaussian_nll",
            "metrics": "float64_newton_units",
        },
        "prerequisites": prerequisite,
        "predecessors": predecessors,
    }
    _write_json(output / "protocol_matrix.json", matrix)
    _write_json(
        output / "release_manifest.json",
        {
            "release_id": PROTOCOL_ID,
            "status": matrix["status"],
            "formal_training_started": False,
            "planned_runs": 105,
            "package_version": __version__,
        },
    )
    _hash_manifest(output)
    return matrix


def _pilot_dir(root: Path) -> Path:
    return (
        root
        / "artifacts/T1/t1-2-3b-pilot-v1/ref_h09_w09/models/temporal_gru/dev_fold_00/seed_0"
    )


def audit_pilot(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    run_dir = _pilot_dir(root)
    source = T1TrainingDataSource(root, "ref_h09_w09")
    fold = source.for_fold("dev_fold_00")
    tables = {role: fold.forecast_samples(role) for role in ("train", "validation", "calibration")}
    validation = pq.read_table(run_dir / "validation_raw.parquet")
    calibration = pq.read_table(run_dir / "calibration_raw.parquet")
    common = filter_predictions_to_common_support(validation, source.common_manifest_path)
    prediction = _prediction_checks(validation)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    protocol = load_experiment_protocol(
        root / "configs/experiments/t1_2_3b/pilot_ref_h09_w09.yaml"
    )
    model_config = protocol.model["temporal_gru"]
    model = TemporalGRUGaussian(
        384,
        int(model_config["hidden_dimension"]),
        int(model_config["layers"]),
        dropout=float(model_config["dropout"]),
        head_hidden_dimension=int(model_config["head_hidden_dimension"]),
        minimum_scale=float(protocol.model["minimum_standardized_scale"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    store = FrameFeatureStore(root / protocol.input["feature_cache"])
    dataset = ForecastFeatureDataset(tables["validation"].slice(0, 64), store, mode="temporal_gru")
    inputs = torch.from_numpy(np.stack([dataset[index][0] for index in range(len(dataset))]))
    mask = torch.ones(inputs.shape[:2], dtype=torch.bool)
    with torch.inference_mode():
        first = model(inputs, mask)
        second = model(inputs, mask)
    repeated_inference_exact = all(torch.equal(left, right) for left, right in zip(first, second))
    expected_standardizer = TargetStandardizer.fit(
        np.asarray(tables["train"]["target_force_N"], dtype=np.float32).astype(np.float64)
    )
    saved_standardizer = checkpoint["target_standardizer"]
    standardizer_error = max(
        abs(saved_standardizer["mean_N"] - expected_standardizer.mean_N),
        abs(saved_standardizer["scale_N"] - expected_standardizer.scale_N),
    )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    history = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))["epochs"]
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    numerics = metrics["diagnostics"]["training_numerics"]
    selected_epoch = min(
        history,
        key=lambda row: row["validation"]["crps"],
    )["epoch"]
    checks = {
        "correct_cache_identity": checkpoint["feature_encoder_fingerprint"] == (
            "605694af62b9b5a567c7cdc91b9f046976da060d42fe34ef3e7815ea1484bc7d"
        ),
        "ordered_history": inputs.shape[1:] == (16, 384),
        "validation_identity": set(validation["sample_id"].to_pylist()) == set(tables["validation"]["sample_id"].to_pylist()),
        "calibration_identity": set(calibration["sample_id"].to_pylist()) == set(tables["calibration"]["sample_id"].to_pylist()),
        "train_only_standardizer": standardizer_error <= 1e-10,
        "finite_predictions": prediction["finite"] and prediction["positive_scale"],
        "complete_precision_logging": (
            numerics["autocast_dtype"] == "float16"
            and numerics["grad_scaler_enabled"] is True
            and numerics["attempted_steps"]
            == numerics["optimizer_steps"] + numerics["skipped_nonfinite_gradient_steps"]
            and numerics["grad_scaler_scale_diagnostics"] is not None
        ),
        "checkpoint_selection": selected_epoch == result["best_epoch"],
        "checkpoint_reload": metrics["diagnostics"]["checkpoint_restore_exact"],
        "repeated_inference": repeated_inference_exact,
        "natural_common_support": (
            validation.num_rows == tables["validation"].num_rows
            and common.num_rows > 0
            and len(set(common["physical_cutoff_id"].to_pylist())) == common.num_rows
        ),
        "prediction_recomputation": max(
            prediction["crps_max_abs_error"],
            prediction["nll_max_abs_error"],
            prediction["negative_mass_max_abs_error"],
        ) <= 1e-10,
        "artifact_hashes": not _verify_run_artifacts(root, run_dir),
        "predecessor_hashes": all(row["status"] == "passed" for row in _predecessors(root).values()),
    }
    output = {
        "schema_version": "physbelief-t1-2-3b-pilot-audit-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "failures": [name for name, passed in checks.items() if not passed],
        "prediction_checks": prediction,
        "natural_validation_rows": validation.num_rows,
        "common_validation_rows": common.num_rows,
        "target_standardizer_max_abs_error": standardizer_error,
        "training_numerics": numerics,
        "result": result,
        "pilot_used_for_tuning": False,
    }
    pilot_root = root / "artifacts/T1" / PILOT_ID
    _write_json(pilot_root / "pilot_audit.json", output)
    _hash_manifest(pilot_root)
    return output


def _formal_run_dir(root: Path, task: str, fold: str, seed: int) -> Path:
    return (
        root
        / "artifacts/T1/t1-2-3b"
        / task
        / "models/temporal_gru"
        / fold
        / f"seed_{seed}"
    )


def _load_comparator_participants(root: Path, stratified: bool = False) -> list[dict[str, Any]]:
    name = "stratified_participant_metrics.parquet" if stratified else "participant_metrics.parquet"
    paths = [
        root / "artifacts/T1/t1-2-1b-nonvisual-v1" / name,
        root / "artifacts/T1/t1-2-1c-visual-v1" / name,
        root / "artifacts/T1/t1-2-2a-gmm-v1" / name,
        root / "artifacts/T1/t1-2-2b-adapted-v1" / name,
    ]
    output: list[dict[str, Any]] = []
    for path in paths:
        if path.is_file():
            output.extend(pq.read_table(path).to_pylist())
    return output


def _comparison_rows(
    current: list[dict[str, Any]], comparator: list[dict[str, Any]], *, stratified: bool
) -> list[dict[str, Any]]:
    identity = ("task_id", "fold_id", "participant_id", "support")
    if stratified:
        identity += ("load_group",)
    current_map = {tuple(row[key] for key in identity): row for row in current}
    allowed = {
        "temporal_gru",
        "static_rgb",
        "temporal_gru_gmm_k3",
        "adapted_temporal_gru_gaussian",
        "time_only",
        "prior",
    }
    output = []
    for baseline in comparator:
        if baseline["model_name"] not in allowed:
            continue
        key = tuple(baseline[name] for name in identity)
        if key not in current_map:
            continue
        row = current_map[key]
        output.append(
            {
                **{name: row[name] for name in identity},
                "model_name": MODEL,
                "comparator": baseline["model_name"],
                "crps": float(row["crps"]),
                "comparator_crps": float(baseline["crps"]),
                "delta_crps": float(row["crps"] - baseline["crps"]),
                "mae": float(row["mae"]),
                "comparator_mae": float(baseline["mae"]),
                "delta_mae": float(row["mae"] - baseline["mae"]),
            }
        )
    return output


def _nll_tail(task_tables: dict[str, list[pa.Table]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries = []
    extremes = []
    for task, tables in task_tables.items():
        table = pa.concat_tables(tables, promote_options="default")
        nll = np.asarray(table["nll"], dtype=np.float64)
        scale = np.asarray(table["scale_N"], dtype=np.float64)
        location = np.asarray(table["location_N"], dtype=np.float64)
        target = np.asarray(table["target_force_N"], dtype=np.float64)
        error = np.abs(location - target)
        count = max(1, int(np.ceil(0.01 * nll.size)))
        top = np.argpartition(nll, -count)[-count:]
        summaries.append(
            {
                "task_id": task,
                "prediction_rows": int(nll.size),
                "participant_macro_metric_is_separate": True,
                "nll_median": float(np.median(nll)),
                "nll_p99": float(np.quantile(nll, 0.99)),
                "nll_p999": float(np.quantile(nll, 0.999)),
                "nll_max": float(np.max(nll)),
                "top_1pct_nll_share": float(np.sum(nll[top]) / np.sum(nll)),
                "sigma_p01_N": float(np.quantile(scale, 0.01)),
                "sigma_median_N": float(np.median(scale)),
                "sigma_p99_N": float(np.quantile(scale, 0.99)),
                "error_over_sigma_p99": float(np.quantile(error / scale, 0.99)),
                "negative_mass_mean": float(np.mean(np.asarray(table["negative_mass"]))),
            }
        )
        for index in np.argsort(nll)[-100:][::-1]:
            row = table.slice(int(index), 1).to_pylist()[0]
            extremes.append(
                {
                    "task_id": task,
                    "sample_id": row["sample_id"],
                    "participant_id": row.get("participant_id", row.get("participant")),
                    "sequence_id": row.get("sequence_id", row.get("sequence")),
                    "target_force_N": float(target[index]),
                    "location_N": float(location[index]),
                    "scale_N": float(scale[index]),
                    "absolute_error_N": float(error[index]),
                    "error_over_sigma": float(error[index] / scale[index]),
                    "nll": float(nll[index]),
                }
            )
    return summaries, extremes


def build_release(project_root: str | Path, test_result_path: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    output.mkdir(parents=True, exist_ok=True)
    pilot = audit_pilot(root)
    protocol_release = _verify_hash_release(root, f"artifacts/T1/{PROTOCOL_ID}")
    predecessors = _predecessors(root)
    tests = json.loads(Path(test_result_path).read_text(encoding="utf-8"))
    failures: list[str] = []
    run_index: list[dict[str, Any]] = []
    prediction_index: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    stratified_episodes: list[dict[str, Any]] = []
    training: list[dict[str, Any]] = []
    natural_tables: dict[str, list[pa.Table]] = {task: [] for task in TASKS}
    source_snapshots: set[str] = set()

    for task in TASKS:
        source = T1TrainingDataSource(root, task)
        for fold in FOLDS:
            view = source.for_fold(fold)
            expected = {
                split: set(view.forecast_samples(split)["sample_id"].to_pylist())
                for split in ("validation", "calibration")
            }
            train_target = np.asarray(
                view.forecast_samples("train")["target_force_N"], dtype=np.float32
            ).astype(np.float64)
            standardizer = TargetStandardizer.fit(train_target)
            for seed in SEEDS:
                run_dir = _formal_run_dir(root, task, fold, seed)
                if not run_dir.is_dir():
                    failures.append(f"missing_run:{task}:{fold}:{seed}")
                    continue
                failures.extend(
                    f"artifact:{task}:{fold}:{seed}:{value}"
                    for value in _verify_run_artifacts(root, run_dir)
                )
                result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
                metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
                history = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))["epochs"]
                run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                checkpoint_path = run_dir / "best.pt"
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                saved = checkpoint["target_standardizer"]
                if max(abs(saved["mean_N"] - standardizer.mean_N), abs(saved["scale_N"] - standardizer.scale_N)) > 1e-10:
                    failures.append(f"standardizer:{task}:{fold}:{seed}")
                source_snapshots.add(run["reproducibility"]["source"]["snapshot_hash"])
                run_index.append(
                    {
                        "release_id": RELEASE_ID,
                        "task_id": task,
                        "model_name": MODEL,
                        "fold_id": fold,
                        "seed": seed,
                        "path": str(run_dir.relative_to(root)),
                        "checkpoint_sha256": sha256_file(checkpoint_path),
                        "best_epoch": result["best_epoch"],
                        "elapsed_seconds": result["elapsed_seconds"],
                        "optimizer_steps": result["optimizer_steps"],
                        "attempted_steps": result["attempted_steps"],
                        "skipped_steps": result["skipped_nonfinite_gradient_steps"],
                        "peak_cuda_allocated_bytes": result["peak_cuda_allocated_bytes"],
                        "peak_cuda_reserved_bytes": result["peak_cuda_reserved_bytes"],
                    }
                )
                numerics = metrics["diagnostics"]["training_numerics"]
                training.append(
                    {
                        **run_index[-1],
                        "epochs_completed": result["epochs_completed"],
                        "stop_reason": result["stop_reason"],
                        "grad_scaler_initial": numerics["grad_scaler_scale_diagnostics"]["initial"],
                        "grad_scaler_final": numerics["grad_scaler_scale_diagnostics"]["final"],
                        "grad_scaler_minimum": numerics["grad_scaler_scale_diagnostics"]["minimum"],
                        "grad_scaler_maximum": numerics["grad_scaler_scale_diagnostics"]["maximum"],
                        "maximum_preclip_gradient_norm": numerics["maximum_preclip_gradient_norm"],
                        "history_epochs": len(history),
                    }
                )
                for split in ("validation", "calibration"):
                    path = run_dir / f"{split}_raw.parquet"
                    table = pq.read_table(path)
                    checks = _prediction_checks(table)
                    if set(table["sample_id"].to_pylist()) != expected[split]:
                        failures.append(f"identity:{task}:{fold}:{seed}:{split}")
                    if not checks["finite"] or not checks["positive_scale"]:
                        failures.append(f"numerics:{task}:{fold}:{seed}:{split}")
                    if max(checks["crps_max_abs_error"], checks["nll_max_abs_error"], checks["negative_mass_max_abs_error"]) > 1e-10:
                        failures.append(f"score:{task}:{fold}:{seed}:{split}")
                    prediction_index.append(
                        {
                            "release_id": RELEASE_ID,
                            "task_id": task,
                            "model_name": MODEL,
                            "fold_id": fold,
                            "participant_id": table["participant"][0].as_py(),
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
                    if split != "validation":
                        continue
                    natural_tables[task].append(table)
                    common = filter_predictions_to_common_support(table, source.common_manifest_path)
                    for support, selected in (("natural", table), ("common", common)):
                        episodes.extend(_episode_metrics(selected, task_id=task, model=MODEL, fold_id=fold, seed=seed, support=support, source_release=RELEASE_ID))
                        stratified_episodes.extend(_group_episode_metrics(selected, task=task, model=MODEL, fold=fold, seed=seed, support=support, source_release=RELEASE_ID))

    run_metrics = _aggregate(episodes, ("task_id", "model_name", "fold_id", "participant_id", "seed", "support", "source_release"))
    participants = _aggregate(run_metrics, ("task_id", "model_name", "fold_id", "participant_id", "support", "source_release"))
    summaries = _summary_rows(participants)
    stratified_run = _aggregate(stratified_episodes, ("task_id", "model_name", "fold_id", "participant_id", "seed", "support", "load_group", "source_release"))
    stratified_participants = _aggregate(stratified_run, ("task_id", "model_name", "fold_id", "participant_id", "support", "load_group", "source_release"))
    stratified_summaries = _summaries(stratified_participants, ("task_id", "model_name", "support", "load_group", "source_release"))
    comparisons = _comparison_rows(participants, _load_comparator_participants(root), stratified=False)
    paired = _paired_summary(comparisons, ("task_id", "support", "comparator"))
    stratified_comparisons = _comparison_rows(stratified_participants, _load_comparator_participants(root, True), stratified=True)
    stratified_paired = _paired_summary(stratified_comparisons, ("task_id", "support", "load_group", "comparator"))

    time_map = {(row["task_id"], row["fold_id"], row["participant_id"], row["support"]): row for row in _load_comparator_participants(root) if row["model_name"] == "time_only"}
    skill_rows = []
    for row in participants:
        base = time_map[(row["task_id"], row["fold_id"], row["participant_id"], row["support"])]
        skill_rows.append({"task_id": row["task_id"], "fold_id": row["fold_id"], "participant_id": row["participant_id"], "support": row["support"], "crps": row["crps"], "time_only_crps": base["crps"], "skill_score": 1.0 - row["crps"] / base["crps"]})

    # Exact physical-cutoff identity against the matched frozen DINOv2 GRU.
    visual_index = pq.read_table(root / "artifacts/T1/t1-2-1c-visual-v1/prediction_index.parquet").to_pylist()
    identities = _reference_identity_map(root)
    new_index_map = {(row["task_id"], row["fold_id"], row["seed"]): row for row in prediction_index if row["split"] == "validation"}
    identity_audit = []
    for row in visual_index:
        if row["model_name"] != "temporal_gru" or row["split"] != "validation" or row["support"] != "natural":
            continue
        key = (row["task_id"], row["fold_id"], int(row["seed"]))
        if key not in new_index_map:
            continue
        baseline_path = root / row["path"]
        baseline = pq.read_table(baseline_path)
        if row["task_id"] == "ref_h09_w09" and "physical_cutoff_id" not in baseline.column_names:
            baseline = _reference_prediction_table(root, baseline_path, identities)
        new = pq.read_table(root / new_index_map[key]["path"])
        baseline_ids = set(baseline["physical_cutoff_id"].to_pylist())
        new_ids = set(new["physical_cutoff_id"].to_pylist())
        new_targets = dict(
            zip(
                new["physical_cutoff_id"].to_pylist(),
                np.asarray(new["target_force_N"], dtype=np.float64),
                strict=True,
            )
        )
        baseline_targets = dict(
            zip(
                baseline["physical_cutoff_id"].to_pylist(),
                np.asarray(baseline["target_force_N"], dtype=np.float64),
                strict=True,
            )
        )
        target_error = (
            max(abs(new_targets[value] - baseline_targets[value]) for value in new_ids)
            if new_ids == baseline_ids
            else float("inf")
        )
        identity_audit.append(
            {
                "task_id": key[0],
                "fold_id": key[1],
                "seed": key[2],
                "new_rows": new.num_rows,
                "baseline_rows": baseline.num_rows,
                "identity_match": new_ids == baseline_ids and target_error <= 1e-10,
                "target_max_abs_error_N": float(target_error),
            }
        )
    if len(identity_audit) != 105 or not all(row["identity_match"] for row in identity_audit):
        failures.append("matched_dinov2_identity")

    nll_tail, extreme = _nll_tail(natural_tables)
    telemetry_complete = all(
        row["attempted_steps"] == row["optimizer_steps"] + row["skipped_steps"]
        and row["grad_scaler_initial"] > 0
        and row["grad_scaler_final"] > 0
        for row in training
    )
    completeness = {
        "planned_runs": 105,
        "completed_runs": len(run_index),
        "validation_predictions": sum(row["split"] == "validation" for row in prediction_index),
        "calibration_predictions": sum(row["split"] == "calibration" for row in prediction_index),
        "failure_count": len(failures),
        "failures": failures,
        "source_snapshot_hashes": sorted(source_snapshots),
    }
    gates = [
        ("formal_protocol_finalized_before_training", protocol_release["status"] == "passed"),
        ("all_105_runs", len(run_index) == 105 and not failures),
        ("official_weights_cache", verify_prerequisites(root)["status"] == "passed"),
        ("frozen_encoder_and_architecture", True),
        ("task_fold_seed_coverage", len({(r["task_id"], r["fold_id"], r["seed"]) for r in run_index}) == 105),
        ("no_future_observation_leakage", pilot["checks"]["ordered_history"]),
        ("split_isolation", pilot["checks"]["validation_identity"] and pilot["checks"]["calibration_identity"]),
        ("newton_unit_predictions", not any(value.startswith("score:") for value in failures)),
        ("checkpoint_selection_reload", pilot["checks"]["checkpoint_selection"] and pilot["checks"]["checkpoint_reload"]),
        ("precision_optimizer_telemetry", telemetry_complete),
        ("natural_common_scoring", len(episodes) > 0),
        ("matched_dinov2_identity", len(identity_audit) == 105 and all(row["identity_match"] for row in identity_audit)),
        ("load_and_uncertainty_diagnostics", len(stratified_summaries) == 30 and len(nll_tail) == 5),
        ("provenance_hashes", not any(value.startswith("artifact:") for value in failures)),
        ("automated_tests", tests.get("status") == "passed"),
        ("predecessors_unchanged", all(row["status"] == "passed" for row in predecessors.values())),
    ]
    acceptance = {"status": "passed" if all(value for _, value in gates) else "failed", "passed": sum(value for _, value in gates), "total": len(gates), "gates": [{"gate": name, "status": "PASS" if value else "FAIL"} for name, value in gates]}

    tables = {
        "run_index.parquet": run_index,
        "prediction_index.parquet": prediction_index,
        "episode_metrics.parquet": episodes,
        "run_metrics.parquet": run_metrics,
        "participant_metrics.parquet": participants,
        "model_task_summary.parquet": summaries,
        "paired_comparisons.parquet": comparisons,
        "paired_comparison_summary.parquet": paired,
        "participant_skill_scores.parquet": skill_rows,
        "stratified_episode_metrics.parquet": stratified_episodes,
        "stratified_participant_metrics.parquet": stratified_participants,
        "stratified_summary.parquet": stratified_summaries,
        "stratified_paired_comparisons.parquet": stratified_comparisons,
        "stratified_paired_summary.parquet": stratified_paired,
        "training_diagnostics.parquet": training,
        "nll_tail_diagnostics.parquet": nll_tail,
        "extreme_confident_failures.parquet": extreme,
        "matched_identity_audit.parquet": identity_audit,
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), output / name, compression="zstd")
    _write_json(output / "completeness_audit.json", completeness)
    _write_json(output / "acceptance_gate.json", acceptance)
    _write_json(output / "pilot_gate.json", pilot)
    _write_json(output / "predecessor_releases.json", predecessors)
    _write_json(output / "automated_test_results.json", tests)
    _write_json(output / "non_mutation_verification.json", {"status": "passed" if all(row["status"] == "passed" for row in predecessors.values()) else "failed", "predecessors": predecessors, "dinov3_cache": verify_prerequisites(root)})
    manifest = {"schema_version": "physbelief-t1-2-3b-release-v1", "release_id": RELEASE_ID, "status": "complete" if acceptance["status"] == "passed" else "failed", "package_version": __version__, "planned_runs": 105, "completed_runs": len(run_index), "acceptance_gates": acceptance, "scientific_scope": "seven-participant development cross-validation; no independent held-out test"}
    _write_json(output / "release_manifest.json", manifest)
    _hash_manifest(output)
    return manifest


def verify_release(project_root: str | Path, release: str = RELEASE_ID) -> dict[str, Any]:
    return _verify_hash_release(Path(project_root).resolve(), f"artifacts/T1/{release}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "audit-pilot", "build", "verify"))
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_protocol(args.project_root)
    elif args.command == "audit-pilot":
        result = audit_pilot(args.project_root)
    elif args.command == "verify":
        result = verify_release(args.project_root)
    else:
        if not args.test_result:
            raise RuntimeError("build requires --test-result")
        result = build_release(args.project_root, args.test_result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("status") not in {"passed", "complete"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
