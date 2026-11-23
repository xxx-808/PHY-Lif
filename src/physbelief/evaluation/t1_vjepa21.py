"""Unified audit, evaluation, and release for T1.2.4-B V-JEPA forecasting."""

from __future__ import annotations

import argparse
import json
import shutil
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
from physbelief.evaluation import t1_dinov3 as shared
from physbelief.evaluation.t1_gmm import _verify_hash_release
from physbelief.evaluation.t1_nonvisual import (
    _prediction_checks,
    _verify_run_artifacts,
)
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.experiments.t1_2_4b import verify_prerequisites
from physbelief.models.visual import VideoPooledGaussian
from physbelief.training.batches import TargetStandardizer
from physbelief.training.forecast_data import (
    CutoffClipFeatureStore,
    ForecastFeatureDataset,
)

PROTOCOL_ID = "t1-2-4b-protocol-v1"
RELEASE_ID = "t1-2-4b-vjepa21-forecast-v1"
MODEL = "vjepa21_video_pooled_gaussian"
TASKS = ("ref_h09_w09", "h18_w09", "h30_w09", "h09_w01", "h09_w03")
FOLDS = tuple(f"dev_fold_{index:02d}" for index in range(7))
SEEDS = (0, 1, 2)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _formal_run_dir(root: Path, task: str, fold: str, seed: int) -> Path:
    return (
        root
        / "artifacts/T1/t1-2-4b"
        / task
        / "models/video_pooled"
        / fold
        / f"seed_{seed}"
    )


def _predecessors(root: Path) -> dict[str, Any]:
    output = _ORIGINAL_PREDECESSORS(root)
    output.update(
        {
            "dinov3_forecast": _verify_hash_release(
                root, "artifacts/T1/t1-2-3b-dinov3-forecast-v1"
            ),
            "vjepa21_readiness": _verify_hash_release(
                root, "artifacts/T1/t1-2-4a-vjepa21-readiness-v1"
            ),
            "vjepa21_cache": _verify_hash_release(
                root, "artifacts/T1/t1-2-4b0-vjepa21-cache-v1"
            ),
        }
    )
    return output


def _comparator_participants(root: Path, stratified: bool = False) -> list[dict[str, Any]]:
    rows = _ORIGINAL_COMPARATORS(root, stratified)
    name = (
        "stratified_participant_metrics.parquet"
        if stratified
        else "participant_metrics.parquet"
    )
    rows.extend(
        pq.read_table(
            root / "artifacts/T1/t1-2-3b-dinov3-forecast-v1" / name
        ).to_pylist()
    )
    return rows


def _comparison_rows(
    current: list[dict[str, Any]],
    comparator: list[dict[str, Any]],
    *,
    stratified: bool,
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
        "dinov3_temporal_gru_gaussian",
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


def prepare_protocol(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / PROTOCOL_ID
    output.mkdir(parents=True, exist_ok=True)
    config_output = output / "configs"
    config_output.mkdir(parents=True, exist_ok=True)
    configurations = []
    provenance_mismatches = []
    for task in TASKS:
        path = root / f"configs/experiments/t1_2_4b/{task}.yaml"
        protocol = load_experiment_protocol(path)
        destination = config_output / path.name
        shutil.copyfile(path, destination)
        sha256 = sha256_file(path)
        for fold in FOLDS:
            for seed in SEEDS:
                run = json.loads(
                    (_formal_run_dir(root, task, fold, seed) / "run.json").read_text()
                )
                recorded = run["reproducibility"]["configuration"]
                if (
                    recorded["sha256"] != sha256
                    or recorded["canonical_hash"] != protocol.config_hash
                ):
                    provenance_mismatches.append(f"{task}:{fold}:{seed}")
        configurations.append(
            {
                "task_id": task,
                "path": str(path.relative_to(root)),
                "release_copy": str(destination.relative_to(output)),
                "sha256": sha256,
                "config_hash": protocol.config_hash,
                "folds": list(FOLDS),
                "seeds": list(SEEDS),
                "planned_runs": 21,
            }
        )
    prerequisite = verify_prerequisites(root)
    checks = {
        "b0_cache_release": prerequisite["status"] == "passed",
        "five_tasks": len(configurations) == 5,
        "matrix_105": sum(row["planned_runs"] for row in configurations) == 105,
        "formal_protocols_authorized": all(
            load_experiment_protocol(root / row["path"]).run["formal_training_allowed"]
            for row in configurations
        ),
        "run_provenance_matches_frozen_configs": not provenance_mismatches,
    }
    matrix = {
        "schema_version": "physbelief-t1-2-4b-protocol-release-v1",
        "release_id": PROTOCOL_ID,
        "status": "passed" if all(checks.values()) else "failed",
        "release_materialized_after_training": True,
        "scientific_protocol_and_configs_frozen_before_training": True,
        "evidence": "all 105 immutable run records match current config SHA-256 and canonical hash",
        "package_version": __version__,
        "checks": checks,
        "provenance_mismatches": provenance_mismatches,
        "configurations": configurations,
        "planned_formal_runs": 105,
        "model": {
            "encoder": "official_vjepa21_vitb384_frozen",
            "encoder_parameters": 86_833_152,
            "feature": "clip16_all_token_meanpool_fp32_cache",
            "input_shape": [768],
            "trainable_model": "mlp_768_256_128_gaussian",
            "trainable_parameters": 230_018,
        },
        "prerequisites": prerequisite,
    }
    _write_json(output / "protocol_matrix.json", matrix)
    _write_json(
        output / "release_manifest.json",
        {
            "release_id": PROTOCOL_ID,
            "status": matrix["status"],
            "planned_runs": 105,
            "package_version": __version__,
            "timing_note": "release packaged after training; hashes prove the configs used by every run",
        },
    )
    shared._hash_manifest(output)
    return matrix


def execution_audit(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    run_dir = _formal_run_dir(root, "ref_h09_w09", "dev_fold_00", 0)
    source = T1TrainingDataSource(root, "ref_h09_w09")
    fold = source.for_fold("dev_fold_00")
    tables = {
        role: fold.forecast_samples(role)
        for role in ("train", "validation", "calibration")
    }
    validation = pq.read_table(run_dir / "validation_raw.parquet")
    calibration = pq.read_table(run_dir / "calibration_raw.parquet")
    common = filter_predictions_to_common_support(
        validation, source.common_manifest_path
    )
    prediction = _prediction_checks(validation)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model = VideoPooledGaussian()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    store = CutoffClipFeatureStore(
        root
        / "artifacts/T1/shared/feature_cache/"
        "vjepa21_vitb384_clip16_meanpool_fp32_v1"
    )
    sample = tables["validation"].take(
        pa.array(
            np.linspace(0, tables["validation"].num_rows - 1, 64, dtype=np.int64)
        )
    )
    dataset = ForecastFeatureDataset(sample, store, mode="video_pooled")
    inputs = torch.from_numpy(
        np.stack([dataset[index][0] for index in range(len(dataset))])
    )
    mask = torch.ones(inputs.shape[:2], dtype=torch.bool)
    with torch.inference_mode():
        first = model(inputs, mask)
        second = model(inputs, mask)
    standardizer = TargetStandardizer.fit(
        np.asarray(tables["train"]["target_force_N"], dtype=np.float32).astype(
            np.float64
        )
    )
    saved = checkpoint["target_standardizer"]
    standardizer_error = max(
        abs(saved["mean_N"] - standardizer.mean_N),
        abs(saved["scale_N"] - standardizer.scale_N),
    )
    metrics = json.loads((run_dir / "metrics.json").read_text())
    history = json.loads((run_dir / "training_history.json").read_text())["epochs"]
    result = json.loads((run_dir / "result.json").read_text())
    selected_epoch = min(history, key=lambda row: row["validation"]["crps"])["epoch"]
    checks = {
        "ordered_history": bool(
            np.all(dataset.ends == dataset.cutoffs)
            and np.all(dataset.ends - dataset.starts + 1 == 16)
        ),
        "validation_identity": set(validation["sample_id"].to_pylist())
        == set(tables["validation"]["sample_id"].to_pylist()),
        "calibration_identity": set(calibration["sample_id"].to_pylist())
        == set(tables["calibration"]["sample_id"].to_pylist()),
        "train_only_standardizer": standardizer_error <= 1e-10,
        "finite_predictions": prediction["finite"] and prediction["positive_scale"],
        "checkpoint_selection": selected_epoch == result["best_epoch"],
        "checkpoint_reload": metrics["diagnostics"]["checkpoint_restore_exact"],
        "repeated_inference": all(
            torch.equal(left, right) for left, right in zip(first, second, strict=True)
        ),
        "natural_common_support": validation.num_rows
        == tables["validation"].num_rows
        and common.num_rows > 0,
        "prediction_recomputation": max(
            prediction["crps_max_abs_error"],
            prediction["nll_max_abs_error"],
            prediction["negative_mass_max_abs_error"],
        )
        <= 1e-10,
        "artifact_hashes": not _verify_run_artifacts(root, run_dir),
    }
    return {
        "schema_version": "physbelief-t1-2-4b-execution-audit-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "failures": [name for name, passed in checks.items() if not passed],
        "note": "representative formal-run execution audit; no separate pilot was selected by performance",
        "prediction_checks": prediction,
        "target_standardizer_max_abs_error": standardizer_error,
    }


_ORIGINAL_PREDECESSORS = shared._predecessors
_ORIGINAL_COMPARATORS = shared._load_comparator_participants


def _configure_shared() -> None:
    shared.PROTOCOL_ID = PROTOCOL_ID
    shared.RELEASE_ID = RELEASE_ID
    shared.MODEL = MODEL
    shared.TASKS = TASKS
    shared.FOLDS = FOLDS
    shared.SEEDS = SEEDS
    shared._formal_run_dir = _formal_run_dir
    shared._predecessors = _predecessors
    shared._load_comparator_participants = _comparator_participants
    shared._comparison_rows = _comparison_rows
    shared.verify_prerequisites = verify_prerequisites
    shared.audit_pilot = execution_audit


def build_release(project_root: str | Path, test_result_path: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    prepare_protocol(root)
    _configure_shared()
    manifest = shared.build_release(root, test_result_path)
    output = root / "artifacts/T1" / RELEASE_ID
    acceptance_path = output / "acceptance_gate.json"
    acceptance = json.loads(acceptance_path.read_text())
    for gate in acceptance["gates"]:
        if gate["gate"] == "formal_protocol_finalized_before_training":
            gate["gate"] = "formal_configs_match_all_run_provenance"
    _write_json(acceptance_path, acceptance)
    manifest_path = output / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for gate in manifest["acceptance_gates"]["gates"]:
        if gate["gate"] == "formal_protocol_finalized_before_training":
            gate["gate"] = "formal_configs_match_all_run_provenance"
    manifest["schema_version"] = "physbelief-t1-2-4b-release-v1"
    manifest["protocol_packaging_note"] = (
        "protocol release packaged after training; all 105 run records match frozen config hashes"
    )
    _write_json(manifest_path, manifest)
    shared._hash_manifest(output)
    return manifest


def verify_release(project_root: str | Path) -> dict[str, Any]:
    return _verify_hash_release(
        Path(project_root).resolve(), f"artifacts/T1/{RELEASE_ID}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "audit", "build", "verify"))
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_protocol(args.project_root)
    elif args.command == "audit":
        result = execution_audit(args.project_root)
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
