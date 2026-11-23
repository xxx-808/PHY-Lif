"""Readiness, audit, and release support for T1.2.2-B adapted forecasting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from physbelief import __version__
from physbelief.data.t1_training import T1TrainingDataSource, filter_predictions_to_common_support
from physbelief.evaluation.remediation import _snapshot_after
from physbelief.evaluation.t1_gmm import _verify_hash_release
from physbelief.evaluation.t1_nonvisual import _prediction_checks, _verify_run_artifacts
from physbelief.experiments.e1_6 import _verify as verify_e1_release
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.training.batches import TargetStandardizer
from physbelief.training.e1_adapted_prefix import E1PrefixAdaptedTrainer

PILOT_ID = "t1-2-2b-pilot-v1"
READINESS_ID = "t1-2-2b-readiness-v1"
RELEASE_ID = "t1-2-2b-adapted-v1"
MODEL = "adapted_temporal_gru_gaussian"
TASKS = ("h18_w09", "h30_w09", "h09_w01", "h09_w03")
FOLDS = tuple(f"dev_fold_{index:02d}" for index in range(7))
SEEDS = (0, 1, 2)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _hash_manifest(directory: Path) -> None:
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.name != "release_files_sha256.csv")
    with (directory / "release_files_sha256.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in files:
            writer.writerow({"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})


def _pilot_dir(root: Path) -> Path:
    return root / "artifacts/T1" / PILOT_ID / "h18_w09/models" / MODEL / "dev_fold_00/seed_0"


def audit_pilot(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    run_dir = _pilot_dir(root)
    source = T1TrainingDataSource(root, "h18_w09")
    fold = source.for_fold("dev_fold_00")
    tables = {role: fold.forecast_samples(role) for role in ("train", "validation", "calibration")}
    validation = pq.read_table(run_dir / "validation_raw.parquet")
    calibration = pq.read_table(run_dir / "calibration_raw.parquet")
    common = filter_predictions_to_common_support(validation, source.common_manifest_path)
    prediction = _prediction_checks(validation)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    protocol = load_experiment_protocol(root / "configs/experiments/t1_2_2b/pilot_h18_w09.yaml")
    trainer = E1PrefixAdaptedTrainer(root, root.parent / "Phy-data", protocol, device="cpu", data_source=source)
    model = trainer._model()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    inventory = {
        "trainable_total": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trainable_tail": sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
        "trainable_gru_head": sum(p.numel() for p in model.temporal.parameters() if p.requires_grad),
        "frozen_prefix": 18_505_344,
        "full_model": 22_977_538,
    }
    expected_standardizer = TargetStandardizer.fit(np.asarray(tables["train"]["target_force_N"], dtype=np.float32).astype(np.float64))
    saved = checkpoint["target_standardizer"]
    standardizer_error = max(abs(saved["mean_N"] - expected_standardizer.mean_N), abs(saved["scale_N"] - expected_standardizer.scale_N))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    run = json.loads((run_dir / "run.json").read_text())
    numerics = metrics["diagnostics"]["training_numerics"]
    expected_sources = {row["sample_id"]: row["source_id"] for row in tables["validation"].to_pylist()}
    history = json.loads((run_dir / "training_history.json").read_text())["epochs"]
    best, selected = float("inf"), None
    for row in history:
        if row["validation_crps"] < best - 1e-4:
            best, selected = row["validation_crps"], row["epoch"]
    checks = {
        "validation_identity": set(validation["sample_id"].to_pylist()) == set(tables["validation"]["sample_id"].to_pylist()),
        "calibration_identity": set(calibration["sample_id"].to_pylist()) == set(tables["calibration"]["sample_id"].to_pylist()),
        "source_identity": all(expected_sources[row["sample_id"]] == row["source_id"] for row in validation.select(["sample_id", "source_id"]).to_pylist()),
        "common_support": common.num_rows == len(set(common["physical_cutoff_id"].to_pylist())),
        "prediction_numerics": prediction["finite"] and prediction["positive_scale"] and max(prediction["crps_max_abs_error"], prediction["nll_max_abs_error"], prediction["negative_mass_max_abs_error"]) <= 1e-10,
        "train_only_standardizer": standardizer_error <= 1e-10,
        "parameter_inventory": inventory == {"trainable_total": 4_472_194, "trainable_tail": 3_551_232, "trainable_gru_head": 920_962, "frozen_prefix": 18_505_344, "full_model": 22_977_538},
        "gradient_flow": metrics["diagnostics"]["first_backbone_gradient_norm"] > 0 and metrics["diagnostics"]["first_predictor_gradient_norm"] > 0,
        "bf16_no_scaler": numerics["autocast_dtype"] == "bfloat16" and numerics["grad_scaler_enabled"] is False and numerics["grad_scaler_scale_diagnostics"] is None,
        "finite_training": numerics["nonfinite_loss_count"] == numerics["nonfinite_gradient_count"] == numerics["nonfinite_prediction_count"] == 0,
        "optimizer_accounting": numerics["attempted_steps"] == numerics["optimizer_steps"] and numerics["skipped_nonfinite_gradient_steps"] == 0,
        "checkpoint_selection": selected == result["best_epoch"] and metrics["diagnostics"]["checkpoint_restore_exact"],
        "calibration_isolated": not metrics["calibration_was_used_for_selection"],
        "artifact_hashes": not _verify_run_artifacts(root, run_dir),
        "provenance_v2": run["reproducibility"]["schema_version"] == "physbelief-run-provenance-v2",
    }
    output = {
        "schema_version": "physbelief-t1-2-2b-pilot-audit-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "failures": [name for name, passed in checks.items() if not passed],
        "parameter_inventory": inventory,
        "prediction_checks": prediction,
        "natural_validation_rows": validation.num_rows,
        "common_validation_rows": common.num_rows,
        "target_standardizer_max_abs_error": standardizer_error,
        "training_numerics": numerics,
        "runtime": {name: result[name] for name in ("elapsed_seconds", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "encoded_frame_count", "optimizer_steps")},
        "historical_bf16_consistency": json.loads((root / "artifacts/E1/e1-5-v1/summary/e1_5a/bf16_path_consistency.json").read_text()),
    }
    _write_json(root / "artifacts/T1" / PILOT_ID / "pilot_audit.json", output)
    return output


def build_readiness(project_root: str | Path, test_result: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / READINESS_ID
    output.mkdir(parents=True, exist_ok=True)
    pilot = audit_pilot(root)
    tests = json.loads(Path(test_result).read_text())
    paths = {
        "t1_protocol": "artifacts/T1/t1-temporal-protocol-v2",
        "baseline_audit": "artifacts/T1/baseline-implementation-audit-v1",
        "remediation": "artifacts/T1/baseline-reproducibility-remediation-v1",
        "training_readiness": "artifacts/T1/t1-2-1a-training-readiness-v1",
        "nonvisual": "artifacts/T1/t1-2-1b-nonvisual-v1",
        "visual": "artifacts/T1/t1-2-1c-visual-v1",
        "visual_diagnostics": "artifacts/T1/t1-2-1c-diagnostics-v1",
        "gmm": "artifacts/T1/t1-2-2a-gmm-v1",
    }
    predecessors = {name: _verify_hash_release(root, path) for name, path in paths.items()}
    predecessors["e1"] = verify_e1_release(root, root / "artifacts/E1/e1-development-v1")
    cache = root / "artifacts/E1/e1-5-v1/shared/dinov2_vits14_prefix10_fp32"
    metadata = json.loads((cache / "metadata.json").read_text())
    cache_audit = json.loads((cache / "audit.json").read_text())
    gates = {
        "predecessor_hashes": all(row["status"] == "passed" for row in predecessors.values()),
        "pilot": pilot["status"] == "passed",
        "prefix_cache": metadata["prefix_blocks"] == 10 and metadata["remaining_trainable_blocks"] == 2 and metadata["token_shape"] == [257, 384] and metadata["token_dtype"] == "float32" and cache_audit["status"] == "complete" and cache_audit["hash_failure_count"] == 0 and cache_audit["source_frame_identity"],
        "bf16_consistency": pilot["historical_bf16_consistency"]["status"] == "passed",
        "automated_tests": tests["status"] == "passed",
    }
    gate = {"status": "passed" if all(gates.values()) else "failed", "gates": [{"gate": name, "status": "PASS" if passed else "FAIL"} for name, passed in gates.items()], "pilot": pilot, "predecessors": predecessors, "cache_metadata": metadata, "tests": tests, "formal_training_started": False}
    _write_json(output / "pretraining_gate.json", gate)
    _write_json(output / "immutable_input_snapshot.json", _snapshot_after(root))
    _write_json(output / "test_results.json", tests)
    manifest = {"schema_version": "physbelief-t1-2-2b-readiness-v1", "release_id": READINESS_ID, "status": "complete" if gate["status"] == "passed" else "failed", "package_version": __version__, "formal_training_started": False}
    _write_json(output / "release_manifest.json", manifest)
    _hash_manifest(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit-pilot", "readiness"))
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    result = audit_pilot(args.project_root) if args.command == "audit-pilot" else build_readiness(args.project_root, args.test_result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] not in {"passed", "complete"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
