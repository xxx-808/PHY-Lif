"""Read-only release builder for the E1 ResNet-50 static Gaussian baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.special import ndtr, ndtri

from physbelief.evaluation.t1_2_5_crps import gaussian_crps_independent
from physbelief.experiments.protocols import load_experiment_protocol

RELEASE_NAME = "e1-resnet50-static-release-v1"
METRICS = ("crps", "mae", "coverage_80", "width_80_N", "interval_score_80", "nll", "negative_mass")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _score(table: pa.Table) -> pd.DataFrame:
    frame = table.to_pandas()
    location = frame["location_N"].to_numpy(np.float64)
    scale = frame["scale_N"].to_numpy(np.float64)
    target = frame["target_force_N"].to_numpy(np.float64)
    if not np.isfinite(location).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise RuntimeError("prediction contains invalid Gaussian parameters")
    lower = location + scale * ndtri(0.1)
    upper = location + scale * ndtri(0.9)
    alpha = 0.2
    frame["crps_independent"] = gaussian_crps_independent(location, scale, target)
    frame["mae_independent"] = np.abs(location - target)
    frame["coverage_80_independent"] = ((target >= lower) & (target <= upper)).astype(float)
    frame["width_80_N_independent"] = upper - lower
    frame["interval_score_80_independent"] = (
        upper
        - lower
        + (2.0 / alpha) * (lower - target) * (target < lower)
        + (2.0 / alpha) * (target - upper) * (target > upper)
    )
    standardized = (target - location) / scale
    frame["nll_independent"] = 0.5 * np.log(2.0 * np.pi) + np.log(scale) + 0.5 * standardized**2
    frame["negative_mass_independent"] = ndtr(-location / scale)
    return frame


def _episode_macro(frame: pd.DataFrame) -> dict[str, float]:
    columns = [f"{metric}_independent" for metric in METRICS]
    episodes = frame.groupby(["participant", "sequence"], sort=True)[columns].mean()
    return {metric: float(episodes[f"{metric}_independent"].mean()) for metric in METRICS}


def _artifact_files(root: Path, folds: Iterable[str], seeds: Iterable[int]) -> list[Path]:
    return [
        root / "models" / "static_rgb" / fold / f"seed_{seed}"
        for fold in folds
        for seed in seeds
    ]


def build(project_root: str | Path = ".") -> dict[str, Any]:
    root = Path(project_root).resolve()
    protocol = load_experiment_protocol(root / "configs/experiments/e1_resnet50_static.yaml")
    artifact_root = root / protocol.run["artifact_root"]
    release = root / "artifacts/E1" / RELEASE_NAME
    release.mkdir(parents=True, exist_ok=True)
    split_doc = _read_json(root / "02_benchmark_samples/splits.json")
    folds = [row["fold_id"] for row in split_doc["folds"]]
    validation_participants = {
        row["fold_id"]: row["validation_participant"] for row in split_doc["folds"]
    }
    seeds = [int(seed) for seed in protocol.run["seeds"]]
    expected_manifest = pq.read_table(root / "02_benchmark_samples/forecast_manifest.parquet").to_pandas()

    run_rows: list[dict[str, Any]] = []
    identity_failures: list[dict[str, Any]] = []
    maximum_errors = {"crps": 0.0, "mae": 0.0, "nll": 0.0, "negative_mass": 0.0}
    validation_keys: set[tuple[str, str, int]] = set()
    total_rows = 0
    elapsed = 0.0
    optimizer_steps = attempted_steps = skipped_steps = 0
    peak_allocated = peak_reserved = 0
    best_epochs: list[int] = []

    run_dirs = _artifact_files(artifact_root, folds, seeds)
    for run_dir in run_dirs:
        required = ("best.pt", "validation_raw.parquet", "calibration_raw.parquet", "metrics.json", "result.json", "run.json")
        missing = [name for name in required if not (run_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"incomplete formal run {run_dir}: {missing}")
        result = _read_json(run_dir / "result.json")
        metrics = _read_json(run_dir / "metrics.json")
        calibration = _read_json(run_dir / "calibration.json")
        fold = str(result["fold_id"])
        seed = int(result["seed"])
        table = pq.read_table(run_dir / "validation_raw.parquet")
        scored = _score(table)
        expected = expected_manifest[
            (expected_manifest["fold_id"] == fold) & (expected_manifest["split"] == "validation")
        ]
        failures: list[str] = []
        if set(scored["sample_id"]) != set(expected["sample_id"]):
            failures.append("validation_sample_identity")
        if set(scored["participant"]) != {validation_participants[fold]}:
            failures.append("validation_participant")
        if set(scored["split"]) != {"validation"}:
            failures.append("validation_split")
        if not np.array_equal(scored["history_end_frame"], scored["cutoff_frame"]):
            failures.append("history_cutoff")
        if not np.array_equal(scored["target_start_frame"], scored["cutoff_frame"] + 1):
            failures.append("target_start")
        if not np.array_equal(scored["target_end_frame"], scored["cutoff_frame"] + 9):
            failures.append("target_end")
        joined = scored[["sample_id", "target_force_N"]].merge(
            expected[["sample_id", "target_force_N"]], on="sample_id", suffixes=("_prediction", "_manifest")
        )
        target_error = float(np.max(np.abs(joined["target_force_N_prediction"] - joined["target_force_N_manifest"])))
        if target_error > 1e-5:
            failures.append("target_value")
        checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        state = checkpoint["model_state_dict"]
        parameter_count = int(sum(value.numel() for value in state.values()))
        if parameter_count != 557698:
            failures.append("trainable_parameter_count")
        if not all(bool(torch.isfinite(value).all()) for value in state.values()):
            failures.append("checkpoint_nonfinite")
        if calibration["method"] != "none" or calibration["applied"]:
            failures.append("calibration_applied")
        if metrics["calibration_was_used_for_selection"]:
            failures.append("calibration_used_for_selection")
        for stored, independent in (
            ("crps", "crps_independent"),
            ("absolute_error", "mae_independent"),
            ("nll", "nll_independent"),
            ("negative_mass", "negative_mass_independent"),
        ):
            error = float(np.max(np.abs(scored[stored] - scored[independent])))
            maximum_errors["mae" if stored == "absolute_error" else stored] = max(
                maximum_errors["mae" if stored == "absolute_error" else stored], error
            )
            if error > 2e-8:
                failures.append(f"stored_{stored}_mismatch")
        identity_failures.append({"run_dir": str(run_dir), "failure_codes": failures})
        total_rows += len(scored)
        validation_keys.update(zip(scored["participant"], scored["sequence"], scored["cutoff_frame"]))
        row = {"fold_id": fold, "participant": validation_participants[fold], "seed": seed, **_episode_macro(scored)}
        row.update({"best_epoch": int(result["best_epoch"]), "elapsed_seconds": float(result["elapsed_seconds"])})
        run_rows.append(row)
        elapsed += float(result["elapsed_seconds"])
        optimizer_steps += int(result["optimizer_steps"])
        attempted_steps += int(result["attempted_steps"])
        skipped_steps += int(result["skipped_nonfinite_gradient_steps"])
        peak_allocated = max(peak_allocated, int(result["peak_cuda_allocated_bytes"]))
        peak_reserved = max(peak_reserved, int(result["peak_cuda_reserved_bytes"]))
        best_epochs.append(int(result["best_epoch"]))

    failure_count = sum(bool(row["failure_codes"]) for row in identity_failures)
    if failure_count:
        _write_json(release / "failed_audit.json", identity_failures)
        raise RuntimeError(f"ResNet-50 release audit failed for {failure_count} runs")
    run_frame = pd.DataFrame(run_rows)
    participant_frame = run_frame.groupby(["fold_id", "participant"], as_index=False)[list(METRICS)].mean()
    summary = {metric: float(participant_frame[metric].mean()) for metric in METRICS}
    summary.update({"model": "resnet50_static_rgb_gaussian", "sample_support": 167123, "episode_support": 434, "participant_support": 7})

    t125 = root / "artifacts/T1/t1-2-5-consolidation-crps-audit-v1"
    reference = pq.read_table(t125 / "publication_reference_task.parquet").to_pandas()
    dino = reference[reference["model"] == "dinov2_static_rgb_gaussian"].iloc[0]
    dino_summary = {
        "model": "dinov2_static_rgb_gaussian",
        "crps": float(dino["crps_episode_macro_N"]),
        "mae": float(dino["mae_median_N"]),
        "coverage_80": float(dino["coverage_80"]),
        "width_80_N": float(dino["width_80_N"]),
        "interval_score_80": float(dino["interval_score_80_N"]),
        "nll": float(dino["nll_newton_unit"]),
        "negative_mass": float(dino["negative_support_probability"]),
    }
    dino_participants = pq.read_table(t125 / "participant_metrics_reconstructed.parquet").to_pandas()
    dino_participants = dino_participants[
        (dino_participants["task_id"] == "ref_h09_w09")
        & (dino_participants["model"] == "dinov2_static_rgb_gaussian")
        & (dino_participants["support"] == "natural")
        & (dino_participants["load_group"] == "all")
    ]
    paired = participant_frame.merge(
        dino_participants[["participant_id", "crps"]],
        left_on="participant",
        right_on="participant_id",
        suffixes=("_resnet50", "_dinov2"),
    )
    paired["crps_difference_resnet50_minus_dinov2"] = paired["crps_resnet50"] - paired["crps_dinov2"]

    pq.write_table(pa.Table.from_pandas(run_frame, preserve_index=False), release / "run_metrics.parquet")
    pq.write_table(pa.Table.from_pandas(participant_frame, preserve_index=False), release / "participant_metrics.parquet")
    pq.write_table(pa.Table.from_pylist([summary, dino_summary]), release / "model_comparison.parquet")
    pq.write_table(pa.Table.from_pandas(paired, preserve_index=False), release / "paired_participant_comparison.parquet")
    training = {
        "formal_runs": len(run_dirs),
        "completed_runs": len(run_rows),
        "failed_runs": 0,
        "elapsed_gpu_seconds_sum": elapsed,
        "elapsed_gpu_hours_sum": elapsed / 3600.0,
        "optimizer_steps": optimizer_steps,
        "attempted_steps": attempted_steps,
        "nonfinite_gradient_skips": skipped_steps,
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "best_epoch_min": min(best_epochs),
        "best_epoch_median": float(np.median(best_epochs)),
        "best_epoch_max": max(best_epochs),
    }
    audit = {
        "status": "pass",
        "run_count": len(run_rows),
        "validation_prediction_files": len(run_rows),
        "validation_rows_with_seed_repeats": total_rows,
        "unique_validation_cutoffs": len(validation_keys),
        "expected_unique_validation_cutoffs": 167123,
        "episode_support": int(expected_manifest[expected_manifest["split"] == "validation"][["participant", "sequence"]].drop_duplicates().shape[0]),
        "maximum_stored_vs_independent_error": maximum_errors,
        "identity_failure_count": 0,
        "target_tolerance_N": 1e-5,
        "score_tolerance": 2e-8,
        "calibration_used_in_primary_metrics": False,
        "independent_test_participants": 0,
    }
    _write_json(release / "audit.json", audit)
    _write_json(release / "training_summary.json", training)
    _write_json(release / "protocol_identity.json", {"config_path": str(protocol.config_path), "config_hash": protocol.config_hash, "status": protocol.status})

    files = sorted(path for path in release.iterdir() if path.is_file() and path.name not in {"release_manifest.json", "release_files_sha256.csv"})
    with (release / "release_files_sha256.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in files:
            writer.writerow({"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {
        "release": RELEASE_NAME,
        "status": "pass",
        "scope": "development_cross_validation",
        "task_id": "ref_h09_w09",
        "support": "natural",
        "resnet50_summary": summary,
        "dinov2_static_summary": dino_summary,
        "training": training,
        "audit": audit,
        "checksum_table_sha256": _sha256(release / "release_files_sha256.csv"),
    }
    _write_json(release / "release_manifest.json", manifest)
    return manifest


def verify(project_root: str | Path = ".") -> dict[str, Any]:
    release = Path(project_root).resolve() / "artifacts/E1" / RELEASE_NAME
    failures = []
    with (release / "release_files_sha256.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = release / row["path"]
            if not path.is_file() or path.stat().st_size != int(row["bytes"]) or _sha256(path) != row["sha256"]:
                failures.append(row["path"])
    return {"release": RELEASE_NAME, "checked_files": sum(1 for _ in csv.DictReader((release / "release_files_sha256.csv").open())), "failure_count": len(failures), "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    report = build(args.project_root) if args.command == "build" else verify(args.project_root)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report.get("failure_count", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
