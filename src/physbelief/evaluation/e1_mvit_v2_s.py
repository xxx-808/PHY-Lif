"""Read-only release builder for the E1 official MViT v2-S video baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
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
from physbelief.vision.mvit_v2_s_cache import _frame_records, _source_identity

RELEASE_NAME = "e1-mvit-v2-s-video-release-v1"
METRICS = ("crps", "mae", "coverage_80", "width_80_N", "interval_score_80", "nll", "negative_mass")
CACHE_RELATIVE = "artifacts/E1/e1-mvit-v2-s-video-v1/shared/feature_cache/mvit_v2_s_k400_clip16_cls_fp32_v1"
WEIGHTS_SHA256 = "ae3be16733081f6d1cd40e4ab980ca23d6df6dc6486d15ada05a5e8ab8c9b975"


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


def _reference_summary(row: pd.Series) -> dict[str, Any]:
    return {
        "model": str(row["model"]),
        "crps": float(row["crps_episode_macro_N"]),
        "mae": float(row["mae_median_N"]),
        "coverage_80": float(row["coverage_80"]),
        "width_80_N": float(row["width_80_N"]),
        "interval_score_80": float(row["interval_score_80_N"]),
        "nll": float(row["nll_newton_unit"]),
        "negative_mass": float(row["negative_support_probability"]),
    }


def _paired_comparison(left: pd.DataFrame, right: pd.DataFrame, comparator: str) -> dict[str, Any]:
    paired = left[["participant", "crps"]].merge(
        right[["participant", "crps"]], on="participant", suffixes=("_mvit", "_comparator")
    )
    if len(paired) != 7:
        raise RuntimeError(f"MViT comparison with {comparator} is not paired over seven participants")
    differences = (paired["crps_mvit"] - paired["crps_comparator"]).to_numpy(np.float64)
    generator = np.random.default_rng(20261115)
    bootstrap = differences[
        generator.integers(0, len(differences), size=(10_000, len(differences)))
    ].mean(axis=1)
    lopo = np.asarray(
        [np.delete(differences, index).mean() for index in range(len(differences))]
    )
    return {
        "left_model": "mvit_v2_s_video_gaussian",
        "right_model": comparator,
        "crps_difference_left_minus_right": float(differences.mean()),
        "left_wins": int((differences < 0).sum()),
        "participant_count": len(differences),
        "bootstrap_95_low": float(np.quantile(bootstrap, 0.025)),
        "bootstrap_95_high": float(np.quantile(bootstrap, 0.975)),
        "lopo_min": float(lopo.min()),
        "lopo_max": float(lopo.max()),
    }


def _artifact_files(root: Path, folds: Iterable[str], seeds: Iterable[int]) -> list[Path]:
    return [
        root / "models" / "video_pooled" / fold / f"seed_{seed}"
        for fold in folds
        for seed in seeds
    ]


def _audit_cache(root: Path) -> dict[str, Any]:
    cache = root / CACHE_RELATIVE
    metadata = _read_json(cache / "cache_metadata.json")
    inventory = pq.read_table(cache / "shard_inventory.parquet").to_pylist()
    index = pq.read_table(cache / "cutoff_index.parquet").to_pandas()
    manifest = pq.read_table(
        root / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural/ref_h09_w09.parquet",
        columns=["physical_cutoff_id"],
    )
    expected_ids = set(manifest["physical_cutoff_id"].to_pylist())
    observed_ids = set(index["physical_cutoff_id"])
    failure_counts = {
        "feature_shape_or_finite": 0,
        "history_length_or_order": 0,
        "cutoff_alignment": 0,
        "source_row_reference": 0,
        "source_history_hash": 0,
    }
    checked = 0
    references = 0
    for shard in inventory:
        participant = str(shard["participant"])
        sequence = str(shard["sequence"])
        source = _frame_records(root, participant, sequence)
        table = pq.read_table(cache / shard["shard_path"])
        features = np.asarray(table["feature"].to_pylist(), dtype=np.float32)
        failure_counts["feature_shape_or_finite"] += int(
            features.ndim != 2 or features.shape[1] != 768 or not np.isfinite(features).all()
        )
        for row in table.to_pylist():
            checked += 1
            frames = [int(value) for value in row["history_frame_ids"]]
            expected_frames = list(range(int(row["history_start_frame"]), int(row["history_end_frame"]) + 1))
            references += len(frames)
            failure_counts["history_length_or_order"] += int(
                len(frames) != 16 or frames != expected_frames
            )
            failure_counts["cutoff_alignment"] += int(
                int(row["history_end_frame"]) != int(row["cutoff_frame"])
            )
            records = [source[frame] for frame in frames]
            failure_counts["source_row_reference"] += int(
                any(record["rgb_path"] != row["source_rgb_path"] for record in records)
                or [int(record["rgb_row_group"]) for record in records]
                != [int(value) for value in row["source_row_groups"]]
                or [int(record["rgb_row_in_group"]) for record in records]
                != [int(value) for value in row["source_rows_in_group"]]
            )
            failure_counts["source_history_hash"] += int(
                _source_identity(records) != row["source_history_sha256"]
            )
    identity_failures = len(expected_ids - observed_ids) + len(observed_ids - expected_ids)
    checks = {
        "metadata_complete": metadata.get("status") == "complete",
        "cache_id": metadata.get("cache_id")
        == "mvit_v2_s_k400_clip16_cls_fp32_v1",
        "dimension_dtype": metadata.get("feature_dimension") == 768
        and metadata.get("feature_dtype") == "float32",
        "coverage": checked == 167_123 and len(inventory) == 434 and identity_failures == 0,
        "official_weights": metadata.get("encoder", {}).get("checkpoint_sha256") == WEIGHTS_SHA256,
        "official_mvit_v2_s_cls": metadata.get("encoder", {}).get("backbone_parameters")
        == 34_230_144
        and metadata.get("encoder", {}).get("weights_enum")
        == "MViT_V2_S_Weights.KINETICS400_V1"
        and metadata.get("encoder", {}).get("feature")
        == "final_normalized_cls_token_before_classifier",
        "native_clip_protocol": metadata.get("clip_frames") == 16
        and metadata.get("sampling_stride") == 1
        and metadata.get("preprocessing", {}).get("center_crop") == [224, 224],
        "frozen_eval_classifier_removed": metadata.get("encoder", {}).get("frozen") is True
        and metadata.get("encoder", {}).get("eval_mode") is True
        and metadata.get("encoder", {}).get("classifier_removed") is True,
        "source_and_feature_failures_zero": not any(failure_counts.values()),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "features_checked": checked,
        "source_frame_references_checked": references,
        "sequence_shards": len(inventory),
        "identity_failures": identity_failures,
        "failure_counts": failure_counts,
        "metadata": metadata,
    }


def build(project_root: str | Path = ".") -> dict[str, Any]:
    root = Path(project_root).resolve()
    protocol = load_experiment_protocol(root / "configs/experiments/e1_mvit_v2_s_video.yaml")
    artifact_root = root / protocol.run["artifact_root"]
    release = root / "artifacts/E1" / RELEASE_NAME
    release.mkdir(parents=True, exist_ok=True)
    cache_audit = _audit_cache(root)
    _write_json(release / "cache_audit.json", cache_audit)
    if cache_audit["status"] != "pass":
        raise RuntimeError(f"MViT v2-S cache audit failed: {cache_audit['checks']}")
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
        if parameter_count != 230018:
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
        raise RuntimeError(f"MViT v2-S release audit failed for {failure_count} runs")
    run_frame = pd.DataFrame(run_rows)
    participant_frame = run_frame.groupby(["fold_id", "participant"], as_index=False)[list(METRICS)].mean()
    summary = {metric: float(participant_frame[metric].mean()) for metric in METRICS}
    summary.update({"model": "mvit_v2_s_video_gaussian", "sample_support": 167123, "episode_support": 434, "participant_support": 7})

    t125 = root / "artifacts/T1/t1-2-5-consolidation-crps-audit-v1"
    reference = pq.read_table(t125 / "publication_reference_task.parquet").to_pandas()
    dino_summary = _reference_summary(
        reference[reference["model"] == "dinov2_static_rgb_gaussian"].iloc[0]
    )
    vjepa_summary = _reference_summary(
        reference[reference["model"] == "vjepa21_video_pooled_gaussian"].iloc[0]
    )
    time_summary = _reference_summary(
        reference[reference["model"] == "time_only_gaussian"].iloc[0]
    )
    resnet_summary = _read_json(
        root / "artifacts/E1/e1-resnet50-static-release-v1/release_manifest.json"
    )["resnet50_summary"]
    r2_summary = _read_json(
        root / "artifacts/E1/e1-r2plus1d18-video-release-v1/release_manifest.json"
    )["r2plus1d18_summary"]
    tsm_summary = _read_json(
        root / "artifacts/E1/e1-tsm-resnet50-video-release-v1/release_manifest.json"
    )["tsm_resnet50_summary"]
    slowfast_summary = _read_json(
        root / "artifacts/E1/e1-slowfast-r50-video-release-v1/release_manifest.json"
    )["slowfast_r50_summary"]

    reconstructed = pq.read_table(t125 / "participant_metrics_reconstructed.parquet").to_pandas()
    reconstructed = reconstructed[
        (reconstructed["task_id"] == "ref_h09_w09")
        & (reconstructed["support"] == "natural")
        & (reconstructed["load_group"] == "all")
    ]

    def reconstructed_participants(model: str) -> pd.DataFrame:
        values = reconstructed[reconstructed["model"] == model][
            ["participant_id", "crps"]
        ].rename(columns={"participant_id": "participant"})
        return values

    resnet_participants = pq.read_table(
        root / "artifacts/E1/e1-resnet50-static-release-v1/participant_metrics.parquet"
    ).to_pandas()
    r2_participants = pq.read_table(
        root / "artifacts/E1/e1-r2plus1d18-video-release-v1/participant_metrics.parquet"
    ).to_pandas()
    tsm_participants = pq.read_table(
        root / "artifacts/E1/e1-tsm-resnet50-video-release-v1/participant_metrics.parquet"
    ).to_pandas()
    slowfast_participants = pq.read_table(
        root / "artifacts/E1/e1-slowfast-r50-video-release-v1/participant_metrics.parquet"
    ).to_pandas()
    comparisons = [
        _paired_comparison(
            participant_frame,
            reconstructed_participants("time_only_gaussian"),
            "time_only_gaussian",
        ),
        _paired_comparison(
            participant_frame,
            reconstructed_participants("dinov2_static_rgb_gaussian"),
            "dinov2_static_rgb_gaussian",
        ),
        _paired_comparison(participant_frame, resnet_participants, "resnet50_static_rgb_gaussian"),
        _paired_comparison(participant_frame, r2_participants, "r2plus1d18_video_gaussian"),
        _paired_comparison(participant_frame, tsm_participants, "tsm_resnet50_video_gaussian"),
        _paired_comparison(
            participant_frame, slowfast_participants, "slowfast_r50_video_gaussian"
        ),
        _paired_comparison(
            participant_frame,
            reconstructed_participants("vjepa21_video_pooled_gaussian"),
            "vjepa21_video_pooled_gaussian",
        ),
    ]

    pq.write_table(pa.Table.from_pandas(run_frame, preserve_index=False), release / "run_metrics.parquet")
    pq.write_table(pa.Table.from_pandas(participant_frame, preserve_index=False), release / "participant_metrics.parquet")
    pq.write_table(
        pa.Table.from_pylist(
            [
                summary,
                time_summary,
                dino_summary,
                resnet_summary,
                r2_summary,
                tsm_summary,
                slowfast_summary,
                vjepa_summary,
            ]
        ),
        release / "model_comparison.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(comparisons), release / "paired_participant_comparison.parquet"
    )
    shutil.copy2(
        root / CACHE_RELATIVE / "direct_cache_comparison.json",
        release / "direct_cache_comparison.json",
    )
    engineering_path = (
        artifact_root / "engineering" / "real_clip_forward_and_logit_reconstruction.json"
    )
    shutil.copy2(engineering_path, release / "real_clip_forward_and_logit_reconstruction.json")
    direct_cache = _read_json(root / CACHE_RELATIVE / "direct_cache_comparison.json")
    engineering = _read_json(engineering_path)
    architecture = {
        "status": "pass"
        if direct_cache.get("status") == "pass"
        and engineering.get("feature_shape") == [1, 768]
        and engineering.get("captured_cls_feature_max_abs") == 0.0
        and engineering.get("reconstructed_logits_max_abs") == 0.0
        else "fail",
        "official_model": "TorchVision MViT v2-S Kinetics-400 V1",
        "source_revision": cache_audit["metadata"]["encoder"]["source_revision"],
        "checkpoint_sha256": cache_audit["metadata"]["encoder"]["checkpoint_sha256"],
        "native_and_downstream_input": {"frames": 16, "resolution": [224, 224]},
        "backbone_parameters": 34_230_144,
        "feature": "final_normalized_cls_token",
        "feature_dimension": 768,
        "classifier_logits_used": False,
        "captured_cls_feature_max_abs": engineering.get("captured_cls_feature_max_abs"),
        "classifier_logit_reconstruction_max_abs": engineering.get(
            "reconstructed_logits_max_abs"
        ),
        "direct_cache_status": direct_cache.get("status"),
        "temporal_order_diagnostic": direct_cache.get("temporal_order_diagnostic"),
    }
    _write_json(release / "architecture_audit.json", architecture)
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
        "mvit_v2_s_summary": summary,
        "comparisons": comparisons,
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
