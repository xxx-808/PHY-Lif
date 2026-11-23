"""Release the E1 VideoMAE baseline using the existing E1 scoring and aggregation."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief.evaluation.e1_mvit_v2_s import METRICS, _episode_macro, _reference_summary, _score
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.models.visual import VideoPooledGaussian
from physbelief.vision.mvit_v2_s_cache import (
    _frame_records,
    _source_identity,
    _validate_shard,
    collect_authorized_cutoffs,
    group_cutoffs,
)
from physbelief.vision.videomae_cache import ARTIFACT, CACHE, CACHE_ID

RELEASE = "artifacts/E1/e1-videomae-vitb-video-release-v1"
MODEL = "videomae_vitb_video_gaussian"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def audit_cache(root):
    cache = root / CACHE
    metadata = read(cache / "cache_metadata.json")
    checks = {
        "complete": metadata["status"] == "complete",
        "identity": metadata["cache_id"] == CACHE_ID,
        "shape_dtype": metadata["feature_dimension"] == 768
        and metadata["feature_dtype"] == "float32",
        "frozen": metadata["encoder"]["frozen"] and metadata["encoder"]["eval_mode"],
        "unmasked": metadata["encoder"]["masking"] is False,
        "pretrained_tensors": metadata["encoder"]["loading_audit"][
            "all_encoder_tensors_equal_checkpoint"
        ],
    }
    for key in ["index", "inventory"]:
        checks[key + "_sha256"] = (
            sha256_file(cache / metadata[key]["path"]) == metadata[key]["sha256"]
        )
    inventory = pq.read_table(cache / "shard_inventory.parquet").to_pylist()
    groups = group_cutoffs(collect_authorized_cutoffs(root))
    source_failures, count = 0, 0
    for shard in inventory:
        participant, sequence = shard["participant"], shard["sequence"]
        path = cache / shard["shard_path"]
        valid = _validate_shard(path, groups[(participant, sequence)])
        if valid["sha256"] != shard["shard_sha256"]:
            raise RuntimeError(f"VideoMAE cache shard hash failed: {path}")
        source = _frame_records(root, participant, sequence)
        for row in pq.read_table(path).to_pylist():
            ids = list(range(row["history_start_frame"], row["history_end_frame"] + 1))
            records = [source[i] for i in ids]
            good = (
                len(ids) == 16
                and ids == row["history_frame_ids"]
                and row["history_end_frame"] == row["cutoff_frame"]
                and all(x["rgb_valid"] and x["joint_valid"] for x in records)
                and all(x["rgb_path"] == row["source_rgb_path"] for x in records)
                and [x["rgb_row_group"] for x in records] == row["source_row_groups"]
                and [x["rgb_row_in_group"] for x in records] == row["source_rows_in_group"]
                and _source_identity(records) == row["source_history_sha256"]
            )
            source_failures += int(not good)
            count += 1
    expected = {x["physical_cutoff_id"] for rows in groups.values() for x in rows}
    observed = pq.read_table(cache / "cutoff_index.parquet")["physical_cutoff_id"].to_pylist()
    checks["source_history"] = source_failures == 0
    checks["coverage"] = (
        count == len(observed) == len(set(observed)) == 167123 and set(observed) == expected
    )
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "features_checked": count,
        "source_frame_references_checked": 16 * count,
        "source_failures": source_failures,
        "metadata": metadata,
    }
    if result["status"] != "pass":
        raise RuntimeError(result["checks"])
    return result


def paired(left, right, name):
    frame = left[["participant", "crps"]].merge(
        right[["participant", "crps"]], on="participant", validate="one_to_one"
    )
    if len(frame) != 7:
        raise RuntimeError("comparison must contain seven matched participants")
    delta = (frame.crps_x - frame.crps_y).to_numpy()
    rng = np.random.default_rng(20261115)
    bootstrap = delta[rng.integers(0, 7, (10000, 7))].mean(1)
    lopo = [np.delete(delta, i).mean() for i in range(7)]
    return {
        "left_model": MODEL,
        "right_model": name,
        "delta_crps": float(delta.mean()),
        "left_wins": int((delta < 0).sum()),
        "participant_count": 7,
        "bootstrap_low": float(np.quantile(bootstrap, 0.025)),
        "bootstrap_high": float(np.quantile(bootstrap, 0.975)),
        "lopo_min": float(min(lopo)),
        "lopo_max": float(max(lopo)),
    }


def build(root):
    release = root / RELEASE
    release.mkdir(parents=True, exist_ok=True)
    protocol = load_experiment_protocol(root / "configs/experiments/e1_videomae_vitb_video.yaml")
    for path in [
        root / ARTIFACT / "engineering/readiness.json",
        root / CACHE / "direct_cache_comparison.json",
    ]:
        if read(path)["status"] != "pass":
            raise RuntimeError(f"VideoMAE prerequisite failed: {path}")
    cache = audit_cache(root)
    write(release / "cache_audit.json", cache)
    raw_manifest = pq.read_table(
        root / "02_benchmark_samples/forecast_manifest.parquet"
    ).to_pandas()
    splits = read(root / "02_benchmark_samples/splits.json")["folds"]
    run_rows, snapshots, identity, tracked_outputs = [], set(), set(), 0
    training = {
        "attempted_steps": 0,
        "optimizer_steps": 0,
        "nonfinite_gradient_skips": 0,
        "elapsed_seconds_sum": 0.0,
        "peak_cuda_allocated_bytes": 0,
        "peak_cuda_reserved_bytes": 0,
    }
    errors = {"crps": 0.0, "absolute_error": 0.0, "nll": 0.0, "negative_mass": 0.0}
    for split in splits:
        fold = split["fold_id"]
        expected = raw_manifest[
            (raw_manifest.fold_id == fold) & (raw_manifest.split == "validation")
        ]
        for seed in protocol.run["seeds"]:
            directory = root / ARTIFACT / "models/video_pooled" / fold / f"seed_{seed}"
            result, record = read(directory / "result.json"), read(directory / "run.json")
            if (
                result["fold_id"] != fold
                or result["seed"] != seed
                or record["participant_fold"] != fold
                or record["seed"] != seed
                or record["task_config_hash"] != protocol.task_config_hash
            ):
                raise RuntimeError(f"run identity mismatch: {directory}")
            metrics = read(directory / "metrics.json")
            if not metrics["diagnostics"]["checkpoint_restore_exact"]:
                raise RuntimeError("checkpoint restoration failed")
            for artifact in record["reproducibility"]["artifacts"]["files"]:
                path = root / artifact["path"]
                if (
                    path.stat().st_size != artifact["bytes"]
                    or sha256_file(path) != artifact["sha256"]
                ):
                    raise RuntimeError(f"run artifact integrity failed: {path}")
                tracked_outputs += 1
            if record["reproducibility"]["configuration"]["canonical_hash"] != protocol.config_hash:
                raise RuntimeError("run configuration differs from frozen protocol")
            snapshots.add(record["reproducibility"]["source"]["snapshot_hash"])
            scored = _score(pq.read_table(directory / "validation_raw.parquet"))
            if not np.isfinite(scored[[m + "_independent" for m in METRICS]]).all().all():
                raise RuntimeError(f"non-finite prediction metrics: {directory}")
            joined = scored.merge(
                expected[["sample_id", "target_force_N"]],
                on="sample_id",
                suffixes=("", "_manifest"),
                validate="one_to_one",
            )
            if (
                len(joined) != len(scored)
                or set(scored.sample_id) != set(expected.sample_id)
                or set(scored.participant) != {split["validation_participant"]}
                or set(scored.split) != {"validation"}
                or set(scored.fold_id) != {fold}
                or not np.all(scored.history_end_frame == scored.cutoff_frame)
                or not np.all(scored.history_start_frame == scored.cutoff_frame - 15)
                or not np.all(scored.target_start_frame == scored.cutoff_frame + 1)
                or not np.all(scored.target_end_frame == scored.cutoff_frame + 9)
                or np.max(np.abs(joined.target_force_N - joined.target_force_N_manifest)) > 1e-5
            ):
                raise RuntimeError(f"prediction identity mismatch: {directory}")
            for key, independent in [
                ("crps", "crps"),
                ("absolute_error", "mae"),
                ("nll", "nll"),
                ("negative_mass", "negative_mass"),
            ]:
                error = float(np.max(np.abs(scored[key] - scored[independent + "_independent"])))
                errors[key] = max(errors[key], error)
                if error > 2e-8:
                    raise RuntimeError(f"stored metric mismatch: {key}")
            checkpoint = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
            head = VideoPooledGaussian(768, (256, 128), dropout=0.1, minimum_scale=0.001)
            head.load_state_dict(checkpoint["model_state_dict"], strict=True)
            if not all(bool(torch.isfinite(x).all()) for x in head.state_dict().values()):
                raise RuntimeError("non-finite head checkpoint")
            calibration = read(directory / "calibration.json")
            if calibration["method"] != "none" or calibration["applied"]:
                raise RuntimeError("unexpected calibration")
            identity.update(zip(scored.participant, scored.sequence, scored.cutoff_frame))
            run_rows.append(
                {
                    "fold_id": fold,
                    "participant": split["validation_participant"],
                    "seed": seed,
                    **_episode_macro(scored),
                    "best_epoch": result["best_epoch"],
                    "epochs_completed": result["epochs_completed"],
                    "stop_reason": result["stop_reason"],
                }
            )
            for key in ["attempted_steps", "optimizer_steps"]:
                training[key] += result[key]
            training["nonfinite_gradient_skips"] += result["skipped_nonfinite_gradient_steps"]
            training["elapsed_seconds_sum"] += result["elapsed_seconds"]
            for key in ["peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes"]:
                training[key] = max(training[key], result[key])
    if len(run_rows) != 21 or len(identity) != 167123 or len(snapshots) != 1:
        raise RuntimeError("incomplete matrix or inconsistent source snapshot")
    runs = pd.DataFrame(run_rows)
    participants = runs.groupby(["fold_id", "participant"], as_index=False)[list(METRICS)].mean()
    summary = {metric: float(participants[metric].mean()) for metric in METRICS}
    summary.update(model=MODEL, sample_support=167123, episode_support=434, participant_support=7)
    comparison_root = root / "artifacts/T1/t1-2-5-consolidation-crps-audit-v1"
    reference = pq.read_table(comparison_root / "publication_reference_task.parquet").to_pandas()
    reference_participants = pq.read_table(
        comparison_root / "participant_metrics_reconstructed.parquet"
    ).to_pandas()
    reference_participants = reference_participants[
        (reference_participants.task_id == "ref_h09_w09")
        & (reference_participants.support == "natural")
        & (reference_participants.load_group == "all")
    ]
    summaries, comparisons = [summary], []
    for name in [
        "gaussian_prior",
        "time_only_gaussian",
        "dinov2_static_rgb_gaussian",
        "vjepa21_video_pooled_gaussian",
    ]:
        selected = reference[reference.model == name]
        if selected.empty:
            raise RuntimeError(f"missing comparator: {name}")
        summaries.append(_reference_summary(selected.iloc[0]))
        values = reference_participants[reference_participants.model == name].rename(
            columns={"participant_id": "participant"}
        )
        comparisons.append(paired(participants, values, name))
    for prefix, name in [
        ("resnet50-static", "resnet50_static_rgb_gaussian"),
        ("r2plus1d18-video", "r2plus1d18_video_gaussian"),
        ("tsm-resnet50-video", "tsm_resnet50_video_gaussian"),
        ("slowfast-r50-video", "slowfast_r50_video_gaussian"),
        ("mvit-v2-s-video", "mvit_v2_s_video_gaussian"),
    ]:
        folder = root / "artifacts/E1" / f"e1-{prefix}-release-v1"
        previous = read(folder / "release_manifest.json")
        summaries.append(
            next(
                v
                for k, v in previous.items()
                if k.endswith("_summary") and isinstance(v, dict) and v.get("model") == name
            )
        )
        comparisons.append(
            paired(
                participants,
                pq.read_table(folder / "participant_metrics.parquet").to_pandas(),
                name,
            )
        )
    for name, frame in [
        ("run_metrics", runs),
        ("participant_metrics", participants),
        ("model_comparison", pd.DataFrame(summaries)),
        ("paired_participant_comparison", pd.DataFrame(comparisons)),
    ]:
        pq.write_table(
            pa.Table.from_pandas(frame, preserve_index=False), release / f"{name}.parquet"
        )
    for name in [
        "real_clip_forward.json",
        "readiness.json",
        "test_results.json",
        "predecessor_release_verification.json",
        "frozen_training_protocol.yaml",
        "full_tests.log",
        "official_model_identity.json",
    ]:
        shutil.copy2(root / ARTIFACT / "engineering" / name, release / name)
    shutil.copy2(
        root / CACHE / "direct_cache_comparison.json", release / "direct_cache_comparison.json"
    )
    before = read(root / ARTIFACT / "engineering/pre_integration_protected_files.json")
    # The package version is an intentional metadata update; completed baseline implementations are protected.
    allowed = {"src/physbelief/__init__.py"}
    changes = [
        p
        for p, v in before.items()
        if p not in allowed and (not (root / p).is_file() or sha256_file(root / p) != v["sha256"])
    ]
    if changes:
        raise RuntimeError(f"protected predecessors changed: {changes}")
    write(
        release / "non_mutation.json",
        {
            "status": "pass",
            "protected_files": len(before),
            "intentional_package_metadata_update": sorted(allowed),
            "unexpected_changes": changes,
        },
    )
    training.update(
        completed_runs=21,
        failed_runs=0,
        source_snapshot=next(iter(snapshots)),
        elapsed_gpu_hours_sum=training["elapsed_seconds_sum"] / 3600,
        best_epoch_min=int(runs.best_epoch.min()),
        best_epoch_median=float(runs.best_epoch.median()),
        best_epoch_max=int(runs.best_epoch.max()),
    )
    write(release / "training_summary.json", training)
    audit = {
        "status": "pass",
        "run_count": 21,
        "unique_cutoffs": len(identity),
        "validation_rows_with_seeds": 501369,
        "identity_failures": 0,
        "calibration_used_in_primary_metrics": False,
        "stored_vs_independent_maximum_errors": errors,
        "run_artifact_hashes_verified": tracked_outputs,
    }
    write(release / "audit.json", audit)
    files = sorted(
        p
        for p in release.iterdir()
        if p.is_file() and p.name not in ["release_manifest.json", "release_files_sha256.csv"]
    )
    with (release / "release_files_sha256.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in files:
            writer.writerow(
                {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    manifest = {
        "release": Path(RELEASE).name,
        "status": "pass",
        "task_id": "ref_h09_w09",
        "support": "natural",
        "scope": "development_cross_validation",
        "videomae_summary": summary,
        "comparisons": comparisons,
        "training": training,
        "audit": audit,
        "config_hash": protocol.config_hash,
        "checksum_table_sha256": sha256_file(release / "release_files_sha256.csv"),
    }
    write(release / "release_manifest.json", manifest)
    return manifest


def verify(root):
    release = root / RELEASE
    manifest = read(release / "release_manifest.json")
    table = release / "release_files_sha256.csv"
    failures = []
    if sha256_file(table) != manifest["checksum_table_sha256"]:
        failures.append("release_files_sha256.csv")
    with table.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        path = release / row["path"]
        if (
            not path.is_file()
            or path.stat().st_size != int(row["bytes"])
            or sha256_file(path) != row["sha256"]
        ):
            failures.append(row["path"])
    return {
        "release": manifest["release"],
        "checked_files": len(rows),
        "failure_count": len(failures),
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "verify"])
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    result = build(root) if args.command == "build" else verify(root)
    print(json.dumps(result, indent=2))
    if result.get("failure_count", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
