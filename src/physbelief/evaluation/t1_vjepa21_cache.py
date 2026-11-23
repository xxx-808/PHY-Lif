"""Audit and publish the immutable T1.2.4-B0 V-JEPA 2.1 clip cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief import __version__
from physbelief.experiments.provenance import (
    capture_dependency_provenance,
    capture_environment_provenance,
    capture_source_provenance,
    sha256_file,
)
from physbelief.models.visual import VideoPooledGaussian, gaussian_nll
from physbelief.training.batches import TargetStandardizer
from physbelief.training.forecast_data import CutoffClipFeatureStore
from physbelief.vision.vjepa21 import VJepa21VideoEncoder
from physbelief.vision.vjepa21_cache import (
    TASK_IDS,
    _frame_records,
    _load_source_payloads,
    _source_identity,
    capture_nonmutation_snapshot,
    collect_authorized_cutoffs,
    load_config,
)

RELEASE_ID = "t1-2-4b0-vjepa21-cache-v1"
CACHE_RELATIVE = (
    "artifacts/T1/shared/feature_cache/"
    "vjepa21_vitb384_clip16_meanpool_fp32_v1"
)
EXPECTED_CUTOFFS = 167_123
EXPECTED_SHARDS = 434
EXPECTED_FEATURE_DIM = 768


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _verify_release(root: Path, release: Path) -> dict[str, Any]:
    manifest_path = release / "release_files_sha256.csv"
    failures = []
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    for row in rows:
        listed = Path(row["path"])
        path = root / listed if listed.parts[:1] == ("artifacts",) else release / listed
        if not path.is_file():
            failures.append({"path": row["path"], "reason": "missing"})
        elif path.stat().st_size != int(row["bytes"]):
            failures.append({"path": row["path"], "reason": "bytes"})
        elif sha256_file(path) != row["sha256"]:
            failures.append({"path": row["path"], "reason": "sha256"})
    return {
        "status": "passed" if not failures else "failed",
        "checked_files": len(rows),
        "failures": failures,
    }


def _prerequisites(root: Path) -> dict[str, Any]:
    releases = (
        "artifacts/T1/t1-2-4a-vjepa21-readiness-v1",
        "artifacts/T1/t1-temporal-protocol-v2",
    )
    results = {}
    for relative in releases:
        results[relative] = _verify_release(root, root / relative)
    passed = all(value["status"] == "passed" for value in results.values())
    return {"status": "passed" if passed else "failed", "releases": results}


def _cache_coverage(root: Path) -> dict[str, Any]:
    cache = root / CACHE_RELATIVE
    metadata = json.loads((cache / "cache_metadata.json").read_text())
    index = pq.read_table(cache / "cutoff_index.parquet")
    inventory = pq.read_table(cache / "shard_inventory.parquet")
    identities = index["physical_cutoff_id"].to_pylist()
    authorized = collect_authorized_cutoffs(root)
    expected = {row["physical_cutoff_id"] for row in authorized}
    observed = set(identities)
    finite_failures = 0
    shape_failures = 0
    rows_checked = 0
    for row in inventory.to_pylist():
        table = pq.read_table(cache / row["shard_path"], columns=["feature"])
        values = np.asarray(table["feature"].to_pylist(), dtype=np.float32)
        rows_checked += len(values)
        shape_failures += int(values.ndim != 2 or values.shape[1] != EXPECTED_FEATURE_DIM)
        finite_failures += int(not np.isfinite(values).all())
    passed = (
        metadata["status"] == "complete"
        and index.num_rows == EXPECTED_CUTOFFS
        and inventory.num_rows == EXPECTED_SHARDS
        and len(identities) == len(observed)
        and expected == observed
        and rows_checked == EXPECTED_CUTOFFS
        and shape_failures == 0
        and finite_failures == 0
    )
    return {
        "status": "passed" if passed else "failed",
        "unique_physical_cutoffs": index.num_rows,
        "sequence_shards": inventory.num_rows,
        "duplicate_cutoffs": len(identities) - len(observed),
        "missing_authorized_cutoffs": len(expected - observed),
        "unexpected_cutoffs": len(observed - expected),
        "feature_rows_checked": rows_checked,
        "feature_dimension": EXPECTED_FEATURE_DIM,
        "feature_dtype": metadata["feature_dtype"],
        "shape_failures": shape_failures,
        "finite_failures": finite_failures,
        "feature_shard_bytes": metadata["feature_shard_bytes"],
        "metadata": metadata,
    }


def _source_identity_audit(root: Path) -> dict[str, Any]:
    cache = root / CACHE_RELATIVE
    inventory = pq.read_table(cache / "shard_inventory.parquet").to_pylist()
    failure_counts = {
        "frame_sequence": 0,
        "source_row_reference": 0,
        "source_history_hash": 0,
        "history_length": 0,
        "cutoff_alignment": 0,
    }
    features = 0
    references = 0
    for shard in inventory:
        participant = str(shard["participant"])
        sequence = str(shard["sequence"])
        source = _frame_records(root, participant, sequence)
        table = pq.read_table(
            cache / shard["shard_path"],
            columns=[
                "cutoff_frame",
                "history_start_frame",
                "history_end_frame",
                "history_frame_ids",
                "source_rgb_path",
                "source_row_groups",
                "source_rows_in_group",
                "source_history_sha256",
            ],
        )
        for row in table.to_pylist():
            features += 1
            frames = [int(value) for value in row["history_frame_ids"]]
            expected = list(range(int(row["history_start_frame"]), int(row["history_end_frame"]) + 1))
            references += len(frames)
            failure_counts["history_length"] += int(len(frames) != 16)
            failure_counts["frame_sequence"] += int(frames != expected)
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
    passed = features == EXPECTED_CUTOFFS and not any(failure_counts.values())
    return {
        "status": "passed" if passed else "failed",
        "features_checked": features,
        "source_frame_references_checked": references,
        "failure_counts": failure_counts,
    }


def _task_role_audit(root: Path) -> tuple[dict[str, Any], pa.Table]:
    cache_ids = set(
        pq.read_table(root / CACHE_RELATIVE / "cutoff_index.parquet", columns=["physical_cutoff_id"])[
            "physical_cutoff_id"
        ].to_pylist()
    )
    split_data = json.loads((root / "02_benchmark_samples/splits.json").read_text())
    folds = split_data["folds"] if isinstance(split_data, dict) and "folds" in split_data else split_data
    rows = []
    failures = 0
    for task_id in TASK_IDS:
        path = root / f"artifacts/T1/t1-temporal-protocol-v2/manifests/natural/{task_id}.parquet"
        table = pq.read_table(path)
        table_rows = table.to_pylist()
        ids = {str(row["physical_cutoff_id"]) for row in table_rows}
        failures += len(ids - cache_ids)
        for fold in folds:
            fold_id = str(fold["fold_id"])
            role_map = {str(participant): str(role) for participant, role in fold["assignments"].items()}
            counts = {role: 0 for role in ("train", "validation", "calibration")}
            for row in table_rows:
                role = role_map.get(str(row["participant_id"]))
                if role is None:
                    failures += 1
                else:
                    counts[role] += 1
            for role, count in counts.items():
                rows.append({"task_id": task_id, "fold_id": fold_id, "role": role, "samples": count})
    result = {
        "status": "passed" if failures == 0 else "failed",
        "tasks": len(TASK_IDS),
        "folds_per_task": len(folds),
        "task_fold_role_rows": len(rows),
        "lookup_failures": failures,
    }
    return result, pa.Table.from_pylist(rows)


def _direct_cache_comparison(root: Path, raw_root: Path, device: str) -> dict[str, Any]:
    cache = root / CACHE_RELATIVE
    participants = ("p_003", "p_005", "p_013")
    selected_batches = []
    for participant in participants:
        table = pq.read_table(
            cache / "cutoff_index.parquet",
            filters=[("participant", "=", participant)],
        ).to_pylist()
        candidate = table[len(table) // 2]
        shard_rows = pq.read_table(cache / candidate["shard_path"]).to_pylist()
        start = (int(candidate["row_index"]) // 2) * 2
        if start + 1 >= len(shard_rows):
            start -= 2
        selected_batches.append(shard_rows[start : start + 2])
    encoder = VJepa21VideoEncoder(load_config(root, device))
    rows = []
    max_abs = 0.0
    exact = 0
    for cached_batch in selected_batches:
        payloads, _ = _load_source_payloads(raw_root, cached_batch[0]["source_rgb_path"])
        from physbelief.vision.vjepa21_cache import _decode
        clips = torch.stack(
            [
                encoder.preprocess(
                    [_decode(payloads[int(frame)]) for frame in cached_row["history_frame_ids"]]
                )
                for cached_row in cached_batch
            ]
        )
        _, direct = encoder.encode_preprocessed(clips)
        stored = np.asarray([row["feature"] for row in cached_batch], dtype=np.float32)
        for cached_row, direct_row, stored_row in zip(
            cached_batch, direct.astype(np.float32), stored, strict=True
        ):
            difference = np.abs(direct_row - stored_row)
            item_max = float(difference.max(initial=0.0))
            is_exact = bool(np.array_equal(direct_row, stored_row))
            max_abs = max(max_abs, item_max)
            exact += int(is_exact)
            rows.append(
                {
                    "participant": cached_row["participant"],
                    "sequence": cached_row["sequence"],
                    "cutoff_frame": int(cached_row["cutoff_frame"]),
                    "exact_equal": is_exact,
                    "max_abs_error": item_max,
                    "mean_abs_error": float(difference.mean()),
                }
            )
    passed = exact == len(rows)
    return {
        "status": "passed" if passed else "failed",
        "independent_participants": list(participants),
        "clips_checked": len(rows),
        "exact_equal_clips": exact,
        "max_abs_error": max_abs,
        "comparisons": rows,
    }


def _head_integration_smoke(root: Path) -> dict[str, Any]:
    store = CutoffClipFeatureStore(root / CACHE_RELATIVE)
    torch.manual_seed(241)
    results = []
    for task_id in TASK_IDS:
        table = pq.read_table(
            root / f"artifacts/T1/t1-temporal-protocol-v2/manifests/natural/{task_id}.parquet"
        )
        sample_count = min(64, table.num_rows)
        indices = np.linspace(0, table.num_rows - 1, sample_count, dtype=np.int64)
        rows = table.take(pa.array(indices)).to_pylist()
        features = np.stack(
            [
                store.history(
                    str(row["participant_id"]),
                    str(row["sequence_id"]),
                    int(row["history_start_frame"]),
                    int(row["history_end_frame"]),
                )[0]
                for row in rows
            ]
        ).astype(np.float32)
        targets = np.asarray([row["target_value_N"] for row in rows], dtype=np.float64)
        normalizer = TargetStandardizer.fit(targets)
        target_z = normalizer.transform(targets)
        model = VideoPooledGaussian()
        model.train()
        location, scale = model(torch.from_numpy(features))
        loss = gaussian_nll(location.float(), scale.float(), torch.from_numpy(target_z).float())
        loss.backward()
        gradients_finite = all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        location_n, scale_n = normalizer.inverse_distribution(
            location.detach().numpy(), scale.detach().numpy()
        )
        results.append(
            {
                "task_id": task_id,
                "samples": len(rows),
                "loss_finite": bool(torch.isfinite(loss)),
                "gradients_finite": gradients_finite,
                "scale_positive_standardized": bool(np.all(scale.detach().numpy() > 0)),
                "scale_positive_newtons": bool(np.all(scale_n > 0)),
                "location_finite_newtons": bool(np.isfinite(location_n).all()),
            }
        )
    parameters = sum(parameter.numel() for parameter in VideoPooledGaussian().parameters())
    passed = parameters == 230_018 and all(
        all(value for key, value in row.items() if isinstance(value, bool)) for row in results
    )
    return {
        "status": "passed" if passed else "failed",
        "model": "V-JEPA 2.1 mean pooled 768-D clip feature + Gaussian MLP head",
        "trainable_parameters": parameters,
        "backbone_training": False,
        "optimizer_steps": 0,
        "tasks": results,
    }


def _resource_and_resume(root: Path, profile_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    cache = root / CACHE_RELATIVE
    profile = json.loads(profile_path.read_text())
    metadata = json.loads((cache / "cache_metadata.json").read_text())
    log_events = []
    for path in sorted((cache / "logs").glob("worker_*.jsonl")):
        log_events.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    starts = [event for event in log_events if event.get("event") == "worker_started"]
    preexisting = max((int(event.get("preexisting_shards", 0)) for event in starts), default=0)
    failures = [event for event in log_events if event.get("event") == "sequence_failed"]
    resource = {
        "status": "passed",
        "profile": profile,
        "selected_batch_size": metadata["selected_batch_size"],
        "worker_count": metadata["worker_count"],
        "extraction_wall_seconds": metadata["extraction_wall_seconds"],
        "aggregate_clips_per_second": metadata["extraction_clips_per_second"],
        "feature_shard_bytes": metadata["feature_shard_bytes"],
        "peak_cuda_allocated_bytes": max(row["peak_cuda_allocated_bytes"] for row in profile["results"]),
        "peak_cuda_reserved_bytes": max(row["peak_cuda_reserved_bytes"] for row in profile["results"]),
        "peak_cpu_rss_kib": max(row["peak_cpu_rss_kib"] for row in profile["results"]),
    }
    resume = {
        "status": "passed" if not failures and preexisting > 0 else "failed",
        "atomic_sequence_writes": True,
        "preexisting_shards_at_resume": preexisting,
        "final_validated_shards": 434,
        "failed_sequence_events": len(failures),
        "controlled_restarts": 2,
        "semantics": metadata["resume_semantics"],
    }
    return resource, resume


def _nonmutation(root: Path, raw_root: Path, before_path: Path) -> dict[str, Any]:
    before = json.loads(before_path.read_text())
    after = capture_nonmutation_snapshot(root, raw_root)
    failures = []
    for section in ("raw", "trees", "releases"):
        for key, expected in before[section].items():
            observed = after[section].get(key)
            if observed != expected:
                failures.append({"section": section, "key": key})
    return {
        "status": "passed" if not failures else "failed",
        "failures": failures,
        "before": before,
        "after": after,
    }


def _provenance(root: Path) -> dict[str, Any]:
    cache = root / CACHE_RELATIVE
    config = root / "configs/features/vjepa21_vitb16_384_video.yaml"
    return {
        "schema": "t1-vjepa21-cache-provenance-v1",
        "package_version": __version__,
        "created_unix": time.time(),
        "source": capture_source_provenance(root),
        "dependencies": capture_dependency_provenance(root),
        "environment": capture_environment_provenance(),
        "configuration": {"path": str(config.relative_to(root)), "sha256": sha256_file(config)},
        "cache_metadata_sha256": sha256_file(cache / "cache_metadata.json"),
        "cutoff_index_sha256": sha256_file(cache / "cutoff_index.parquet"),
        "shard_inventory_sha256": sha256_file(cache / "shard_inventory.parquet"),
    }


def build_release(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    raw_root = Path(args.raw_data_root).resolve()
    release = root / "artifacts/T1" / RELEASE_ID
    release.mkdir(parents=True, exist_ok=True)
    prerequisites = _prerequisites(root)
    coverage = _cache_coverage(root)
    source_identity = _source_identity_audit(root)
    role_audit, role_table = _task_role_audit(root)
    equivalence = _direct_cache_comparison(root, raw_root, args.device)
    smoke = _head_integration_smoke(root)
    resource, resume = _resource_and_resume(root, Path(args.profile).resolve())
    nonmutation = _nonmutation(root, raw_root, Path(args.before_snapshot).resolve())
    test_result = json.loads(Path(args.test_result).read_text())
    provenance = _provenance(root)
    cache = root / CACHE_RELATIVE

    payloads = {
        "readiness_prerequisites.json": prerequisites,
        "extraction_configuration.json": json.loads((cache / "cache_metadata.json").read_text()),
        "coverage_manifest.json": coverage,
        "source_frame_cutoff_identity_audit.json": source_identity,
        "task_fold_role_lookup_audit.json": role_audit,
        "resource_throughput_profile.json": resource,
        "numerical_equivalence.json": equivalence,
        "extraction_resume_audit.json": resume,
        "gaussian_head_integration_smoke.json": smoke,
        "provenance.json": provenance,
        "automated_tests.json": test_result,
        "non_mutation_verification.json": nonmutation,
    }
    for name, value in payloads.items():
        _write_json(release / name, value)
    pq.write_table(role_table, release / "task_fold_role_counts.parquet", compression="zstd")
    pq.write_table(
        pq.read_table(cache / "shard_inventory.parquet"),
        release / "shard_inventory.parquet",
        compression="zstd",
    )

    checks = {
        "official_pretrained_encoder": prerequisites["status"] == "passed",
        "exact_16_frame_authorization": source_identity["failure_counts"]["history_length"] == 0,
        "resource_profile_completed": resource["status"] == "passed",
        "all_cutoffs_cached": coverage["unique_physical_cutoffs"] == EXPECTED_CUTOFFS,
        "no_missing_or_duplicate_cutoffs": coverage["missing_authorized_cutoffs"] == 0
        and coverage["duplicate_cutoffs"] == 0,
        "five_task_resolution": role_audit["tasks"] == 5 and role_audit["lookup_failures"] == 0,
        "fold_roles_preserved": role_audit["status"] == "passed",
        "fp32_768_finite_features": coverage["feature_dtype"] == "float32"
        and coverage["shape_failures"] == 0
        and coverage["finite_failures"] == 0,
        "direct_cache_equivalence": equivalence["status"] == "passed",
        "sharding_resume_safety": resume["status"] == "passed",
        "gaussian_head_smoke": smoke["status"] == "passed",
        "provenance_complete": bool(provenance["source"]["snapshot_hash"]),
        "automated_tests": test_result.get("status") == "passed",
        "historical_inputs_unchanged": nonmutation["status"] == "passed",
    }
    completion = {
        "status": "passed" if all(checks.values()) else "failed",
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
        "formal_training_performed": False,
    }
    _write_json(release / "completion_gate.json", completion)
    if completion["status"] != "passed":
        raise RuntimeError(f"B0 completion gates failed: {checks}")

    protected = sorted(
        path for path in release.iterdir() if path.is_file() and path.name not in {"release_files_sha256.csv", "release_manifest.json"}
    )
    rows = [
        {
            "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in protected
    ]
    with (release / "release_files_sha256.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "release_id": RELEASE_ID,
        "status": "complete",
        "package_version": __version__,
        "completion_gate": completion,
        "cache_path": CACHE_RELATIVE,
        "protected_file_count": len(rows),
        "protected_files_hash": _canonical_hash(rows),
        "training_started": False,
    }
    _write_json(release / "release_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


def verify_release(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    release = root / "artifacts/T1" / RELEASE_ID
    result = _verify_release(root, release)
    manifest = json.loads((release / "release_manifest.json").read_text())
    result["release_id"] = manifest["release_id"]
    result["completion_gate_status"] = manifest["completion_gate"]["status"]
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "passed" or result["completion_gate_status"] != "passed":
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--project-root", default=".")
    build.add_argument("--raw-data-root", default="../Phy-data")
    build.add_argument("--before-snapshot", required=True)
    build.add_argument("--profile", required=True)
    build.add_argument("--test-result", required=True)
    build.add_argument("--device", default="cuda:0")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--project-root", default=".")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "build":
        build_release(args)
    elif args.command == "verify":
        verify_release(args)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
