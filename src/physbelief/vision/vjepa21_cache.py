"""Build the immutable cutoff-keyed V-JEPA 2.1 clip feature cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image

from physbelief.experiments.provenance import sha256_file
from physbelief.vision.vjepa21 import VJepa21Config, VJepa21VideoEncoder

CACHE_ID = "vjepa21_vitb384_clip16_meanpool_fp32_v1"
TASK_IDS = (
    "ref_h09_w09",
    "h18_w09",
    "h30_w09",
    "h09_w01",
    "h09_w03",
)
PRESERVED_RELEASES = (
    "artifacts/T1/t1-2-1b-nonvisual-v1",
    "artifacts/T1/t1-2-1c-visual-v1",
    "artifacts/T1/t1-2-2a-gmm-v1",
    "artifacts/T1/t1-2-2b-adapted-v1",
    "artifacts/T1/t1-2-3a-dinov3-readiness-v2",
    "artifacts/T1/t1-2-3b-dinov3-forecast-v1",
    "artifacts/T1/t1-2-4a-vjepa21-readiness-v1",
)

FEATURE_SCHEMA = pa.schema(
    [
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("physical_cutoff_id", pa.string()),
        ("frame", pa.int64()),
        ("cutoff_frame", pa.int64()),
        ("history_start_frame", pa.int64()),
        ("history_end_frame", pa.int64()),
        ("history_frame_ids", pa.list_(pa.int64(), 16)),
        ("source_rgb_path", pa.string()),
        ("source_row_groups", pa.list_(pa.int32(), 16)),
        ("source_rows_in_group", pa.list_(pa.int32(), 16)),
        ("source_history_sha256", pa.string()),
        ("feature", pa.list_(pa.float32(), 768)),
    ]
)


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _source_identity(records: list[dict[str, Any]]) -> str:
    payload = [
        {
            "frame": int(row["frame"]),
            "rgb_path": row["rgb_path"],
            "rgb_row_group": int(row["rgb_row_group"]),
            "rgb_row_in_group": int(row["rgb_row_in_group"]),
        }
        for row in records
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _tree_snapshot(root: Path, relative: str, *, content: bool) -> dict[str, Any]:
    rows = []
    base = root / relative
    for path in sorted(item for item in base.rglob("*") if item.is_file()):
        stat = path.stat()
        row = {
            "path": str(path.relative_to(root)),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if content:
            row["sha256"] = sha256_file(path)
        rows.append(row)
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return {
        "file_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "fingerprint": hashlib.sha256(payload).hexdigest(),
    }


def capture_nonmutation_snapshot(project_root: Path, raw_root: Path) -> dict[str, Any]:
    raw_files = {}
    for name in ("MANIFEST_SHA256.csv", "COPY_VALIDATION.json"):
        path = raw_root / name
        raw_files[name] = {
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "sha256": sha256_file(path),
        }
    trees = {
        "stage0": _tree_snapshot(project_root, "01_preprocessed", content=True),
        "benchmark_samples": _tree_snapshot(
            project_root, "02_benchmark_samples", content=True
        ),
        "e1_release": _tree_snapshot(
            project_root, "artifacts/E1/e1-development-v1", content=True
        ),
        "t1_protocol": _tree_snapshot(
            project_root, "artifacts/T1/t1-temporal-protocol-v2", content=True
        ),
        "dinov2_global_cache": _tree_snapshot(
            project_root,
            "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global",
            content=False,
        ),
        "dinov2_prefix_cache": _tree_snapshot(
            project_root,
            "artifacts/E1/e1-5-v1/shared/dinov2_vits14_prefix10_fp32",
            content=False,
        ),
        "dinov3_cache": _tree_snapshot(
            project_root,
            "artifacts/T1/shared/feature_cache/dinov3_vits16_lvd1689m_cls_fp32_v1",
            content=False,
        ),
    }
    releases = {
        relative: _tree_snapshot(project_root, relative, content=True)
        for relative in PRESERVED_RELEASES
    }
    return {"raw": raw_files, "trees": trees, "releases": releases}


def load_config(project_root: Path, device: str) -> VJepa21Config:
    raw = yaml.safe_load(
        (project_root / "configs/features/vjepa21_vitb16_384_video.yaml").read_text()
    )
    encoder = dict(raw["encoder"])
    encoder["device"] = device
    return VJepa21Config.from_mapping(encoder, project_root)


def collect_authorized_cutoffs(project_root: Path) -> list[dict[str, Any]]:
    """Return the task union, rejecting conflicting physical identities."""
    registry: dict[str, dict[str, Any]] = {}
    memberships: dict[str, set[str]] = defaultdict(set)
    manifest_root = project_root / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural"
    columns = [
        "participant_id",
        "sequence_id",
        "physical_cutoff_id",
        "cutoff_frame",
        "history_start_frame",
        "history_end_frame",
    ]
    for task_id in TASK_IDS:
        table = pq.read_table(manifest_root / f"{task_id}.parquet", columns=columns)
        for row in table.to_pylist():
            cutoff_id = str(row["physical_cutoff_id"])
            value = {
                "participant": str(row["participant_id"]),
                "sequence": str(row["sequence_id"]),
                "physical_cutoff_id": cutoff_id,
                "cutoff_frame": int(row["cutoff_frame"]),
                "history_start_frame": int(row["history_start_frame"]),
                "history_end_frame": int(row["history_end_frame"]),
            }
            if value["history_end_frame"] != value["cutoff_frame"]:
                raise RuntimeError("authorized history does not end at physical cutoff")
            if value["history_end_frame"] - value["history_start_frame"] + 1 != 16:
                raise RuntimeError("authorized V-JEPA history is not exactly 16 frames")
            previous = registry.get(cutoff_id)
            if previous is not None and previous != value:
                raise RuntimeError(f"conflicting physical cutoff identity: {cutoff_id}")
            registry[cutoff_id] = value
            memberships[cutoff_id].add(task_id)
    rows = []
    for cutoff_id, row in registry.items():
        rows.append({**row, "task_ids": sorted(memberships[cutoff_id])})
    return sorted(
        rows,
        key=lambda row: (row["participant"], row["sequence"], row["cutoff_frame"]),
    )


def group_cutoffs(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["participant"], row["sequence"])].append(row)
    for values in groups.values():
        values.sort(key=lambda row: row["cutoff_frame"])
    return dict(sorted(groups.items()))


def _decode(payload: bytes) -> np.ndarray:
    with Image.open(BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"))


def _load_source_payloads(raw_root: Path, rgb_relative: str) -> tuple[dict[int, bytes], int]:
    path = raw_root / rgb_relative
    table = pq.read_table(path, columns=["frame", "image"])
    frames = table["frame"].to_pylist()
    images = table["image"].to_pylist()
    payloads: dict[int, bytes] = {}
    total_bytes = 0
    for frame, image in zip(frames, images, strict=True):
        payload = image["bytes"] if image else None
        if not payload:
            raise RuntimeError(f"missing source JPEG payload: {rgb_relative}/{frame}")
        payloads[int(frame)] = payload
        total_bytes += len(payload)
    return payloads, total_bytes


@dataclass
class SequenceTelemetry:
    decode_seconds: float = 0.0
    preprocess_seconds: float = 0.0
    forward_seconds: float = 0.0
    serialization_seconds: float = 0.0
    source_bytes: int = 0
    feature_count: int = 0
    peak_cpu_rss_kib: int = 0
    peak_cuda_allocated_bytes: int = 0
    peak_cuda_reserved_bytes: int = 0


def _frame_records(project_root: Path, participant: str, sequence: str) -> dict[int, dict[str, Any]]:
    path = project_root / "01_preprocessed/frames" / participant / f"{sequence}.parquet"
    return {int(row["frame"]): row for row in pq.read_table(path).to_pylist()}


def _validate_existing_shard(
    path: Path,
    expected: list[dict[str, Any]],
) -> dict[str, Any]:
    table = pq.read_table(path)
    if table.schema != FEATURE_SCHEMA:
        raise RuntimeError(f"existing cache shard schema mismatch: {path}")
    rows = table.to_pylist()
    expected_ids = [row["physical_cutoff_id"] for row in expected]
    actual_ids = [row["physical_cutoff_id"] for row in rows]
    if actual_ids != expected_ids:
        raise RuntimeError(f"existing cache shard cutoff identities mismatch: {path}")
    features = np.asarray(table["feature"].to_pylist(), dtype=np.float32)
    if features.shape != (len(expected), 768) or not np.isfinite(features).all():
        raise RuntimeError(f"existing cache shard has invalid feature values: {path}")
    for actual, source in zip(rows, expected, strict=True):
        if int(actual["cutoff_frame"]) != int(source["cutoff_frame"]):
            raise RuntimeError(f"existing cache shard cutoff frame mismatch: {path}")
        expected_frames = list(
            range(source["history_start_frame"], source["history_end_frame"] + 1)
        )
        if actual["history_frame_ids"] != expected_frames:
            raise RuntimeError(f"existing cache shard history mismatch: {path}")
    return {
        "status": "complete",
        "cached_features": len(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def extract_sequence(
    project_root: Path,
    raw_root: Path,
    cache_root: Path,
    encoder: VJepa21VideoEncoder,
    participant: str,
    sequence: str,
    cutoffs: list[dict[str, Any]],
    *,
    batch_size: int,
    decode_workers: int,
) -> dict[str, Any]:
    shard = cache_root / "features" / participant / f"{sequence}.parquet"
    shard.parent.mkdir(parents=True, exist_ok=True)
    if shard.exists():
        validation = _validate_existing_shard(shard, cutoffs)
        return {
            "participant": participant,
            "sequence": sequence,
            "expected_features": len(cutoffs),
            "cached_features": validation["cached_features"],
            "shard_path": str(shard.relative_to(cache_root)),
            "shard_bytes": validation["bytes"],
            "shard_sha256": validation["sha256"],
            "status": "complete",
            "resumed_existing_shard": True,
            "elapsed_seconds": 0.0,
        }
    started = time.perf_counter()
    frame_map = _frame_records(project_root, participant, sequence)
    histories: list[tuple[dict[str, Any], list[int], list[dict[str, Any]]]] = []
    rgb_paths = set()
    for cutoff in cutoffs:
        frame_ids = list(
            range(cutoff["history_start_frame"], cutoff["history_end_frame"] + 1)
        )
        records = []
        for frame in frame_ids:
            try:
                record = frame_map[frame]
            except KeyError as error:
                raise RuntimeError(
                    f"source history frame missing: {participant}/{sequence}/{frame}"
                ) from error
            if not record["rgb_valid"] or not record["joint_valid"]:
                raise RuntimeError(
                    f"source history frame is unauthorized: {participant}/{sequence}/{frame}"
                )
            records.append(record)
            rgb_paths.add(record["rgb_path"])
        histories.append((cutoff, frame_ids, records))
    if len(rgb_paths) != 1:
        raise RuntimeError(f"sequence resolves to multiple RGB shards: {participant}/{sequence}")
    rgb_path = next(iter(rgb_paths))
    payloads, source_bytes = _load_source_payloads(raw_root, rgb_path)
    telemetry = SequenceTelemetry(source_bytes=source_bytes)
    decoded: OrderedDict[int, np.ndarray] = OrderedDict()
    output_rows: list[dict[str, Any]] = []
    executor = ThreadPoolExecutor(max_workers=decode_workers)
    if encoder.config.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(torch.device(encoder.config.device))
    try:
        for offset in range(0, len(histories), batch_size):
            batch = histories[offset : offset + batch_size]
            needed = []
            for _, frame_ids, _ in batch:
                for frame in frame_ids:
                    if frame not in decoded and frame not in needed:
                        needed.append(frame)
            decode_started = time.perf_counter()
            values = list(executor.map(lambda frame: _decode(payloads[frame]), needed))
            for frame, value in zip(needed, values, strict=True):
                decoded[frame] = value
            telemetry.decode_seconds += time.perf_counter() - decode_started

            clips = [[decoded[frame] for frame in frame_ids] for _, frame_ids, _ in batch]
            preprocess_started = time.perf_counter()
            tensors = torch.stack([encoder.preprocess(clip) for clip in clips])
            telemetry.preprocess_seconds += time.perf_counter() - preprocess_started
            forward_started = time.perf_counter()
            _, features = encoder.encode_preprocessed(tensors)
            telemetry.forward_seconds += time.perf_counter() - forward_started
            features = np.asarray(features, dtype=np.float32)
            if features.shape != (len(batch), 768) or not np.isfinite(features).all():
                raise RuntimeError("V-JEPA cache extraction produced invalid features")
            for index, (cutoff, frame_ids, records) in enumerate(batch):
                output_rows.append(
                    {
                        "participant": participant,
                        "sequence": sequence,
                        "physical_cutoff_id": cutoff["physical_cutoff_id"],
                        "frame": int(cutoff["cutoff_frame"]),
                        "cutoff_frame": int(cutoff["cutoff_frame"]),
                        "history_start_frame": int(cutoff["history_start_frame"]),
                        "history_end_frame": int(cutoff["history_end_frame"]),
                        "history_frame_ids": frame_ids,
                        "source_rgb_path": rgb_path,
                        "source_row_groups": [int(row["rgb_row_group"]) for row in records],
                        "source_rows_in_group": [
                            int(row["rgb_row_in_group"]) for row in records
                        ],
                        "source_history_sha256": _source_identity(records),
                        "feature": features[index].tolist(),
                    }
                )
            next_start = (
                histories[offset + batch_size][1][0]
                if offset + batch_size < len(histories)
                else 10**18
            )
            while decoded and next(iter(decoded)) < next_start - 32:
                decoded.popitem(last=False)
    finally:
        executor.shutdown()
    telemetry.feature_count = len(output_rows)
    telemetry.peak_cpu_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if encoder.config.device.startswith("cuda"):
        device = torch.device(encoder.config.device)
        telemetry.peak_cuda_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
        telemetry.peak_cuda_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
    serialization_started = time.perf_counter()
    table = pa.Table.from_pylist(output_rows, schema=FEATURE_SCHEMA)
    temporary = shard.with_name(f".{shard.name}.tmp.{os.getpid()}")
    pq.write_table(table, temporary, compression="zstd", use_dictionary=False)
    if shard.exists():
        temporary.unlink(missing_ok=True)
        raise FileExistsError(f"cache shard appeared during extraction: {shard}")
    os.replace(temporary, shard)
    telemetry.serialization_seconds = time.perf_counter() - serialization_started
    validation = _validate_existing_shard(shard, cutoffs)
    elapsed = time.perf_counter() - started
    return {
        "participant": participant,
        "sequence": sequence,
        "expected_features": len(cutoffs),
        "cached_features": validation["cached_features"],
        "shard_path": str(shard.relative_to(cache_root)),
        "shard_bytes": validation["bytes"],
        "shard_sha256": validation["sha256"],
        "status": "complete",
        "resumed_existing_shard": False,
        "elapsed_seconds": elapsed,
        "telemetry": telemetry.__dict__,
    }


def run_worker(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    raw_root = Path(args.raw_data_root).resolve()
    cache_root = Path(args.cache_root).resolve()
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    rows = collect_authorized_cutoffs(root)
    groups = group_cutoffs(rows)
    pending = [
        item
        for item in groups.items()
        if not (
            cache_root / "features" / item[0][0] / f"{item[0][1]}.parquet"
        ).is_file()
    ]
    selected = [
        item
        for index, item in enumerate(pending)
        if index % args.num_workers == args.worker_index
    ]
    log_path = cache_root / "logs" / f"worker_{args.worker_index:02d}.jsonl"
    encoder = VJepa21VideoEncoder(load_config(root, args.device))
    _append_jsonl(
        log_path,
        {
            "event": "worker_started",
            "worker_index": args.worker_index,
            "device": args.device,
            "sequences": len(selected),
            "preexisting_shards": len(groups) - len(pending),
            "pending_shards_at_restart": len(pending),
            "batch_size": args.batch_size,
            "torch_threads": args.torch_threads,
            "time": time.time(),
        },
    )
    completed = 0
    failures = []
    for (participant, sequence), cutoffs in selected:
        try:
            result = extract_sequence(
                root,
                raw_root,
                cache_root,
                encoder,
                participant,
                sequence,
                cutoffs,
                batch_size=args.batch_size,
                decode_workers=args.decode_workers,
            )
            completed += 1
            _append_jsonl(log_path, {"event": "sequence_complete", **result})
        except Exception as error:  # noqa: BLE001 - worker boundary must persist failures
            failure = {
                "participant": participant,
                "sequence": sequence,
                "error": f"{type(error).__name__}: {error}",
            }
            failures.append(failure)
            _append_jsonl(log_path, {"event": "sequence_failed", **failure})
            break
    summary = {
        "status": "passed" if not failures and completed == len(selected) else "failed",
        "worker_index": args.worker_index,
        "device": args.device,
        "sequences_assigned": len(selected),
        "sequences_completed": completed,
        "failures": failures,
        "time": time.time(),
    }
    _write_json_atomic(cache_root / "logs" / f"worker_{args.worker_index:02d}.json", summary)
    _append_jsonl(log_path, {"event": "worker_finished", **summary})
    if summary["status"] != "passed":
        raise RuntimeError(f"V-JEPA cache worker failed: {failures}")


def run_profile(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    raw_root = Path(args.raw_data_root).resolve()
    rows = collect_authorized_cutoffs(root)
    participants = ("p_001", "p_008", "p_016")
    chosen = []
    for participant in participants:
        matches = [row for row in rows if row["participant"] == participant]
        participant_groups = group_cutoffs(matches)
        sequence_items = list(participant_groups.items())
        for sequence_index in (0, len(sequence_items) // 2):
            sequence_rows = sequence_items[sequence_index][1]
            midpoint = max(0, len(sequence_rows) // 2 - 4)
            chosen.extend(sequence_rows[midpoint : midpoint + 8])
    grouped = group_cutoffs(chosen)
    encoder = VJepa21VideoEncoder(load_config(root, args.device))
    results = []
    for batch_size in args.batch_sizes:
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(torch.device(args.device))
        started = time.perf_counter()
        decode_seconds = 0.0
        preprocess_seconds = 0.0
        forward_seconds = 0.0
        source_bytes = 0
        clips_processed = 0
        for (participant, sequence), cutoffs in grouped.items():
            frame_map = _frame_records(root, participant, sequence)
            rgb_path = frame_map[int(cutoffs[0]["cutoff_frame"])]["rgb_path"]
            payloads, bytes_read = _load_source_payloads(raw_root, rgb_path)
            source_bytes += bytes_read
            for offset in range(0, len(cutoffs), batch_size):
                batch = cutoffs[offset : offset + batch_size]
                histories = [
                    list(range(row["history_start_frame"], row["history_end_frame"] + 1))
                    for row in batch
                ]
                unique = sorted({frame for history in histories for frame in history})
                decode_started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
                    decoded_values = list(
                        pool.map(
                            lambda frame, source=payloads: _decode(source[frame]),
                            unique,
                        )
                    )
                decoded = dict(zip(unique, decoded_values, strict=True))
                decode_seconds += time.perf_counter() - decode_started
                preprocess_started = time.perf_counter()
                tensors = torch.stack(
                    [encoder.preprocess([decoded[frame] for frame in history]) for history in histories]
                )
                preprocess_seconds += time.perf_counter() - preprocess_started
                forward_started = time.perf_counter()
                _, features = encoder.encode_preprocessed(tensors)
                forward_seconds += time.perf_counter() - forward_started
                if not np.isfinite(features).all():
                    raise RuntimeError("profile produced non-finite features")
                clips_processed += len(batch)
        elapsed = time.perf_counter() - started
        results.append(
            {
                "batch_size": batch_size,
                "clips": clips_processed,
                "elapsed_seconds": elapsed,
                "clips_per_second": clips_processed / elapsed,
                "decode_seconds": decode_seconds,
                "preprocess_seconds": preprocess_seconds,
                "forward_seconds": forward_seconds,
                "source_bytes_read": source_bytes,
                "disk_read_mib_per_second": source_bytes / (1024**2) / elapsed,
                "peak_cpu_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "peak_cuda_allocated_bytes": int(
                    torch.cuda.max_memory_allocated(torch.device(args.device))
                )
                if args.device.startswith("cuda")
                else 0,
                "peak_cuda_reserved_bytes": int(
                    torch.cuda.max_memory_reserved(torch.device(args.device))
                )
                if args.device.startswith("cuda")
                else 0,
            }
        )
    valid = [
        row
        for row in results
        if row["peak_cuda_reserved_bytes"] < int(0.75 * torch.cuda.get_device_properties(args.device).total_memory)
    ]
    selected = max(valid, key=lambda row: row["clips_per_second"])
    estimate = len(rows) / selected["clips_per_second"]
    output = {
        "status": "passed",
        "representative_participants": list(participants),
        "representative_clips": len(chosen),
        "results": results,
        "selected_batch_size": selected["batch_size"],
        "selection_rule": "highest measured throughput below 75% reserved GPU memory",
        "single_worker_estimated_seconds": estimate,
        "seven_worker_estimated_seconds": estimate / 7,
        "unique_cutoffs_from_manifests": len(rows),
        "device": args.device,
    }
    _write_json_atomic(Path(args.output).resolve(), output)
    print(json.dumps(output, indent=2, sort_keys=True))


def finalize_cache(project_root: Path, cache_root: Path, profile_path: Path) -> dict[str, Any]:
    rows = collect_authorized_cutoffs(project_root)
    groups = group_cutoffs(rows)
    inventory = []
    index_rows = []
    total_bytes = 0
    for (participant, sequence), cutoffs in groups.items():
        shard = cache_root / "features" / participant / f"{sequence}.parquet"
        if not shard.is_file():
            raise RuntimeError(f"missing cache shard: {shard}")
        validation = _validate_existing_shard(shard, cutoffs)
        table = pq.read_table(
            shard,
            columns=["physical_cutoff_id", "cutoff_frame", "source_history_sha256"],
        )
        for row_index, value in enumerate(table.to_pylist()):
            index_rows.append(
                {
                    "participant": participant,
                    "sequence": sequence,
                    "physical_cutoff_id": value["physical_cutoff_id"],
                    "cutoff_frame": int(value["cutoff_frame"]),
                    "source_history_sha256": value["source_history_sha256"],
                    "shard_path": str(shard.relative_to(cache_root)),
                    "row_index": row_index,
                }
            )
        total_bytes += validation["bytes"]
        inventory.append(
            {
                "participant": participant,
                "sequence": sequence,
                "expected_features": len(cutoffs),
                "cached_features": validation["cached_features"],
                "shard_path": str(shard.relative_to(cache_root)),
                "shard_bytes": validation["bytes"],
                "shard_sha256": validation["sha256"],
                "status": "complete",
            }
        )
    identities = [row["physical_cutoff_id"] for row in index_rows]
    if len(identities) != len(set(identities)) or len(identities) != len(rows):
        raise RuntimeError("final cache has missing or duplicate physical cutoff identities")
    inventory_path = cache_root / "shard_inventory.parquet"
    index_path = cache_root / "cutoff_index.parquet"
    pq.write_table(pa.Table.from_pylist(inventory), inventory_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(index_rows), index_path, compression="zstd")
    config_path = project_root / "configs/features/vjepa21_vitb16_384_video.yaml"
    config = load_config(project_root, "cuda:0")
    profile = json.loads(profile_path.read_text())
    log_files = sorted((cache_root / "logs").glob("worker_*.jsonl"))
    worker_summaries = sorted((cache_root / "logs").glob("worker_*.json"))
    failures = []
    events = 0
    started_times = []
    finished_times = []
    for path in log_files:
        for line in path.read_text().splitlines():
            event = json.loads(line)
            events += 1
            if event["event"] == "worker_started":
                started_times.append(float(event["time"]))
            elif event["event"] == "worker_finished":
                finished_times.append(float(event["time"]))
            elif event["event"] == "sequence_failed":
                failures.append(event)
    if not worker_summaries or any(
        json.loads(path.read_text())["status"] != "passed" for path in worker_summaries
    ):
        raise RuntimeError("worker completion summaries are missing or failed")
    extraction_wall_seconds = max(finished_times) - min(started_times)
    metadata = {
        "cache_version": "physbelief-cutoff-video-feature-cache-v1",
        "cache_id": CACHE_ID,
        "status": "complete",
        "feature_dtype": "float32",
        "feature_dimension": 768,
        "clip_frames": 16,
        "sampling_stride": 1,
        "temporal_order": "chronological",
        "pooling": "mean over all 4608 official spatiotemporal tokens",
        "unique_physical_cutoffs": len(index_rows),
        "sequence_shards": len(inventory),
        "participant_count": len({row["participant"] for row in inventory}),
        "feature_shard_bytes": total_bytes,
        "selected_batch_size": profile["selected_batch_size"],
        "extraction_wall_seconds": extraction_wall_seconds,
        "extraction_clips_per_second": len(index_rows) / extraction_wall_seconds,
        "failed_extractions": len(failures),
        "worker_count": len(worker_summaries),
        "encoder": {
            "repository": config.source_repository,
            "revision": config.source_revision,
            "constructor": "src.hub.backbones.vjepa2_1_vit_base_384",
            "checkpoint_path": str(config.weights_path.relative_to(project_root)),
            "checkpoint_sha256": config.weights_sha256,
            "parameters": 86_833_152,
            "frozen": True,
            "eval_mode": True,
            "autocast_dtype": config.autocast_dtype,
        },
        "configuration": {
            "path": str(config_path.relative_to(project_root)),
            "sha256": sha256_file(config_path),
        },
        "manifests": {
            task_id: sha256_file(
                project_root
                / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural"
                / f"{task_id}.parquet"
            )
            for task_id in TASK_IDS
        },
        "inventory": {
            "path": inventory_path.name,
            "sha256": sha256_file(inventory_path),
        },
        "index": {"path": index_path.name, "sha256": sha256_file(index_path)},
        "log_events": events,
        "resume_semantics": "existing shards are independently validated and skipped; invalid shards fail",
    }
    _write_json_atomic(cache_root / "cache_metadata.json", metadata)
    return metadata


def run_build(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    cache_root = Path(args.cache_root).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(args.profile).read_text())
    batch_size = int(args.batch_size or profile["selected_batch_size"])
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one extraction device is required")
    command_base = [
        sys.executable,
        "-m",
        "physbelief.vision.vjepa21_cache",
        "worker",
        "--project-root",
        str(root),
        "--raw-data-root",
        str(Path(args.raw_data_root).resolve()),
        "--cache-root",
        str(cache_root),
        "--num-workers",
        str(len(devices)),
        "--batch-size",
        str(batch_size),
        "--decode-workers",
        str(args.decode_workers),
        "--torch-threads",
        str(args.torch_threads),
    ]
    processes = []
    for index, device in enumerate(devices):
        command = command_base + ["--worker-index", str(index), "--device", device]
        log = (cache_root / "logs" / f"launcher_{index:02d}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a", encoding="utf-8")
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
        processes.append((process, handle, command))
    failures = []
    for process, handle, command in processes:
        code = process.wait()
        handle.close()
        if code != 0:
            failures.append({"returncode": code, "command": command})
    if failures:
        raise RuntimeError(f"V-JEPA extraction workers failed: {failures}")
    metadata = finalize_cache(root, cache_root, Path(args.profile).resolve())
    print(json.dumps(metadata, indent=2, sort_keys=True))


def run_snapshot(args: argparse.Namespace) -> None:
    snapshot = capture_nonmutation_snapshot(
        Path(args.project_root).resolve(), Path(args.raw_data_root).resolve()
    )
    _write_json_atomic(Path(args.output).resolve(), snapshot)
    print(json.dumps(snapshot, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    profile = subparsers.add_parser("profile")
    profile.add_argument("--project-root", default=".")
    profile.add_argument("--raw-data-root", default="../Phy-data")
    profile.add_argument("--device", default="cuda:0")
    profile.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    profile.add_argument("--decode-workers", type=int, default=4)
    profile.add_argument("--output", required=True)
    worker = subparsers.add_parser("worker")
    worker.add_argument("--project-root", default=".")
    worker.add_argument("--raw-data-root", default="../Phy-data")
    worker.add_argument("--cache-root", required=True)
    worker.add_argument("--device", required=True)
    worker.add_argument("--worker-index", type=int, required=True)
    worker.add_argument("--num-workers", type=int, required=True)
    worker.add_argument("--batch-size", type=int, required=True)
    worker.add_argument("--decode-workers", type=int, default=4)
    worker.add_argument("--torch-threads", type=int, default=32)
    build = subparsers.add_parser("build")
    build.add_argument("--project-root", default=".")
    build.add_argument("--raw-data-root", default="../Phy-data")
    build.add_argument("--cache-root", required=True)
    build.add_argument("--profile", required=True)
    build.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6")
    build.add_argument("--batch-size", type=int)
    build.add_argument("--decode-workers", type=int, default=4)
    build.add_argument("--torch-threads", type=int, default=32)
    snapshot = subparsers.add_parser("snapshot")
    snapshot.add_argument("--project-root", default=".")
    snapshot.add_argument("--raw-data-root", default="../Phy-data")
    snapshot.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "profile":
        run_profile(args)
    elif args.command == "worker":
        run_worker(args)
    elif args.command == "build":
        run_build(args)
    elif args.command == "snapshot":
        run_snapshot(args)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
