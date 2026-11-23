"""Build the immutable cutoff-keyed SlowFast R50 clip feature cache."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from physbelief.experiments.provenance import sha256_file
from physbelief.vision.slowfast_r50 import SlowFastR50Config, SlowFastR50VideoEncoder
from physbelief.vision.vjepa21_cache import (
    _decode,
    _frame_records,
    _load_source_payloads,
    _source_identity,
)

CACHE_ID = "slowfast_r50_k400_fast16_slow4_gap_fp32_v1"
FEATURE_DIM = 2304
EXPECTED_CUTOFFS = 167_123
EXPECTED_SHARDS = 434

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
        ("feature", pa.list_(pa.float32(), FEATURE_DIM)),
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
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()


def load_config(project_root: Path, device: str) -> SlowFastR50Config:
    raw = yaml.safe_load(
        (project_root / "configs/features/slowfast_r50_kinetics400_video.yaml").read_text()
    )
    encoder = dict(raw["encoder"])
    encoder["device"] = device
    return SlowFastR50Config.from_mapping(encoder, project_root)


def collect_authorized_cutoffs(project_root: Path) -> list[dict[str, Any]]:
    path = (
        project_root
        / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural/ref_h09_w09.parquet"
    )
    table = pq.read_table(
        path,
        columns=[
            "participant_id",
            "sequence_id",
            "physical_cutoff_id",
            "cutoff_frame",
            "history_start_frame",
            "history_end_frame",
        ],
    )
    rows = []
    seen = set()
    for source in table.to_pylist():
        cutoff_id = str(source["physical_cutoff_id"])
        if cutoff_id in seen:
            raise RuntimeError(f"duplicate physical cutoff identity: {cutoff_id}")
        seen.add(cutoff_id)
        row = {
            "participant": str(source["participant_id"]),
            "sequence": str(source["sequence_id"]),
            "physical_cutoff_id": cutoff_id,
            "cutoff_frame": int(source["cutoff_frame"]),
            "history_start_frame": int(source["history_start_frame"]),
            "history_end_frame": int(source["history_end_frame"]),
        }
        if row["history_end_frame"] != row["cutoff_frame"]:
            raise RuntimeError("authorized history does not end at cutoff")
        if row["history_end_frame"] - row["history_start_frame"] + 1 != 16:
            raise RuntimeError("authorized history is not exactly 16 frames")
        rows.append(row)
    if len(rows) != EXPECTED_CUTOFFS:
        raise RuntimeError(f"unexpected reference support size: {len(rows)}")
    return sorted(rows, key=lambda row: (row["participant"], row["sequence"], row["cutoff_frame"]))


def group_cutoffs(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["participant"], row["sequence"])].append(row)
    for values in groups.values():
        values.sort(key=lambda row: row["cutoff_frame"])
    if len(groups) != EXPECTED_SHARDS:
        raise RuntimeError(f"unexpected sequence count: {len(groups)}")
    return dict(sorted(groups.items()))


def _validate_shard(path: Path, expected: list[dict[str, Any]]) -> dict[str, Any]:
    table = pq.read_table(path)
    if table.schema != FEATURE_SCHEMA:
        raise RuntimeError(f"cache shard schema mismatch: {path}")
    rows = table.to_pylist()
    if [row["physical_cutoff_id"] for row in rows] != [
        row["physical_cutoff_id"] for row in expected
    ]:
        raise RuntimeError(f"cache shard identity mismatch: {path}")
    features = np.asarray(table["feature"].to_pylist(), dtype=np.float32)
    if features.shape != (len(expected), FEATURE_DIM) or not np.isfinite(features).all():
        raise RuntimeError(f"invalid cached features: {path}")
    return {"rows": len(rows), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def extract_sequence(
    project_root: Path,
    raw_root: Path,
    cache_root: Path,
    encoder: SlowFastR50VideoEncoder,
    participant: str,
    sequence: str,
    cutoffs: list[dict[str, Any]],
    *,
    batch_size: int,
    decode_workers: int,
) -> dict[str, Any]:
    shard = cache_root / "features" / participant / f"{sequence}.parquet"
    shard.parent.mkdir(parents=True, exist_ok=True)
    if shard.is_file():
        valid = _validate_shard(shard, cutoffs)
        return {"participant": participant, "sequence": sequence, **valid, "resumed": True}
    started = time.perf_counter()
    frame_map = _frame_records(project_root, participant, sequence)
    histories = []
    rgb_paths = set()
    for cutoff in cutoffs:
        frames = list(range(cutoff["history_start_frame"], cutoff["history_end_frame"] + 1))
        records = [frame_map[frame] for frame in frames]
        if any(not row["rgb_valid"] or not row["joint_valid"] for row in records):
            raise RuntimeError(f"unauthorized source history: {participant}/{sequence}")
        rgb_paths.update(row["rgb_path"] for row in records)
        histories.append((cutoff, frames, records))
    if len(rgb_paths) != 1:
        raise RuntimeError("one sequence resolved to multiple RGB shards")
    rgb_path = next(iter(rgb_paths))
    payloads, source_bytes = _load_source_payloads(raw_root, rgb_path)
    decoded: OrderedDict[int, np.ndarray] = OrderedDict()
    prepared: OrderedDict[int, torch.Tensor] = OrderedDict()
    output_rows = []
    decode_seconds = preprocess_seconds = forward_seconds = 0.0
    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for offset in range(0, len(histories), batch_size):
            batch = histories[offset : offset + batch_size]
            needed = []
            for _, frames, _ in batch:
                for frame in frames:
                    if frame not in decoded and frame not in needed:
                        needed.append(frame)
            tick = time.perf_counter()
            values = list(pool.map(lambda frame: _decode(payloads[frame]), needed))
            for frame, value in zip(needed, values, strict=True):
                decoded[frame] = value
            decode_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            if needed:
                prepared_values = encoder.preprocess_frames([decoded[frame] for frame in needed])
                for frame, value in zip(needed, prepared_values, strict=True):
                    prepared[frame] = value
            tensors = torch.stack([
                torch.stack([prepared[frame] for frame in frames], dim=1)
                for _, frames, _ in batch
            ])
            preprocess_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            features = encoder.encode_preprocessed(tensors)
            forward_seconds += time.perf_counter() - tick
            for feature, (cutoff, frames, records) in zip(features, batch, strict=True):
                output_rows.append(
                    {
                        "participant": participant,
                        "sequence": sequence,
                        "physical_cutoff_id": cutoff["physical_cutoff_id"],
                        "frame": cutoff["cutoff_frame"],
                        "cutoff_frame": cutoff["cutoff_frame"],
                        "history_start_frame": cutoff["history_start_frame"],
                        "history_end_frame": cutoff["history_end_frame"],
                        "history_frame_ids": frames,
                        "source_rgb_path": rgb_path,
                        "source_row_groups": [int(row["rgb_row_group"]) for row in records],
                        "source_rows_in_group": [int(row["rgb_row_in_group"]) for row in records],
                        "source_history_sha256": _source_identity(records),
                        "feature": feature.tolist(),
                    }
                )
            next_start = histories[offset + batch_size][1][0] if offset + batch_size < len(histories) else 10**18
            while decoded and next(iter(decoded)) < next_start - 32:
                frame, _ = decoded.popitem(last=False)
                prepared.pop(frame, None)
    table = pa.Table.from_pylist(output_rows, schema=FEATURE_SCHEMA)
    temporary = shard.with_name(f".{shard.name}.tmp.{os.getpid()}")
    pq.write_table(table, temporary, compression="zstd", use_dictionary=False)
    if shard.exists():
        temporary.unlink(missing_ok=True)
        raise FileExistsError(shard)
    os.replace(temporary, shard)
    valid = _validate_shard(shard, cutoffs)
    return {
        "participant": participant,
        "sequence": sequence,
        **valid,
        "resumed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "decode_seconds": decode_seconds,
        "preprocess_seconds": preprocess_seconds,
        "forward_seconds": forward_seconds,
        "source_bytes": source_bytes,
        "peak_cpu_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def run_worker(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    cache_root = Path(args.cache_root).resolve()
    torch.set_num_threads(args.torch_threads)
    groups = group_cutoffs(collect_authorized_cutoffs(root))
    selected = [item for index, item in enumerate(groups.items()) if index % args.num_workers == args.worker_index]
    encoder = SlowFastR50VideoEncoder(load_config(root, args.device))
    log = cache_root / "logs" / f"worker_{args.worker_index:02d}.jsonl"
    completed = 0
    for (participant, sequence), cutoffs in selected:
        result = extract_sequence(
            root,
            Path(args.raw_data_root).resolve(),
            cache_root,
            encoder,
            participant,
            sequence,
            cutoffs,
            batch_size=args.batch_size,
            decode_workers=args.decode_workers,
        )
        completed += 1
        _append_jsonl(log, result)
    summary = {"status": "passed", "worker": args.worker_index, "assigned": len(selected), "completed": completed}
    _write_json_atomic(cache_root / "logs" / f"worker_{args.worker_index:02d}.json", summary)


def finalize(root: Path, cache_root: Path, elapsed_seconds: float) -> dict[str, Any]:
    groups = group_cutoffs(collect_authorized_cutoffs(root))
    inventory = []
    index_rows = []
    feature_bytes = 0
    for (participant, sequence), cutoffs in groups.items():
        shard = cache_root / "features" / participant / f"{sequence}.parquet"
        valid = _validate_shard(shard, cutoffs)
        table = pq.read_table(shard, columns=["physical_cutoff_id", "cutoff_frame", "source_history_sha256"])
        relative = str(shard.relative_to(cache_root))
        for row_index, row in enumerate(table.to_pylist()):
            index_rows.append(
                {
                    "participant": participant,
                    "sequence": sequence,
                    "physical_cutoff_id": row["physical_cutoff_id"],
                    "cutoff_frame": int(row["cutoff_frame"]),
                    "source_history_sha256": row["source_history_sha256"],
                    "shard_path": relative,
                    "row_index": row_index,
                }
            )
        inventory.append(
            {
                "participant": participant,
                "sequence": sequence,
                "expected_features": len(cutoffs),
                "cached_features": valid["rows"],
                "shard_path": relative,
                "shard_bytes": valid["bytes"],
                "shard_sha256": valid["sha256"],
                "status": "complete",
            }
        )
        feature_bytes += valid["bytes"]
    inventory_path = cache_root / "shard_inventory.parquet"
    index_path = cache_root / "cutoff_index.parquet"
    pq.write_table(pa.Table.from_pylist(inventory), inventory_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(index_rows), index_path, compression="zstd")
    config_path = root / "configs/features/slowfast_r50_kinetics400_video.yaml"
    config = load_config(root, "cuda:0")
    metadata = {
        "status": "complete",
        "cache_id": CACHE_ID,
        "unique_physical_cutoffs": len(index_rows),
        "sequence_shards": len(inventory),
        "clip_frames": 16,
        "fast_pathway_frames": 16,
        "slow_pathway_frames": 4,
        "slow_pathway_indices": [0, 5, 10, 15],
        "alpha": 4,
        "sampling_stride": 1,
        "temporal_order": "chronological",
        "feature_dimension": FEATURE_DIM,
        "feature_dtype": "float32",
        "feature_shard_bytes": feature_bytes,
        "failed_extractions": 0,
        "elapsed_seconds": elapsed_seconds,
        "encoder": {
            "name": "pytorchvideo_slowfast_r50_8x8_kinetics400",
            "source_repository": config.source_repository,
            "source_path": str(config.source_path),
            "weights_source": config.weights_source,
            "checkpoint_path": str(config.weights_path),
            "checkpoint_bytes": config.weights_path.stat().st_size,
            "checkpoint_sha256": config.weights_sha256,
            "source_revision": config.source_revision,
            "frozen": True,
            "eval_mode": True,
            "classifier_removed": True,
            "backbone_parameters": 33_644_488,
            "feature_channels": {"slow": 2048, "fast": 256, "concatenated": 2304},
            "fusion_modules": 4,
            "pooling": "independent_adaptive_avg_pool3d_1x1x1_then_concatenate",
            "runtime": SlowFastR50VideoEncoder(config).runtime_metadata,
        },
        "preprocessing": {
            "resize_short_side": 256,
            "center_crop": [256, 256],
            "interpolation": "bilinear",
            "mean": [0.45, 0.45, 0.45],
            "std": [0.225, 0.225, 0.225],
            "input_layout": "B,C,T,H,W",
        },
        "config": {"path": str(config_path.relative_to(root)), "sha256": sha256_file(config_path)},
        "index": {"path": index_path.name, "bytes": index_path.stat().st_size, "sha256": sha256_file(index_path)},
        "inventory": {"path": inventory_path.name, "bytes": inventory_path.stat().st_size, "sha256": sha256_file(inventory_path)},
    }
    _write_json_atomic(cache_root / "cache_metadata.json", metadata)
    return metadata


def compare_direct_cache(
    root: Path,
    raw_root: Path,
    cache_root: Path,
    *,
    device: str,
    participants: tuple[str, ...] = ("p_001", "p_008", "p_016"),
    batch_size: int = 64,
) -> dict[str, Any]:
    """Re-extract representative cache batches and test temporal sensitivity."""
    inventory = pq.read_table(cache_root / "shard_inventory.parquet").to_pylist()
    encoder = SlowFastR50VideoEncoder(load_config(root, device))
    comparisons = []
    all_absolute = []
    all_relative = []
    all_cosine = []
    temporal_relative = []
    temporal_cosine = []
    for participant in participants:
        candidates = [row for row in inventory if row["participant"] == participant]
        if not candidates:
            raise RuntimeError(f"cache lacks diagnostic participant {participant}")
        selected = min(candidates, key=lambda row: row["sequence"])
        rows = pq.read_table(cache_root / selected["shard_path"]).slice(0, batch_size).to_pylist()
        if len(rows) != batch_size:
            raise RuntimeError("diagnostic cache shard is shorter than the frozen batch size")
        rgb_paths = {str(row["source_rgb_path"]) for row in rows}
        if len(rgb_paths) != 1:
            raise RuntimeError("diagnostic batch spans multiple RGB shards")
        payloads, _ = _load_source_payloads(raw_root, next(iter(rgb_paths)))
        clips = [[_decode(payloads[int(frame)]) for frame in row["history_frame_ids"]] for row in rows]
        direct = encoder.encode(clips).astype(np.float64)
        cached = np.asarray([row["feature"] for row in rows], dtype=np.float64)
        ordered = encoder.encode([clips[0]])[0].astype(np.float64)
        reversed_feature = encoder.encode([list(reversed(clips[0]))])[0].astype(np.float64)
        order_relative = float(
            np.linalg.norm(ordered - reversed_feature)
            / max(np.linalg.norm(ordered), np.finfo(np.float64).tiny)
        )
        order_cosine = float(
            np.dot(ordered, reversed_feature)
            / max(np.linalg.norm(ordered) * np.linalg.norm(reversed_feature), np.finfo(np.float64).tiny)
        )
        temporal_relative.append(order_relative)
        temporal_cosine.append(order_cosine)
        absolute = np.abs(direct - cached)
        relative = np.linalg.norm(direct - cached, axis=1) / np.maximum(
            np.linalg.norm(direct, axis=1), np.finfo(np.float64).tiny
        )
        cosine = np.sum(direct * cached, axis=1) / np.maximum(
            np.linalg.norm(direct, axis=1) * np.linalg.norm(cached, axis=1),
            np.finfo(np.float64).tiny,
        )
        all_absolute.append(absolute.reshape(-1))
        all_relative.append(relative)
        all_cosine.append(cosine)
        comparisons.append({
            "participant": participant,
            "sequence": str(selected["sequence"]),
            "rows": len(rows),
            "exact_rows": int(np.all(direct == cached, axis=1).sum()),
            "max_absolute_error": float(absolute.max()),
            "mean_absolute_error": float(absolute.mean()),
            "max_relative_l2": float(relative.max()),
            "minimum_cosine_similarity": float(cosine.min()),
            "ordered_vs_reversed_relative_l2": order_relative,
            "ordered_vs_reversed_cosine_similarity": order_cosine,
        })
    absolute = np.concatenate(all_absolute)
    relative = np.concatenate(all_relative)
    cosine = np.concatenate(all_cosine)
    thresholds = {
        "minimum_cosine_similarity": 0.99999,
        "maximum_relative_l2": 0.005,
        "maximum_absolute_error": 0.02,
        "maximum_mean_absolute_error": 0.005,
    }
    checks = {
        "cosine": float(cosine.min()) >= thresholds["minimum_cosine_similarity"],
        "relative_l2": float(relative.max()) <= thresholds["maximum_relative_l2"],
        "maximum_absolute": float(absolute.max()) <= thresholds["maximum_absolute_error"],
        "mean_absolute": float(absolute.mean()) <= thresholds["maximum_mean_absolute_error"],
    }
    report = {
        "status": "pass" if all(checks.values()) else "fail",
        "participants": list(participants),
        "rows_checked": int(relative.size),
        "exact_rows": int(sum(row["exact_rows"] for row in comparisons)),
        "max_absolute_error": float(absolute.max()),
        "mean_absolute_error": float(absolute.mean()),
        "max_relative_l2": float(relative.max()),
        "minimum_cosine_similarity": float(cosine.min()),
        "acceptance_thresholds": thresholds,
        "checks": checks,
        "bitwise_equivalence": bool(np.all(absolute == 0)),
        "temporal_order_diagnostic": {
            "clips_checked": len(temporal_relative),
            "minimum_relative_l2": float(min(temporal_relative)),
            "maximum_relative_l2": float(max(temporal_relative)),
            "minimum_cosine_similarity": float(min(temporal_cosine)),
            "maximum_cosine_similarity": float(max(temporal_cosine)),
            "all_ordered_features_differ_from_reversed": bool(all(value > 0 for value in temporal_relative)),
        },
        "comparisons": comparisons,
    }
    _write_json_atomic(cache_root / "direct_cache_comparison.json", report)
    return report


def run_build(args: argparse.Namespace) -> None:
    root = Path(args.project_root).resolve()
    cache_root = Path(args.cache_root).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    started = time.perf_counter()
    processes = []
    for index, device in enumerate(devices):
        command = [
            sys.executable,
            "-m",
            "physbelief.vision.slowfast_r50_cache",
            "worker",
            "--project-root",
            str(root),
            "--raw-data-root",
            str(Path(args.raw_data_root).resolve()),
            "--cache-root",
            str(cache_root),
            "--device",
            device,
            "--worker-index",
            str(index),
            "--num-workers",
            str(len(devices)),
            "--batch-size",
            str(args.batch_size),
            "--decode-workers",
            str(args.decode_workers),
            "--torch-threads",
            str(args.torch_threads),
        ]
        handle = (cache_root / "logs" / f"worker_{index:02d}.log")
        handle.parent.mkdir(parents=True, exist_ok=True)
        stream = handle.open("a", encoding="utf-8")
        processes.append((subprocess.Popen(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(root / "src")}), stream))
    failures = []
    for process, stream in processes:
        code = process.wait()
        stream.close()
        if code:
            failures.append({"pid": process.pid, "returncode": code})
    if failures:
        raise RuntimeError(f"SlowFast cache workers failed: {failures}")
    metadata = finalize(root, cache_root, time.perf_counter() - started)
    print(json.dumps(metadata, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--project-root", default=".")
    worker.add_argument("--raw-data-root", default="../Phy-data")
    worker.add_argument("--cache-root", required=True)
    worker.add_argument("--device", required=True)
    worker.add_argument("--worker-index", type=int, required=True)
    worker.add_argument("--num-workers", type=int, required=True)
    worker.add_argument("--batch-size", type=int, default=32)
    worker.add_argument("--decode-workers", type=int, default=4)
    worker.add_argument("--torch-threads", type=int, default=8)
    build = sub.add_parser("build")
    build.add_argument("--project-root", default=".")
    build.add_argument("--raw-data-root", default="../Phy-data")
    build.add_argument("--cache-root", default="artifacts/E1/e1-slowfast-r50-video-v1/shared/feature_cache/slowfast_r50_k400_fast16_slow4_gap_fp32_v1")
    build.add_argument("--devices", default="cuda:0")
    build.add_argument("--batch-size", type=int, default=4)
    build.add_argument("--decode-workers", type=int, default=4)
    build.add_argument("--torch-threads", type=int, default=8)
    compare = sub.add_parser("compare")
    compare.add_argument("--project-root", default=".")
    compare.add_argument("--raw-data-root", default="../Phy-data")
    compare.add_argument("--cache-root", default="artifacts/E1/e1-slowfast-r50-video-v1/shared/feature_cache/slowfast_r50_k400_fast16_slow4_gap_fp32_v1")
    compare.add_argument("--device", default="cuda:0")
    compare.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.command == "worker":
        run_worker(args)
    elif args.command == "build":
        run_build(args)
    else:
        report = compare_direct_cache(
            Path(args.project_root).resolve(),
            Path(args.raw_data_root).resolve(),
            Path(args.cache_root).resolve(),
            device=args.device,
            batch_size=args.batch_size,
        )
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
