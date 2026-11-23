"""VideoMAE cache orchestration using the existing cutoff-cache extraction engine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from physbelief.experiments.provenance import sha256_file
from physbelief.vision.mvit_v2_s_cache import (
    _append_jsonl,
    _validate_shard,
    _write_json_atomic,
    collect_authorized_cutoffs,
    extract_sequence,
    group_cutoffs,
)
from physbelief.vision.videomae import (
    ChannelFirstCacheAdapter,
    VideoMAEConfig,
    VideoMAEVideoEncoder,
)
from physbelief.vision.vjepa21_cache import _decode, _load_source_payloads

CACHE_ID = "videomae_vitb_k400_clip16_mean_fp32_v1"
ARTIFACT = "artifacts/E1/e1-videomae-vitb-video-v1"
CACHE = ARTIFACT + "/shared/feature_cache/" + CACHE_ID
CONFIG = "configs/features/videomae_vitb_pretrained_video.yaml"


def load_config(root: Path, device: str) -> VideoMAEConfig:
    raw = yaml.safe_load((root / CONFIG).read_text())["encoder"]
    return VideoMAEConfig.from_mapping({**raw, "device": device}, root)


def worker(args):
    root, cache = Path(args.project_root).resolve(), Path(args.cache_root).resolve()
    torch.set_num_threads(args.torch_threads)
    encoder = ChannelFirstCacheAdapter(VideoMAEVideoEncoder(load_config(root, args.device)))
    groups = group_cutoffs(collect_authorized_cutoffs(root))
    for index, ((participant, sequence), rows) in enumerate(groups.items()):
        if index % args.num_workers != args.worker_index:
            continue
        result = extract_sequence(
            root,
            Path(args.raw_data_root).resolve(),
            cache,
            encoder,
            participant,
            sequence,
            rows,
            batch_size=args.batch_size,
            decode_workers=args.decode_workers,
        )
        _append_jsonl(cache / "logs" / f"worker_{args.worker_index:02d}.jsonl", result)


def finalize(root: Path, cache: Path, elapsed: float):
    inventory, index = [], []
    for (participant, sequence), rows in group_cutoffs(collect_authorized_cutoffs(root)).items():
        path = cache / "features" / participant / f"{sequence}.parquet"
        valid = _validate_shard(path, rows)
        relative = str(path.relative_to(cache))
        inventory.append(
            {
                "participant": participant,
                "sequence": sequence,
                "expected_features": len(rows),
                "cached_features": valid["rows"],
                "shard_path": relative,
                "shard_bytes": valid["bytes"],
                "shard_sha256": valid["sha256"],
                "status": "complete",
            }
        )
        for row_index, row in enumerate(
            pq.read_table(
                path, columns=["physical_cutoff_id", "cutoff_frame", "source_history_sha256"]
            ).to_pylist()
        ):
            index.append(
                {
                    **row,
                    "participant": participant,
                    "sequence": sequence,
                    "shard_path": relative,
                    "row_index": row_index,
                }
            )
    for name, rows in [("shard_inventory", inventory), ("cutoff_index", index)]:
        pq.write_table(pa.Table.from_pylist(rows), cache / f"{name}.parquet", compression="zstd")
    raw = yaml.safe_load((root / CONFIG).read_text())
    encoder = VideoMAEVideoEncoder(load_config(root, "cuda:0"))
    metadata = {
        "status": "complete",
        "cache_id": CACHE_ID,
        "feature_dimension": 768,
        "feature_dtype": "float32",
        "unique_physical_cutoffs": len(index),
        "sequence_shards": len(inventory),
        "clip_frames": 16,
        "sampling_stride": 1,
        "temporal_order": "chronological",
        "elapsed_seconds": elapsed,
        "failed_extractions": 0,
        "feature_shard_bytes": sum(x["shard_bytes"] for x in inventory),
        "encoder": {
            **raw["encoder"],
            "frozen": True,
            "eval_mode": True,
            "backbone_parameters": encoder.parameter_count,
            "tokens": [1568, 768],
            "masking": False,
            "runtime": encoder.runtime_metadata,
            "loading_audit": encoder.loading_audit,
        },
        "preprocessing": encoder._processor.to_dict(),
        "config": {"path": CONFIG, "sha256": sha256_file(root / CONFIG)},
    }
    for key, name in [("index", "cutoff_index.parquet"), ("inventory", "shard_inventory.parquet")]:
        metadata[key] = {
            "path": name,
            "bytes": (cache / name).stat().st_size,
            "sha256": sha256_file(cache / name),
        }
    _write_json_atomic(cache / "cache_metadata.json", metadata)
    return metadata


def compare(root: Path, raw_root: Path, cache: Path, device: str, batch_size: int):
    torch.set_num_threads(4)
    encoder = VideoMAEVideoEncoder(load_config(root, device))
    inventory = pq.read_table(cache / "shard_inventory.parquet").to_pylist()
    comparisons = []
    for participant in ["p_001", "p_008", "p_016"]:
        item = next(x for x in inventory if x["participant"] == participant)
        rows = pq.read_table(cache / item["shard_path"]).slice(0, batch_size).to_pylist()
        payloads, _ = _load_source_payloads(raw_root, rows[0]["source_rgb_path"])
        clips = [[_decode(payloads[f]) for f in x["history_frame_ids"]] for x in rows]
        direct = encoder.encode(clips).astype(np.float64)
        cached = np.array([x["feature"] for x in rows], dtype=np.float64)
        absolute = np.abs(direct - cached)
        relative = np.linalg.norm(direct - cached, axis=1) / np.linalg.norm(direct, axis=1)
        cosine = np.sum(direct * cached, axis=1) / (
            np.linalg.norm(direct, axis=1) * np.linalg.norm(cached, axis=1)
        )
        ordered = encoder.encode([clips[0]])[0]
        reversed_feature = encoder.encode([clips[0][::-1]])[0]
        comparisons.append(
            {
                "participant": participant,
                "rows": len(rows),
                "max_absolute_error": float(absolute.max()),
                "mean_absolute_error": float(absolute.mean()),
                "max_relative_l2": float(relative.max()),
                "minimum_cosine_similarity": float(cosine.min()),
                "bitwise_equivalence": bool(np.array_equal(direct, cached)),
                "reversed_relative_l2": float(
                    np.linalg.norm(ordered - reversed_feature) / np.linalg.norm(ordered)
                ),
            }
        )
    thresholds = yaml.safe_load((root / CONFIG).read_text())["direct_cache_tolerances"]
    checks = {
        "cosine": min(x["minimum_cosine_similarity"] for x in comparisons)
        >= thresholds["minimum_cosine_similarity"],
        "relative_l2": max(x["max_relative_l2"] for x in comparisons)
        <= thresholds["maximum_relative_l2"],
        "max_absolute": max(x["max_absolute_error"] for x in comparisons)
        <= thresholds["maximum_absolute_error"],
        "mean_absolute": max(x["mean_absolute_error"] for x in comparisons)
        <= thresholds["maximum_mean_absolute_error"],
    }
    report = {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "acceptance_thresholds": thresholds,
        "comparisons": comparisons,
        "rows_checked": sum(x["rows"] for x in comparisons),
    }
    _write_json_atomic(cache / "direct_cache_comparison.json", report)
    if report["status"] != "pass":
        raise RuntimeError(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "worker", "compare"])
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--cache-root", default=CACHE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", default=",".join(f"cuda:{i}" for i in range(8)))
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--decode-workers", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    root, cache = Path(args.project_root).resolve(), Path(args.cache_root).resolve()
    if args.command == "worker":
        worker(args)
        return
    if args.command == "compare":
        report = compare(
            root, Path(args.raw_data_root).resolve(), cache, args.device, args.batch_size
        )
    else:
        if (cache / "cache_metadata.json").exists():
            raise FileExistsError("complete canonical cache is immutable")
        (cache / "logs").mkdir(parents=True, exist_ok=True)
        started, processes = time.perf_counter(), []
        devices = args.devices.split(",")
        for index, device in enumerate(devices):
            stream = (cache / "logs" / f"worker_{index:02d}.log").open("a")
            command = [
                sys.executable,
                "-m",
                "physbelief.vision.videomae_cache",
                "worker",
                "--project-root",
                str(root),
                "--raw-data-root",
                args.raw_data_root,
                "--cache-root",
                str(cache),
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
            processes.append(
                (
                    subprocess.Popen(
                        command,
                        cwd=root,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "USE_TF": "0", "PYTHONPATH": str(root / "src")},
                    ),
                    stream,
                )
            )
        codes = []
        for process, stream in processes:
            codes.append(process.wait())
            stream.close()
        if any(codes):
            raise RuntimeError(f"VideoMAE cache worker failures: {codes}")
        report = finalize(root, cache, time.perf_counter() - started)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
