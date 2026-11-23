"""Inspect frozen E1 inputs and audit reuse without invoking any encoder."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from physbelief.data.e2_trajectory import TARGET_ROOT, TrajectoryTargets
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.training.e1_visual import _write_json
from physbelief.training.trajectory_data import feature_store, registry

OUTPUT = "artifacts/E2/e2-trajectory-integration-v1/engineering"


def state(root):
    # Full existing artifact/data file inventory: bytes + mtime, without hashing
    # the 70-GB prefix cache. Used feature caches additionally get full SHA-256.
    result = {}
    for folder in ("artifacts/E1", "artifacts/T1", "01_preprocessed", "02_benchmark_samples"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                stat = path.stat()
                result[str(path.relative_to(root))] = [stat.st_size, stat.st_mtime_ns]
    return result


def audit(root, output):
    protocol = load_experiment_protocol(root / "configs/experiments/e2_trajectory.yaml")
    targets = TrajectoryTargets(root / TARGET_ROOT)
    audits = []
    for model, entry in registry(root, protocol).items():
        cache = root / entry["cache"]
        files = [{"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                  "sha256": sha256_file(path)} for path in sorted(cache.rglob("*"))
                 if path.is_file()]
        store = feature_store(root, entry)
        for row in targets.rows:
            values = store.history(row["participant"], row["sequence"],
                                   row["history_start_frame"], row["history_end_frame"])
            if not np.isfinite(values).all():
                raise ValueError("nonfinite reused feature")
            if entry["reader"] == "clip" and values.shape != (1, entry["dimension"]):
                raise ValueError("invalid clip feature shape")
        audits.append({"model": model, **entry, "status": "pass",
                       "authorized_cutoffs": len(targets.rows), "files": files,
                       "new_extractions": 0, "backbone_training": False})
        print(f"{model}: {len(targets.rows)} authorized histories pass", flush=True)
        del store
        gc.collect()
    _write_json(output / "e1_cache_reuse_audit.json", {"status": "pass", "models": audits})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "audit", "verify"))
    args = parser.parse_args()
    root = Path.cwd()
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "e1_inputs_before.json"
    if args.command == "snapshot":
        if snapshot.exists():
            raise FileExistsError(snapshot)
        _write_json(snapshot, state(root))
    elif args.command == "audit":
        audit(root, output)
    else:
        before = json.loads(snapshot.read_text())
        after = state(root)
        changes = [key for key in sorted(before.keys() | after.keys()) if before.get(key) != after.get(key)]
        hashes = []
        cache_audit = json.loads((output / "e1_cache_reuse_audit.json").read_text())
        for model in cache_audit["models"]:
            recorded = {item["path"]: item["sha256"] for item in model["files"]}
            for item in model["files"]:
                if sha256_file(root / item["path"]) != item["sha256"]:
                    hashes.append(item["path"])
            cache = root / model["cache"]
            name = "feature_manifest.parquet" if model["reader"] == "frame" else "shard_inventory.parquet"
            path_key, hash_key = (("cache_path", "file_sha256") if model["reader"] == "frame"
                                  else ("shard_path", "shard_sha256"))
            for row in pq.read_table(cache / name).to_pylist():
                relative = str((cache / row[path_key]).relative_to(root))
                if recorded.get(relative) != row[hash_key]:
                    hashes.append(f"frozen_inventory:{relative}")
            metadata = json.loads((cache / "cache_metadata.json").read_text())
            for field in ("index", "inventory"):
                if field in metadata:
                    item = metadata[field]
                    relative = str((cache / item["path"]).relative_to(root))
                    if recorded.get(relative) != item["sha256"]:
                        hashes.append(f"frozen_metadata:{relative}")
        target_audit = json.loads((root / TARGET_ROOT / "target_audit.json").read_text())
        for item in target_audit["label_sources"]:
            if sha256_file(root / item["path"]) != item["sha256"]:
                hashes.append(item["path"])
        for name, key in [("forecast_manifest.parquet", "e1_manifest_sha256"), ("splits.json", "splits_sha256")]:
            if sha256_file(root / "02_benchmark_samples" / name) != target_audit[key]:
                hashes.append(name)
        result = {"status": "pass" if not changes and not hashes else "fail",
                  "protected_file_stats": len(before), "file_stat_changes": changes,
                  "content_hash_failures": hashes,
                  "content_scope": "all eight reused caches, authoritative labels/frames, E1 manifest and splits",
                  "stat_scope": "all existing E1/T1 artifacts and Stage0 files"}
        _write_json(output / "non_mutation_verification.json", result)
        print(json.dumps(result), flush=True)
        if result["status"] != "pass":
            raise RuntimeError("frozen input mutation detected")


if __name__ == "__main__":
    main()
