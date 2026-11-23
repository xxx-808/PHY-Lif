"""E2 targets derived exclusively from authoritative Stage 0 published labels."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.data.common import stable_id
from physbelief.data.dataset import resolve_rgb_history_bounds
from physbelief.data.load_labels import CONVERSION_VERSION
from physbelief.experiments.provenance import sha256_file
from physbelief.training.e1_visual import _write_json

TARGET_ROOT = "artifacts/E2/e2-trajectory-targets-v1"
MEAN_TOLERANCE_N = 1e-10


def trajectory_for_sample(sample, frames, labels):
    start, end, cutoff, _ = resolve_rgb_history_bounds(sample)
    if (end - start != 15 or sample["target_start_frame"] != cutoff + 1
            or sample["target_end_frame"] != cutoff + 9
            or sample["horizon_frames"] != 9 or sample["window_frames"] != 9):
        raise ValueError("sample is not the E1 Reference 16-history/9-future task")
    for number in range(start, cutoff + 10):
        row = frames[number]
        if (row["participant"] != sample["participant"] or row["sequence"] != sample["sequence"]
                or not row["joint_valid"] or row["joint_segment_id"] != sample["joint_segment_id"]):
            raise ValueError("history/target crosses an invalid frame or sequence segment")
    target = []
    for number in range(cutoff + 1, cutoff + 10):
        row = labels[number]
        if (not row["force_valid"] or row["conversion_version"] != CONVERSION_VERSION
                or row["participant"] != sample["participant"] or row["sequence"] != sample["sequence"]):
            raise ValueError("invalid or mismatched published label")
        target.append(float(row["force_N"]))
    values = np.asarray(target, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite trajectory")
    if abs(values.mean() - sample["target_force_N"]) > MEAN_TOLERANCE_N:
        raise ValueError("trajectory mean differs from authoritative E1 label")
    return values


def build_targets(root):
    root = Path(root).resolve()
    output = root / TARGET_ROOT
    if output.exists():
        raise FileExistsError(f"refusing to overwrite E2 target release: {output}")
    output.mkdir(parents=True)
    source = root / "02_benchmark_samples/forecast_manifest.parquet"
    splits_path = root / "02_benchmark_samples/splits.json"
    splits = json.loads(splits_path.read_text())
    base = pq.read_table(source, filters=[("fold_id", "=", "dev_fold_00")]).to_pylist()
    grouped = defaultdict(list)
    for row in base:
        grouped[(row["participant"], row["sequence"])].append(row)
    records, failures, inputs = [], [], []
    max_error = 0.0
    for (participant, sequence), samples in sorted(grouped.items()):
        paths = [root / "01_preprocessed" / kind / participant / f"{sequence}.parquet"
                 for kind in ("frames", "labels")]
        tables = [pq.read_table(path).to_pylist() for path in paths]
        maps = [{int(row["frame"]): row for row in rows} for rows in tables]
        if any(len(rows) != len(mapping) for rows, mapping in zip(tables, maps, strict=True)):
            raise ValueError(f"duplicate authoritative frame identity: {sequence}")
        inputs.extend({"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                       "sha256": sha256_file(path)} for path in paths)
        for row in samples:
            try:
                values = trajectory_for_sample(row, *maps)
                error = abs(values.mean() - row["target_force_N"])
                max_error = max(max_error, float(error))
                records.append({
                    "physical_cutoff_id": stable_id("e2-trajectory-v1", participant, sequence, row["cutoff_frame"]),
                    **{key: row[key] for key in ("participant", "sequence", "cutoff_frame",
                        "history_start_frame", "history_end_frame", "target_start_frame",
                        "target_end_frame", "target_force_N", "joint_segment_id")},
                    "target_trajectory_N": values.tolist(),
                    "target_frames": list(range(row["cutoff_frame"] + 1, row["cutoff_frame"] + 10)),
                })
            except (KeyError, ValueError) as error:
                failures.append({"sample_id": row["sample_id"], "participant": participant,
                                 "sequence": sequence, "cutoff_frame": row["cutoff_frame"],
                                 "error": str(error)})
    keys = {(r["participant"], r["sequence"], r["cutoff_frame"]): r for r in records}
    if len(keys) != len(records):
        raise ValueError("duplicate physical cutoff")
    fold_checks = []
    for fold in splits["folds"]:
        table = pq.read_table(source, filters=[("fold_id", "=", fold["fold_id"])])
        seen, sample_ids, invalid = set(), set(), 0
        counts = defaultdict(int)
        for row in table.to_pylist():
            key = (row["participant"], row["sequence"], row["cutoff_frame"])
            target = keys.get(key)
            if (key in seen or row["sample_id"] in sample_ids or target is None
                    or row["split"] != fold["assignments"][row["participant"]]
                    or row["sample_id"] != stable_id("forecast-v1", fold["fold_id"], *key)
                    or any(row[k] != target[k] for k in ("history_start_frame", "history_end_frame",
                           "target_start_frame", "target_end_frame", "joint_segment_id"))
                    or abs(row["target_force_N"] - target["target_force_N"]) > MEAN_TOLERANCE_N):
                invalid += 1
            seen.add(key)
            sample_ids.add(row["sample_id"])
            counts[row["split"]] += 1
        if seen != set(keys):
            invalid += 1
        fold_checks.append({"fold_id": fold["fold_id"], "rows": table.num_rows,
                            "split_rows": dict(counts), "identity_failures": invalid})
    audit = {"status": "pass" if not failures and not any(x["identity_failures"] for x in fold_checks)
             and len(keys) == 167123 and len(grouped) == 434 else "fail",
             "expected_e1_natural_cutoffs": 167123, "valid_trajectories": len(records),
             "invalid_trajectories": len(failures), "removed_samples": 0,
             "episodes": len(grouped), "participants": len({r["participant"] for r in records}),
             "mean_tolerance_N": MEAN_TOLERANCE_N, "maximum_mean_error_N": max_error,
             "fold_checks": fold_checks, "failures": failures,
             "conversion_version": CONVERSION_VERSION, "label_sources": inputs,
             "e1_manifest_sha256": sha256_file(source), "splits_sha256": sha256_file(splits_path)}
    _write_json(output / "target_audit.json", audit)
    if audit["status"] != "pass":
        raise RuntimeError("E2 target audit failed; no reduced manifest was published")
    pq.write_table(pa.Table.from_pylist(records), output / "targets.parquet", compression="zstd")
    _write_json(output / "release_manifest.json", {"release_id": "e2-trajectory-targets-v1",
        "task": "future_published_load_trajectory_t1_through_t9", "files": [
            {"path": name, "sha256": sha256_file(output / name)}
            for name in ("targets.parquet", "target_audit.json")]})
    return audit


class TrajectoryTargets:
    def __init__(self, root):
        self.root = Path(root)
        manifest = json.loads((self.root / "release_manifest.json").read_text())
        for item in manifest["files"]:
            if sha256_file(self.root / item["path"]) != item["sha256"]:
                raise ValueError("E2 target release hash mismatch")
        self.rows = pq.read_table(self.root / "targets.parquet").to_pylist()
        self.lookup = {(r["participant"], r["sequence"], r["cutoff_frame"]): r for r in self.rows}

    def join(self, table):
        targets = []
        for row in table.to_pylist():
            target = self.lookup[(row["participant"], row["sequence"], row["cutoff_frame"])]
            if any(target[k] != row[k] for k in ("history_start_frame", "history_end_frame",
                    "target_start_frame", "target_end_frame", "joint_segment_id")):
                raise ValueError("trajectory identity mismatch")
            if abs(target["target_force_N"] - row["target_force_N"]) > MEAN_TOLERANCE_N:
                raise ValueError("E1 label changed")
            targets.append(target["target_trajectory_N"])
        return np.asarray(targets, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    audit = build_targets(args.project_root)
    print(json.dumps({k: v for k, v in audit.items() if k != "label_sources"}), flush=True)


if __name__ == "__main__":
    main()
