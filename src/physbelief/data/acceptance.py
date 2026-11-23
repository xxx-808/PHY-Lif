"""Pre-E1 interface acceptance and derived-manifest migration.

This module only reads and updates Stage 0 derived artifacts. It never opens
the immutable raw EgoPressure shards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .revision_chains import REVISION_OBSERVATION_SCHEMA


LEAD_FIELDS = {
    "decision_to_target_start_frames": ("target_start_frame", "decision_frame"),
    "decision_to_target_end_frames": ("target_end_frame", "decision_frame"),
    "observation_to_target_start_frames": (
        "target_start_frame",
        "observation_cutoff_frame",
    ),
    "observation_to_target_end_frames": (
        "target_end_frame",
        "observation_cutoff_frame",
    ),
}


def upgrade_revision_observations(path: Path) -> bool:
    """Add explicit lead-time columns to an existing Stage 0 manifest.

    Returns ``True`` when the file was migrated and ``False`` when it already
    had the accepted schema. The replacement is atomic within the directory.
    """
    source = pq.ParquetFile(path)
    existing = set(source.schema_arrow.names)
    if set(LEAD_FIELDS).issubset(existing):
        if source.schema_arrow != REVISION_OBSERVATION_SCHEMA:
            raise ValueError("revision observation columns exist with an unexpected schema")
        return False

    missing_inputs = {
        name for pair in LEAD_FIELDS.values() for name in pair if name not in existing
    }
    if missing_inputs:
        raise ValueError(f"cannot derive lead times; missing columns: {sorted(missing_inputs)}")

    temporary = path.with_suffix(path.suffix + ".pre_e1.tmp")
    writer = pq.ParquetWriter(temporary, REVISION_OBSERVATION_SCHEMA, compression="snappy")
    try:
        for batch in source.iter_batches(batch_size=100_000):
            table = pa.Table.from_batches([batch])
            for field, (future, reference) in LEAD_FIELDS.items():
                values = pc.cast(
                    pc.subtract(table[future], table[reference]), pa.int32(), safe=True
                )
                table = table.append_column(field, values)
            table = table.select(REVISION_OBSERVATION_SCHEMA.names).cast(
                REVISION_OBSERVATION_SCHEMA, safe=True
            )
            writer.write_table(table)
        writer.close()
        writer = None
        temporary.replace(path)
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()
    return True


def _audit_forecasts(path: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    assignments = {
        fold["fold_id"]: fold["assignments"] for fold in protocol["folds"]
    }
    counts: Counter[str] = Counter()
    digests = {fold_id: hashlib.sha256() for fold_id in assignments}
    failures: list[dict[str, Any]] = []
    columns = [
        "participant",
        "sequence",
        "fold_id",
        "split",
        "history_start_frame",
        "history_end_frame",
        "cutoff_frame",
        "target_start_frame",
        "target_end_frame",
    ]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=columns):
        for row in batch.to_pylist():
            fold_id = row["fold_id"]
            if fold_id not in assignments:
                failures.append({"code": "unknown_fold", "fold_id": fold_id})
                continue
            expected = assignments[fold_id].get(row["participant"])
            if row["split"] != expected:
                failures.append(
                    {
                        "code": "split_assignment_mismatch",
                        "fold_id": fold_id,
                        "participant": row["participant"],
                        "expected": expected,
                        "actual": row["split"],
                    }
                )
            counts[f"{fold_id}:{row['split']}"] += 1
            physical_key = [
                row[name]
                for name in (
                    "participant",
                    "sequence",
                    "history_start_frame",
                    "history_end_frame",
                    "cutoff_frame",
                    "target_start_frame",
                    "target_end_frame",
                )
            ]
            digests[fold_id].update(
                (json.dumps(physical_key, separators=(",", ":")) + "\n").encode()
            )
    digest_values = {fold_id: digest.hexdigest() for fold_id, digest in digests.items()}
    if len(set(digest_values.values())) != 1:
        failures.append({"code": "fold_physical_sample_sets_differ"})
    return {
        "rows": pq.ParquetFile(path).metadata.num_rows,
        "counts_by_fold_and_split": dict(sorted(counts.items())),
        "physical_sample_digest_by_fold": digest_values,
        "all_folds_share_physical_sample_digest": len(set(digest_values.values())) == 1,
        "failures": failures,
    }


def _finish_chain(
    state: dict[str, Any] | None, failures: list[dict[str, Any]]
) -> None:
    if state is None:
        return
    expected = {
        ("E3", "early"),
        ("E3", "intermediate"),
        ("E3", "full"),
        ("E4", "early"),
        ("E4", "no_new"),
        ("E4", "full"),
    }
    if set(state["conditions"]) != expected:
        failures.append({"code": "revision_conditions_incomplete", "chain_id": state["id"]})
        return
    no_new = state["conditions"][("E4", "no_new")]
    full = state["conditions"][("E4", "full")]
    if no_new["decision_frame"] != full["decision_frame"]:
        failures.append({"code": "e4_decision_time_mismatch", "chain_id": state["id"]})
    if no_new["target"] != full["target"]:
        failures.append({"code": "e4_fixed_target_mismatch", "chain_id": state["id"]})
    if no_new["observation_cutoff_frame"] >= full["observation_cutoff_frame"]:
        failures.append({"code": "e4_no_new_cutoff_not_independent", "chain_id": state["id"]})


def _audit_revisions(path: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    values: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    failures: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000):
        for row in batch.to_pylist():
            key = f"{row['task']}:{row['condition']}"
            counts[key] += 1
            for field, (future, reference) in LEAD_FIELDS.items():
                expected = row[future] - row[reference]
                values[key][field].add(row[field])
                if row[field] != expected:
                    failures.append(
                        {
                            "code": "lead_time_mismatch",
                            "observation_id": row["observation_id"],
                            "field": field,
                        }
                    )
            if row["history_end_frame"] != row["observation_cutoff_frame"]:
                failures.append(
                    {
                        "code": "rgb_history_permission_mismatch",
                        "observation_id": row["observation_id"],
                    }
                )
            if current is None or current["id"] != row["chain_id"]:
                _finish_chain(current, failures)
                current = {"id": row["chain_id"], "conditions": {}}
            current["conditions"][(row["task"], row["condition"])] = {
                "decision_frame": row["decision_frame"],
                "observation_cutoff_frame": row["observation_cutoff_frame"],
                "target": (row["target_start_frame"], row["target_end_frame"]),
            }
    _finish_chain(current, failures)
    return {
        "rows": pq.ParquetFile(path).metadata.num_rows,
        "condition_counts": dict(sorted(counts.items())),
        "lead_values_by_condition": {
            key: {field: sorted(field_values) for field, field_values in fields.items()}
            for key, fields in sorted(values.items())
        },
        "failures": failures,
    }


def run(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    samples = root / "02_benchmark_samples"
    observations = samples / "revision_observations.parquet"
    migrated = upgrade_revision_observations(observations)
    protocol = json.loads((samples / "splits.json").read_text(encoding="utf-8"))
    forecast = _audit_forecasts(samples / "forecast_manifest.parquet", protocol)
    revision = _audit_revisions(observations)
    failures = forecast["failures"] + revision["failures"]
    report = {
        "acceptance_version": "pre-e1-interface-acceptance-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_data_read": False,
        "stage0_rerun": False,
        "revision_observations_migrated": migrated,
        "training_contract": {
            "entrypoint": "Stage0Dataset.for_fold(fold_id)",
            "allowed_splits": ["train", "validation", "calibration"],
            "rule": "train and calibrate one model within one fold; never concatenate rows across folds",
            "prediction_required_fields": ["fold_id", "model_fold_id", "model_id", "source_id"],
        },
        "rgb_permission_contract": {
            "forecast_cutoff_field": "cutoff_frame",
            "revision_cutoff_field": "observation_cutoff_frame",
            "required_equality": "history_end_frame == authorized observation cutoff",
            "e4_no_new_rule": "decision_frame may advance while observation_cutoff_frame remains early",
        },
        "forecast_audit": forecast,
        "revision_audit": revision,
        "failure_count": len(failures),
        "failures": failures,
    }
    output = root / "01_preprocessed" / "pre_e1_acceptance.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    report = run(args.project_root)
    print(json.dumps({"failure_count": report["failure_count"]}, indent=2))
    if report["failure_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
