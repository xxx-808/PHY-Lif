"""Content sampling and generated-artifact validation utilities."""

from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image


def validate_jpeg_sample(
    frame_rows: list[dict[str, Any]],
    raw_root: str | Path,
    *,
    expected_width: int,
    expected_height: int,
    samples_per_sequence: int = 1,
) -> tuple[int, list[dict[str, Any]]]:
    """Decode deterministic, evenly placed representative JPEG records."""
    errors: list[dict[str, Any]] = []
    candidates = [row for row in frame_rows if row["rgb_valid"]]
    if not candidates:
        return 0, [{"code": "no_valid_rgb_for_jpeg_sampling"}]
    sample_indices = sorted(
        {
            round((len(candidates) - 1) * (index + 1) / (samples_per_sequence + 1))
            for index in range(samples_per_sequence)
        }
    )
    decoded = 0
    for index in sample_indices:
        row = candidates[index]
        path = Path(raw_root) / row["rgb_path"]
        table = pq.ParquetFile(path).read_row_group(
            row["rgb_row_group"], columns=["frame", "image"]
        )
        actual_frame = int(table["frame"][row["rgb_row_in_group"]].as_py())
        image_record = table["image"][row["rgb_row_in_group"]].as_py()
        payload = image_record["bytes"] if image_record else None
        if actual_frame != row["frame"]:
            errors.append(
                {
                    "code": "jpeg_sample_location_mismatch",
                    "path": str(path),
                    "expected_frame": row["frame"],
                    "actual_frame": actual_frame,
                }
            )
            continue
        try:
            if not payload:
                raise ValueError("empty image.bytes")
            with Image.open(BytesIO(payload)) as image:
                image.load()
                if image.format != "JPEG":
                    raise ValueError(f"expected JPEG, got {image.format}")
                if image.size != (expected_width, expected_height):
                    raise ValueError(
                        f"expected {(expected_width, expected_height)}, got {image.size}"
                    )
            decoded += 1
        except Exception as error:
            errors.append(
                {
                    "code": "jpeg_decode_failure",
                    "path": str(path),
                    "frame": row["frame"],
                    "message": str(error),
                }
            )
    return decoded, errors


def validate_forecast_manifest(path: str | Path, history_frames: int) -> dict[str, Any]:
    parquet_file = pq.ParquetFile(path)
    failures: list[dict[str, Any]] = []
    no_contact = 0
    split_counts: dict[str, int] = defaultdict(int)
    for batch in parquet_file.iter_batches(batch_size=100_000):
        rows = batch.to_pylist()
        for row in rows:
            if row["target_start_frame"] <= row["cutoff_frame"]:
                failures.append({"code": "forecast_nonfuture_target", "sample_id": row["sample_id"]})
            if row["target_end_frame"] - row["target_start_frame"] + 1 != row["window_frames"]:
                failures.append({"code": "forecast_wrong_target_window", "sample_id": row["sample_id"]})
            if row["history_end_frame"] - row["history_start_frame"] + 1 != history_frames:
                failures.append({"code": "forecast_wrong_history_window", "sample_id": row["sample_id"]})
            if row["history_end_frame"] != row["cutoff_frame"]:
                failures.append({"code": "forecast_history_after_cutoff", "sample_id": row["sample_id"]})
            if "no-contact" in row["sequence"]:
                no_contact += 1
            split_counts[f"{row['fold_id']}:{row['split']}"] += 1
    return {
        "rows": parquet_file.metadata.num_rows,
        "no_contact_rows": no_contact,
        "split_counts": dict(split_counts),
        "failures": failures,
    }


def validate_revision_manifests(
    chain_path: str | Path, observation_path: str | Path, history_frames: int
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    chain_file = pq.ParquetFile(chain_path)
    for batch in chain_file.iter_batches(batch_size=100_000):
        for row in batch.to_pylist():
            if not (
                row["early_cutoff_frame"]
                < row["intermediate_cutoff_frame"]
                < row["full_cutoff_frame"]
                < row["target_start_frame"]
            ):
                failures.append({"code": "invalid_revision_order", "chain_id": row["chain_id"]})
            if row["target_end_frame"] - row["target_start_frame"] + 1 != row["window_frames"]:
                failures.append({"code": "revision_wrong_target_window", "chain_id": row["chain_id"]})

    observation_file = pq.ParquetFile(observation_path)
    e4: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    condition_counts: dict[str, int] = defaultdict(int)
    for batch in observation_file.iter_batches(batch_size=100_000):
        for row in batch.to_pylist():
            if row["history_end_frame"] != row["observation_cutoff_frame"]:
                failures.append(
                    {"code": "observation_history_cutoff_mismatch", "observation_id": row["observation_id"]}
                )
            if row["history_end_frame"] - row["history_start_frame"] + 1 != history_frames:
                failures.append(
                    {"code": "observation_wrong_history_window", "observation_id": row["observation_id"]}
                )
            if row["observation_cutoff_frame"] >= row["target_start_frame"]:
                failures.append(
                    {"code": "observation_exposes_target_or_future", "observation_id": row["observation_id"]}
                )
            if row["observation_age_frames"] != row["decision_frame"] - row["observation_cutoff_frame"]:
                failures.append(
                    {"code": "wrong_observation_age", "observation_id": row["observation_id"]}
                )
            expected_leads = {
                "decision_to_target_start_frames": row["target_start_frame"]
                - row["decision_frame"],
                "decision_to_target_end_frames": row["target_end_frame"]
                - row["decision_frame"],
                "observation_to_target_start_frames": row["target_start_frame"]
                - row["observation_cutoff_frame"],
                "observation_to_target_end_frames": row["target_end_frame"]
                - row["observation_cutoff_frame"],
            }
            for field, expected in expected_leads.items():
                if row.get(field) != expected:
                    failures.append(
                        {
                            "code": "wrong_revision_lead_time",
                            "observation_id": row["observation_id"],
                            "field": field,
                            "expected": expected,
                            "actual": row.get(field),
                        }
                    )
            condition_counts[f"{row['task']}:{row['condition']}"] += 1
            if row["task"] == "E4":
                e4[row["chain_id"]][row["condition"]] = row
    for chain_id, conditions in e4.items():
        if set(conditions) != {"early", "no_new", "full"}:
            failures.append({"code": "missing_e4_condition", "chain_id": chain_id})
            continue
        no_new, full = conditions["no_new"], conditions["full"]
        if no_new["decision_frame"] != full["decision_frame"]:
            failures.append({"code": "e4_decision_time_mismatch", "chain_id": chain_id})
        if no_new["observation_cutoff_frame"] >= full["observation_cutoff_frame"]:
            failures.append({"code": "e4_no_new_not_stale", "chain_id": chain_id})
        target_keys = ("target_start_frame", "target_end_frame", "target_force_N")
        if any(no_new[key] != full[key] for key in target_keys):
            failures.append({"code": "e4_target_mismatch", "chain_id": chain_id})
    return {
        "chains": chain_file.metadata.num_rows,
        "observations": observation_file.metadata.num_rows,
        "condition_counts": dict(condition_counts),
        "failures": failures,
    }

