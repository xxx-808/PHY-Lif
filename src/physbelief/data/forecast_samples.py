"""Leakage-safe future mean-load forecast sample construction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
import pyarrow as pa

from .common import StreamingParquetWriter, stable_id


FORECAST_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("fold_id", pa.string()),
        ("split", pa.string()),
        ("cutoff_frame", pa.int64()),
        ("history_start_frame", pa.int64()),
        ("history_end_frame", pa.int64()),
        ("target_start_frame", pa.int64()),
        ("target_end_frame", pa.int64()),
        ("target_force_N", pa.float64()),
        ("joint_segment_id", pa.string()),
        ("target_type", pa.string()),
        ("horizon_frames", pa.int32()),
        ("window_frames", pa.int32()),
    ]
)


def _valid_segments(frame_rows: Iterable[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frame_rows:
        if row["joint_valid"] and row["joint_segment_id"]:
            grouped[row["joint_segment_id"]].append(row)
    segments: list[list[dict[str, Any]]] = []
    for segment_id in sorted(grouped):
        rows = sorted(grouped[segment_id], key=lambda value: value["frame"])
        if all(b["frame"] == a["frame"] + 1 for a, b in zip(rows, rows[1:])):
            segments.append(rows)
    return segments


def generate_sequence_forecasts(
    frame_rows: Iterable[dict[str, Any]],
    label_by_frame: dict[int, float],
    *,
    history_frames: int,
    horizon_frames: int,
    window_frames: int,
    target_type: str = "future_mean_load",
) -> list[dict[str, Any]]:
    """Generate every legal forecast before fold-specific split assignment.

    `horizon_frames` is the offset of the final target frame. The averaging
    window ends at that frame, so the default `(9, 9)` implements t+1..t+9.
    """
    if history_frames <= 0 or horizon_frames <= 0 or window_frames <= 0:
        raise ValueError("history, horizon, and window must be positive")
    if window_frames > horizon_frames:
        raise ValueError("window_frames cannot exceed horizon_frames")

    output: list[dict[str, Any]] = []
    target_start_offset = horizon_frames - window_frames + 1
    for segment in _valid_segments(frame_rows):
        frames = [row["frame"] for row in segment]
        segment_id = segment[0]["joint_segment_id"]
        frame_to_index = {frame: index for index, frame in enumerate(frames)}
        for cutoff_index in range(history_frames - 1, len(frames)):
            cutoff = frames[cutoff_index]
            target_start = cutoff + target_start_offset
            target_end = cutoff + horizon_frames
            if target_end not in frame_to_index:
                continue
            target_frames = list(range(target_start, target_end + 1))
            if len(target_frames) != window_frames:
                continue
            if any(frame not in frame_to_index or frame not in label_by_frame for frame in target_frames):
                continue
            target_values = [label_by_frame[frame] for frame in target_frames]
            if not np.isfinite(target_values).all():
                continue
            output.append(
                {
                    "participant": segment[0]["participant"],
                    "sequence": segment[0]["sequence"],
                    "cutoff_frame": cutoff,
                    "history_start_frame": frames[cutoff_index - history_frames + 1],
                    "history_end_frame": cutoff,
                    "target_start_frame": target_start,
                    "target_end_frame": target_end,
                    "target_force_N": float(np.mean(target_values, dtype=np.float64)),
                    "joint_segment_id": segment_id,
                    "target_type": target_type,
                    "horizon_frames": horizon_frames,
                    "window_frames": window_frames,
                }
            )
    return output


def write_forecast_manifest(
    path: str,
    sequence_forecasts: Iterable[list[dict[str, Any]]],
    protocol: dict[str, Any],
) -> tuple[int, dict[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    cached = [rows for rows in sequence_forecasts if rows]
    with StreamingParquetWriter(path, FORECAST_SCHEMA) as writer:
        for fold in protocol["folds"]:
            fold_id = fold["fold_id"]
            assignments = fold["assignments"]
            for forecasts in cached:
                participant = forecasts[0]["participant"]
                split = assignments[participant]
                for base in forecasts:
                    row = {
                        "sample_id": stable_id(
                            "forecast-v1", fold_id, participant, base["sequence"], base["cutoff_frame"]
                        ),
                        **base,
                        "fold_id": fold_id,
                        "split": split,
                    }
                    writer.append(row)
                    counts[f"{fold_id}:{split}"] += 1
        total = writer.count + len(writer.rows)
    return total, dict(counts)

