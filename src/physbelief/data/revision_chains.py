"""Fixed-target E3/E4 belief-revision chain construction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
import pyarrow as pa

from .common import StreamingParquetWriter, stable_id
from .forecast_samples import _valid_segments


REVISION_CHAIN_SCHEMA = pa.schema(
    [
        ("chain_id", pa.string()),
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("fold_id", pa.string()),
        ("split", pa.string()),
        ("target_start_frame", pa.int64()),
        ("target_end_frame", pa.int64()),
        ("target_force_N", pa.float64()),
        ("early_cutoff_frame", pa.int64()),
        ("intermediate_cutoff_frame", pa.int64()),
        ("full_cutoff_frame", pa.int64()),
        ("joint_segment_id", pa.string()),
        ("target_type", pa.string()),
        ("horizon_frames", pa.int32()),
        ("window_frames", pa.int32()),
    ]
)


REVISION_OBSERVATION_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("chain_id", pa.string()),
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("fold_id", pa.string()),
        ("split", pa.string()),
        ("task", pa.string()),
        ("condition", pa.string()),
        ("observation_cutoff_frame", pa.int64()),
        ("decision_frame", pa.int64()),
        ("observation_age_frames", pa.int32()),
        ("decision_to_target_start_frames", pa.int32()),
        ("decision_to_target_end_frames", pa.int32()),
        ("observation_to_target_start_frames", pa.int32()),
        ("observation_to_target_end_frames", pa.int32()),
        ("history_start_frame", pa.int64()),
        ("history_end_frame", pa.int64()),
        ("target_start_frame", pa.int64()),
        ("target_end_frame", pa.int64()),
        ("target_force_N", pa.float64()),
    ]
)


def generate_sequence_chains(
    frame_rows: Iterable[dict[str, Any]],
    label_by_frame: dict[int, float],
    *,
    history_frames: int,
    horizon_frames: int,
    window_frames: int,
    early_to_intermediate_frames: int,
    intermediate_to_full_frames: int,
    stride_frames: int = 1,
    target_type: str = "future_mean_load",
) -> list[dict[str, Any]]:
    if min(
        history_frames,
        horizon_frames,
        window_frames,
        early_to_intermediate_frames,
        intermediate_to_full_frames,
        stride_frames,
    ) <= 0:
        raise ValueError("revision-chain lengths and stride must be positive")
    if window_frames > horizon_frames:
        raise ValueError("window_frames cannot exceed horizon_frames")

    chains: list[dict[str, Any]] = []
    target_start_offset = horizon_frames - window_frames + 1
    total_revision_span = early_to_intermediate_frames + intermediate_to_full_frames
    for segment in _valid_segments(frame_rows):
        frames = [row["frame"] for row in segment]
        frame_set = set(frames)
        first_full_index = history_frames - 1 + total_revision_span
        for full_index in range(first_full_index, len(frames), stride_frames):
            full = frames[full_index]
            intermediate = full - intermediate_to_full_frames
            early = intermediate - early_to_intermediate_frames
            target_start = full + target_start_offset
            target_end = full + horizon_frames
            target_frames = list(range(target_start, target_end + 1))
            if (
                intermediate not in frame_set
                or early not in frame_set
                or target_end not in frame_set
                or len(target_frames) != window_frames
                or any(frame not in frame_set or frame not in label_by_frame for frame in target_frames)
            ):
                continue
            values = [label_by_frame[frame] for frame in target_frames]
            if not np.isfinite(values).all():
                continue
            chains.append(
                {
                    "participant": segment[0]["participant"],
                    "sequence": segment[0]["sequence"],
                    "target_start_frame": target_start,
                    "target_end_frame": target_end,
                    "target_force_N": float(np.mean(values, dtype=np.float64)),
                    "early_cutoff_frame": early,
                    "intermediate_cutoff_frame": intermediate,
                    "full_cutoff_frame": full,
                    "joint_segment_id": segment[0]["joint_segment_id"],
                    "target_type": target_type,
                    "horizon_frames": horizon_frames,
                    "window_frames": window_frames,
                    "history_frames": history_frames,
                }
            )
    return chains


def _observation_rows(chain: dict[str, Any], history_frames: int) -> list[dict[str, Any]]:
    early = chain["early_cutoff_frame"]
    intermediate = chain["intermediate_cutoff_frame"]
    full = chain["full_cutoff_frame"]
    definitions = [
        ("E3", "early", early, early),
        ("E3", "intermediate", intermediate, intermediate),
        ("E3", "full", full, full),
        ("E4", "early", early, early),
        ("E4", "no_new", early, intermediate),
        ("E4", "full", intermediate, intermediate),
    ]
    output = []
    for task, condition, observation_cutoff, decision in definitions:
        output.append(
            {
                "observation_id": stable_id(
                    "revision-observation-v1", chain["chain_id"], task, condition
                ),
                "chain_id": chain["chain_id"],
                "participant": chain["participant"],
                "sequence": chain["sequence"],
                "fold_id": chain["fold_id"],
                "split": chain["split"],
                "task": task,
                "condition": condition,
                "observation_cutoff_frame": observation_cutoff,
                "decision_frame": decision,
                "observation_age_frames": decision - observation_cutoff,
                "decision_to_target_start_frames": chain["target_start_frame"] - decision,
                "decision_to_target_end_frames": chain["target_end_frame"] - decision,
                "observation_to_target_start_frames": chain["target_start_frame"]
                - observation_cutoff,
                "observation_to_target_end_frames": chain["target_end_frame"]
                - observation_cutoff,
                "history_start_frame": observation_cutoff - history_frames + 1,
                "history_end_frame": observation_cutoff,
                "target_start_frame": chain["target_start_frame"],
                "target_end_frame": chain["target_end_frame"],
                "target_force_N": chain["target_force_N"],
            }
        )
    return output


def write_revision_manifests(
    chain_path: str,
    observation_path: str,
    sequence_chains: Iterable[list[dict[str, Any]]],
    protocol: dict[str, Any],
    *,
    history_frames: int,
) -> tuple[int, int, dict[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    cached = [rows for rows in sequence_chains if rows]
    chain_writer = StreamingParquetWriter(chain_path, REVISION_CHAIN_SCHEMA)
    observation_writer = StreamingParquetWriter(
        observation_path, REVISION_OBSERVATION_SCHEMA
    )
    try:
        for fold in protocol["folds"]:
            fold_id = fold["fold_id"]
            assignments = fold["assignments"]
            for chains in cached:
                participant = chains[0]["participant"]
                split = assignments[participant]
                for base in chains:
                    chain = {
                        key: value for key, value in base.items() if key != "history_frames"
                    }
                    chain.update(
                        {
                            "chain_id": stable_id(
                                "revision-chain-v1",
                                fold_id,
                                participant,
                                base["sequence"],
                                base["full_cutoff_frame"],
                            ),
                            "fold_id": fold_id,
                            "split": split,
                        }
                    )
                    chain_writer.append(chain)
                    observation_writer.extend(_observation_rows(chain, history_frames))
                    counts[f"{fold_id}:{split}"] += 1
        chain_count = chain_writer.close()
        observation_count = observation_writer.close()
    except Exception:
        if chain_writer.writer is not None:
            chain_writer.writer.close()
        if observation_writer.writer is not None:
            observation_writer.writer.close()
        raise
    return chain_count, observation_count, dict(counts)

