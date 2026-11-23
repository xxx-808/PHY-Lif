"""Read-only T1.0 temporal forecast feasibility audit over Stage 0 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from physbelief import __version__

from .common import stable_id


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_task_samples(
    participant: str,
    sequence: str,
    frame_ids: list[int],
    labels: dict[int, float],
    *,
    history_frames: int,
    horizon_frames: int,
    window_frames: int,
) -> list[dict[str, Any]]:
    """Build targets from actual contiguous frame IDs for one valid segment."""
    if history_frames <= 0 or horizon_frames <= 0 or window_frames <= 0:
        raise ValueError("history, horizon, and window lengths must be positive")
    if window_frames > horizon_frames:
        raise ValueError("window length cannot exceed horizon")
    if any(
        right != left + 1
        for left, right in pairwise(frame_ids)
    ):
        raise ValueError("candidate segment frame IDs must be contiguous")
    output = []
    start_offset = horizon_frames - window_frames + 1
    frame_set = set(frame_ids)
    for index in range(history_frames - 1, len(frame_ids)):
        cutoff = frame_ids[index]
        history = frame_ids[index - history_frames + 1 : index + 1]
        start = cutoff + start_offset
        end = cutoff + horizon_frames
        target_frames = list(range(start, end + 1))
        if end not in frame_set or any(
            frame not in frame_set or frame not in labels for frame in target_frames
        ):
            continue
        if len(history) != history_frames or history[-1] != cutoff or start <= cutoff:
            raise RuntimeError("invalid observation/target temporal boundary")
        target_values = np.asarray([labels[frame] for frame in target_frames], dtype=np.float64)
        if not np.isfinite(target_values).all():
            continue
        output.append(
            {
                "participant": participant,
                "sequence": sequence,
                "cutoff_frame": cutoff,
                "history_start_frame": history[0],
                "history_end_frame": cutoff,
                "target_start_frame": start,
                "target_end_frame": end,
                "target_force_N": float(target_values.mean()),
            }
        )
    return output


def common_support_keys(
    candidate_maps: dict[str, dict[tuple[str, str, int], dict[str, Any]]]
) -> set[tuple[str, str, int]]:
    if not candidate_maps:
        return set()
    return set.intersection(*(set(samples) for samples in candidate_maps.values()))


def audit_content_hash(
    config_hash: str,
    input_hashes: dict[str, str],
    frame_label_hashes: dict[str, str],
    implementation_hash: str = "",
) -> str:
    payload = {
        "config_hash": config_hash,
        "input_hashes": input_hashes,
        "frame_label_hashes": frame_label_hashes,
        "implementation_hash": implementation_hash,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    table = pa.table({key: [row.get(key) for row in rows] for key in columns})
    pq.write_table(table, path, compression="zstd")


def _quantiles(values: np.ndarray) -> dict[str, float]:
    quantiles = np.quantile(values, [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
    return {
        f"q{label}_N": float(value)
        for label, value in zip(("01", "10", "25", "50", "75", "90", "99"), quantiles)
    }


def _target_summary(
    values: np.ndarray,
    *,
    task_id: str,
    support: str,
    scope: str,
    participant: str | None,
    sequence: str | None,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "task_id": task_id,
        "support": support,
        "scope": scope,
        "participant": participant,
        "sequence": sequence,
        "sample_count": int(values.size),
        "exact_zero_fraction": float(np.mean(values == 0.0)),
        "positive_le_1N_fraction": float(np.mean((values > 0.0) & (values <= 1.0))),
        "above_1N_fraction": float(np.mean(values > 1.0)),
        "mean_N": float(values.mean()),
        "std_N": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median_N": float(np.median(values)),
        **_quantiles(values),
    }


def _lag_stat(segments: list[np.ndarray], lag: int) -> dict[str, Any]:
    left_parts = []
    right_parts = []
    deltas = []
    positive_deltas = []
    negative_deltas = []
    constant_segments = 0
    for segment in segments:
        if len(segment) <= lag:
            continue
        left = segment[:-lag]
        right = segment[lag:]
        delta = right - left
        deltas.append(delta)
        positive_deltas.append(delta[delta > 0.0])
        negative_deltas.append(-delta[delta < 0.0])
        if np.ptp(segment) <= 1.0e-12:
            constant_segments += 1
        else:
            left_parts.append(left - left.mean())
            right_parts.append(right - right.mean())
    if not deltas:
        return {
            "pair_count": 0,
            "autocorrelation": None,
            "absolute_change_mean_N": None,
            "absolute_change_median_N": None,
            "positive_change_fraction": None,
            "negative_change_fraction": None,
            "zero_change_fraction": None,
            "positive_change_mean_N": None,
            "negative_change_magnitude_mean_N": None,
            "change_q10_N": None,
            "change_q90_N": None,
            "constant_segments": constant_segments,
        }
    delta_values = np.concatenate(deltas)
    positive_values = np.concatenate(positive_deltas)
    negative_values = np.concatenate(negative_deltas)
    if left_parts:
        left_all = np.concatenate(left_parts)
        right_all = np.concatenate(right_parts)
        denominator = float(np.sqrt(np.sum(left_all**2) * np.sum(right_all**2)))
        correlation = (
            float(np.sum(left_all * right_all) / denominator)
            if denominator > 0.0
            else None
        )
    else:
        correlation = None
    return {
        "pair_count": int(delta_values.size),
        "autocorrelation": correlation,
        "absolute_change_mean_N": float(np.mean(np.abs(delta_values))),
        "absolute_change_median_N": float(np.median(np.abs(delta_values))),
        "positive_change_fraction": float(np.mean(delta_values > 0.0)),
        "negative_change_fraction": float(np.mean(delta_values < 0.0)),
        "zero_change_fraction": float(np.mean(delta_values == 0.0)),
        "positive_change_mean_N": (
            float(positive_values.mean()) if positive_values.size else 0.0
        ),
        "negative_change_magnitude_mean_N": (
            float(negative_values.mean()) if negative_values.size else 0.0
        ),
        "change_q10_N": float(np.quantile(delta_values, 0.10)),
        "change_q90_N": float(np.quantile(delta_values, 0.90)),
        "constant_segments": constant_segments,
    }


def _window_stat(segments: list[np.ndarray], length: int) -> dict[str, Any]:
    windows = [
        segment[start : start + length]
        for segment in segments
        for start in range(max(0, len(segment) - length + 1))
    ]
    if not windows:
        return {
            "window_count": 0,
            "range_mean_N": None,
            "std_mean_N": None,
            "range_ge_0_01N_fraction": None,
            "range_ge_0_05N_fraction": None,
            "range_ge_0_1N_fraction": None,
        }
    ranges = np.asarray([float(np.ptp(window)) for window in windows])
    stds = np.asarray([float(np.std(window)) for window in windows])
    return {
        "window_count": len(windows),
        "range_mean_N": float(ranges.mean()),
        "std_mean_N": float(stds.mean()),
        "range_ge_0_01N_fraction": float(np.mean(ranges >= 0.01)),
        "range_ge_0_05N_fraction": float(np.mean(ranges >= 0.05)),
        "range_ge_0_1N_fraction": float(np.mean(ranges >= 0.1)),
    }


def _physical_rows(
    episode_segments: dict[tuple[str, str], list[np.ndarray]],
    lags: list[int],
    windows: list[int],
) -> list[dict[str, Any]]:
    by_participant: dict[str, list[list[np.ndarray]]] = defaultdict(list)
    for (participant, _sequence), segments in episode_segments.items():
        by_participant[participant].append(segments)
    output = []
    scopes: list[tuple[str, str | None, str | None, list[np.ndarray]]] = []
    for (participant, sequence), segments in sorted(episode_segments.items()):
        scopes.append(("episode", participant, sequence, segments))
    for participant, episodes in sorted(by_participant.items()):
        scopes.append(
            (
                "participant_pooled",
                participant,
                None,
                [segment for ep in episodes for segment in ep],
            )
        )
        for lag in lags:
            values = [_lag_stat(ep, lag) for ep in episodes]
            valid_corr = [row["autocorrelation"] for row in values if row["autocorrelation"] is not None]
            deltas = [row for row in values if row["absolute_change_mean_N"] is not None]
            output.append(
                {
                    "scope": "participant_episode_macro",
                    "participant": participant,
                    "sequence": None,
                    "analysis": "lag",
                    "lag_frames": lag,
                    "episode_count": len(episodes),
                    "pair_count": sum(row["pair_count"] for row in values),
                    "autocorrelation": float(np.mean(valid_corr)) if valid_corr else None,
                    "absolute_change_mean_N": (
                        float(np.mean([row["absolute_change_mean_N"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "absolute_change_median_N": (
                        float(np.mean([row["absolute_change_median_N"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "positive_change_fraction": (
                        float(np.mean([row["positive_change_fraction"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "negative_change_fraction": (
                        float(np.mean([row["negative_change_fraction"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "zero_change_fraction": (
                        float(np.mean([row["zero_change_fraction"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "positive_change_mean_N": (
                        float(np.mean([row["positive_change_mean_N"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "negative_change_magnitude_mean_N": (
                        float(
                            np.mean(
                                [row["negative_change_magnitude_mean_N"] for row in deltas]
                            )
                        )
                        if deltas
                        else None
                    ),
                    "change_q10_N": (
                        float(np.mean([row["change_q10_N"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "change_q90_N": (
                        float(np.mean([row["change_q90_N"] for row in deltas]))
                        if deltas
                        else None
                    ),
                    "constant_segments": sum(row["constant_segments"] for row in values),
                }
            )
        for length in windows:
            values = [_window_stat(ep, length) for ep in episodes]
            valid = [row for row in values if row["window_count"]]
            output.append(
                {
                    "scope": "participant_episode_macro",
                    "participant": participant,
                    "sequence": None,
                    "analysis": "window_variability",
                    "window_frames": length,
                    "episode_count": len(episodes),
                    "window_count": sum(row["window_count"] for row in values),
                    **{
                        key: float(np.mean([row[key] for row in valid])) if valid else None
                        for key in (
                            "range_mean_N",
                            "std_mean_N",
                            "range_ge_0_01N_fraction",
                            "range_ge_0_05N_fraction",
                            "range_ge_0_1N_fraction",
                        )
                    },
                }
            )
    all_segments = [segment for values in episode_segments.values() for segment in values]
    scopes.append(("dataset_pooled", None, None, all_segments))
    for scope, participant, sequence, segments in scopes:
        for lag in lags:
            output.append(
                {
                    "scope": scope,
                    "participant": participant,
                    "sequence": sequence,
                    "analysis": "lag",
                    "lag_frames": lag,
                    **_lag_stat(segments, lag),
                }
            )
        for length in windows:
            output.append(
                {
                    "scope": scope,
                    "participant": participant,
                    "sequence": sequence,
                    "analysis": "window_variability",
                    "window_frames": length,
                    **_window_stat(segments, length),
                }
            )
    return output


def _roles(splits: dict[str, Any]) -> dict[str, dict[str, Any]]:
    output = {}
    for participant in splits["participants"]:
        validation = [
            fold["fold_id"]
            for fold in splits["folds"]
            if fold["assignments"][participant] == "validation"
        ]
        calibration = [
            fold["fold_id"]
            for fold in splits["folds"]
            if fold["assignments"][participant] == "calibration"
        ]
        train = [
            fold["fold_id"]
            for fold in splits["folds"]
            if fold["assignments"][participant] == "train"
        ]
        if len(validation) != 1 or len(calibration) != 1 or len(train) != 5:
            raise ValueError(f"unexpected Stage 0 fold roles for {participant}")
        output[participant] = {
            "validation_fold_id": validation[0],
            "calibration_fold_id": calibration[0],
            "train_fold_ids": train,
        }
    return output


def _read_sequence(path: Path, columns: list[str]) -> pa.Table:
    return pq.read_table(path, columns=columns)


def _segment_sequence(
    participant: str, sequence: str, frame_path: Path, label_path: Path
) -> tuple[list[list[int]], list[np.ndarray], dict[int, float], dict[int, tuple[int, int]]]:
    frame_table = _read_sequence(
        frame_path,
        ["frame", "rgb_valid", "pressure_valid", "joint_valid", "joint_segment_id",
         "rgb_row_group", "rgb_row_in_group"],
    ).to_pylist()
    label_table = _read_sequence(label_path, ["frame", "force_N", "force_valid"]).to_pylist()
    labels = {
        int(row["frame"]): float(row["force_N"])
        for row in label_table
        if row["force_valid"] and row["force_N"] is not None
    }
    locations = {
        int(row["frame"]): (int(row["rgb_row_group"]), int(row["rgb_row_in_group"]))
        for row in frame_table
        if row["rgb_valid"] and row["joint_valid"]
    }
    rows = [
        row
        for row in frame_table
        if row["rgb_valid"]
        and row["pressure_valid"]
        and row["joint_valid"]
        and int(row["frame"]) in labels
    ]
    rows.sort(key=lambda row: int(row["frame"]))
    segments: list[list[dict[str, Any]]] = []
    current = []
    previous_frame = None
    previous_segment = None
    for row in rows:
        frame = int(row["frame"])
        segment_id = row["joint_segment_id"]
        if (
            current
            and (frame != previous_frame + 1 or segment_id != previous_segment)
        ):
            segments.append(current)
            current = []
        current.append(row)
        previous_frame = frame
        previous_segment = segment_id
    if current:
        segments.append(current)
    segment_frames = [[int(row["frame"]) for row in segment] for segment in segments]
    values = [np.asarray([labels[frame] for frame in frames]) for frames in segment_frames]
    return segment_frames, values, labels, locations


def _candidate_rows(
    participant: str,
    sequence: str,
    segment_frames: list[list[int]],
    labels: dict[int, float],
    locations: dict[int, tuple[int, int]],
    history_frames: int,
    tasks: list[dict[str, Any]],
    role: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[tuple[str, str, int], dict[str, Any]]]]:
    output = []
    by_task: dict[str, dict[tuple[str, str, int], dict[str, Any]]] = {
        task["task_id"]: {} for task in tasks
    }
    for task in tasks:
        for frames in segment_frames:
            for sample in generate_task_samples(
                participant,
                sequence,
                frames,
                labels,
                history_frames=history_frames,
                horizon_frames=int(task["horizon_frames"]),
                window_frames=int(task["window_frames"]),
            ):
                cutoff = sample["cutoff_frame"]
                key = (participant, sequence, cutoff)
                row = {
                    "task_id": task["task_id"],
                    **sample,
                    "source_ref": stable_id("t1-source-frame-v1", participant, sequence, cutoff),
                    "frame_table_path": f"01_preprocessed/frames/{participant}/{sequence}.parquet",
                    "rgb_row_group": locations[cutoff][0],
                    "rgb_row_in_group": locations[cutoff][1],
                    "validation_fold_id": role["validation_fold_id"],
                    "calibration_fold_id": role["calibration_fold_id"],
                    "train_fold_ids": role["train_fold_ids"],
                    "fold_reference_count": 7,
                }
                output.append(row)
                by_task[task["task_id"]][key] = row
    return output, by_task


def _statistics_rows(
    candidate_by_task: dict[str, dict[tuple[str, str, int], dict[str, Any]]],
    common_keys: set[tuple[str, str, int]],
) -> list[dict[str, Any]]:
    output = []
    for task_id, samples in candidate_by_task.items():
        for support, keys in (("natural", set(samples)), ("common", common_keys)):
            selected = [samples[key] for key in sorted(keys) if key in samples]
            if not selected:
                continue
            groups: dict[tuple[str, str | None, str | None], list[float]] = defaultdict(list)
            for row in selected:
                groups[("episode", row["participant"], row["sequence"])].append(
                    row["target_force_N"]
                )
                groups[("participant", row["participant"], None)].append(
                    row["target_force_N"]
                )
            groups[("dataset_pooled", None, None)] = [row["target_force_N"] for row in selected]
            for (scope, participant, sequence), values in sorted(groups.items()):
                output.append(
                    _target_summary(
                        np.asarray(values),
                        task_id=task_id,
                        support=support,
                        scope=scope,
                        participant=participant,
                        sequence=sequence,
                    )
                )
    return output


def _aggregation_rows(
    reference_samples: dict[tuple[str, str, int], dict[str, Any]],
    labels_by_episode: dict[tuple[str, str], dict[int, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for key, sample in sorted(reference_samples.items()):
        participant, sequence, cutoff = key
        labels = labels_by_episode[(participant, sequence)]
        values = np.asarray([labels[frame] for frame in range(cutoff + 1, cutoff + 10)])
        grouped[(participant, sequence)].append(
            {
                "participant": participant,
                "sequence": sequence,
                "cutoff_frame": cutoff,
                "source_ref": sample["source_ref"],
                "target_w01_N": float(values[-1]),
                "target_w03_N": float(values[-3:].mean()),
                "target_w09_N": float(values.mean()),
                "minimum_N": float(values.min()),
                "maximum_N": float(values.max()),
                "peak_to_mean_N": float(values.max() - values.mean()),
                "range_N": float(np.ptp(values)),
                "std_N": float(values.std()),
                "start_to_end_change_N": float(values[-1] - values[0]),
                "within_window_absolute_variation_N": float(np.abs(np.diff(values)).sum()),
                "trajectory_values_N": values.tolist(),
            }
        )
    for episode_rows in grouped.values():
        rows.extend(episode_rows)
    # One deterministic pair per episode: same rounded 0.1 N mean bin, largest range contrast.
    pairs = []
    for (participant, sequence), episode_rows in sorted(grouped.items()):
        bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in episode_rows:
            bins[int(np.floor(row["target_w09_N"] / 0.1 + 0.5))].append(row)
        candidates = []
        for members in bins.values():
            if len(members) < 2:
                continue
            low = min(members, key=lambda item: (item["range_N"], item["source_ref"]))
            high = max(members, key=lambda item: (item["range_N"], item["source_ref"]))
            if low["source_ref"] == high["source_ref"]:
                continue
            candidates.append((abs(high["range_N"] - low["range_N"]), low, high))
        if candidates:
            _, low, high = max(
                candidates,
                key=lambda item: (
                    item[0],
                    -abs(item[1]["target_w09_N"] - item[2]["target_w09_N"]),
                    item[1]["source_ref"],
                    item[2]["source_ref"],
                ),
            )
            pair_id = stable_id("t1-trajectory-pair-v1", low["source_ref"], high["source_ref"])
            pairs.append(
                {
                    "pair_id": pair_id,
                    "participant": participant,
                    "sequence": sequence,
                    "low_variation_source_ref": low["source_ref"],
                    "high_variation_source_ref": high["source_ref"],
                    "target_mean_difference_N": abs(
                        low["target_w09_N"] - high["target_w09_N"]
                    ),
                    "low_range_N": low["range_N"],
                    "high_range_N": high["range_N"],
                    "low_trajectory_N": low["trajectory_values_N"],
                    "high_trajectory_N": high["trajectory_values_N"],
                }
            )
    pairs.sort(key=lambda row: row["pair_id"])
    return rows, pairs


def _summary_report(
    coverage: list[dict[str, Any]],
    participant_coverage: list[dict[str, Any]],
    target_stats: list[dict[str, Any]],
    physical: list[dict[str, Any]],
    aggregation: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    classifications: dict[str, str],
    common_count: int,
    reference_count: int,
    config: dict[str, Any],
) -> str:
    lines = [
        "# T1.0 Temporal Forecasting Task Feasibility Audit",
        "",
        "This report uses only validated Stage 0 frame-index and published-load artifacts. No model was trained or scored. E1 artifacts and raw source data were not modified.",
        "",
        "## Candidate support and feasibility",
        "",
        "Counts below are unique physical cutoffs. `fold-expanded rows` count the seven fold references and are not independent samples.",
        "",
        "Target definition: `Y_t^(H,W) = mean(F_pub(t+H-W+1 ... t+H))`; all offsets are relative to the observed cutoff frame `t`.",
        "",
        "| Task | H/W | Target offsets | Physical cutoffs | Fold-expanded rows | Episodes | Participants | Ref retention | Common support | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    by_task = {row["task_id"]: row for row in coverage}
    for task_id in ("ref_h09_w09", "h18_w09", "h30_w09", "h09_w01", "h09_w03"):
        row = by_task[task_id]
        lines.append(
            f"| {task_id} | {row['horizon_frames']}/{row['window_frames']} | "
            f"t+{row['horizon_frames'] - row['window_frames'] + 1}…t+{row['horizon_frames']} | "
            f"{row['physical_cutoff_count']} | {row['fold_expanded_manifest_rows']} | "
            f"{row['episode_count']} | {row['participant_count']} | "
            f"{row['reference_retention_fraction']:.3%} | "
            f"{common_count / row['physical_cutoff_count']:.3%} | {classifications[task_id]} |"
        )
    lines.extend(
        [
            "",
            f"Common support contains {common_count:,} physical cutoffs, retaining {common_count / reference_count:.3%} of reference support. The same cutoff has one row in `common_support.parquet`; fold roles are fields on that row, not replicated observations.",
            "",
            "The feasibility thresholds in the T1.0 config are proposed audit criteria, not previously frozen protocol rules. Classification combines cutoff retention, participant/episode coverage, common-support retention, and objective frame/label integrity.",
            "",
            "## Target distributions",
            "",
            "Pooled rows are descriptive and can be dominated by longer episodes. Use participant/episode rows in `target_statistics.parquet` to inspect heterogeneity. `>1 N` is a descriptive subgroup, not a validated risk label.",
            "",
            "| Task | Support | Exact zero | 0<Y≤1 N | Y>1 N | Mean N | SD N | Median N | q01 | q99 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in target_stats:
        if row["scope"] == "dataset_pooled":
            lines.append(
                f"| {row['task_id']} | {row['support']} | {row['exact_zero_fraction']:.3%} | "
                f"{row['positive_le_1N_fraction']:.3%} | {row['above_1N_fraction']:.3%} | "
                f"{row['mean_N']:.4f} | {row['std_N']:.4f} | {row['median_N']:.4f} | "
                f"{row['q01_N']:.4f} | {row['q99_N']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Physical timescales",
            "",
            "Autocorrelation is computed within each contiguous valid segment after centering each segment; constant segments do not contribute a correlation and are counted. Changes use the signed difference `F(t+lag)-F(t)`. Window variability is reported at episode, participant, and pooled levels.",
            "",
            "A variation range of 0.05 N is shown as a declared descriptive threshold, with 0.01 N and 0.1 N sensitivity columns in `physical_timescales.parquet`. These are not event labels or validated contact thresholds.",
            "",
            "| Lag frames | Pooled autocorrelation | Mean |Δ| (N) | Δ q10/q90 (N) | Positive fraction / mean increase (N) | Negative fraction / mean decrease magnitude (N) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in physical:
        if row["scope"] == "dataset_pooled" and row["analysis"] == "lag":
            corr = "NA" if row["autocorrelation"] is None else f"{row['autocorrelation']:.4f}"
            lines.append(
                f"| {row['lag_frames']} | {corr} | {row['absolute_change_mean_N']:.4f} | "
                f"{row['change_q10_N']:.4f}/{row['change_q90_N']:.4f} | "
                f"{row['positive_change_fraction']:.3%} / {row['positive_change_mean_N']:.4f} | "
                f"{row['negative_change_fraction']:.3%} / "
                f"{row['negative_change_magnitude_mean_N']:.4f} |"
            )
    variation_rows = [
        row
        for row in physical
        if row["scope"] == "dataset_pooled"
        and row["analysis"] == "window_variability"
    ]
    participant_macro_variation = [
        row
        for row in physical
        if row["scope"] == "participant_episode_macro"
        and row["analysis"] == "window_variability"
    ]
    lines.extend(
        [
            "",
            "### Within-window variability",
            "",
            "Window length refers to measured samples within one valid segment, not forecast horizon.",
            "",
            "| Window frames | Valid windows | Mean range (N) | Mean within-window SD (N) | Range ≥0.05 N | Range ≥0.1 N | Participant-macro range ≥0.05 N range |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in variation_rows:
        length = row["window_frames"]
        macro_values = [
            item["range_ge_0_05N_fraction"]
            for item in participant_macro_variation
            if item["window_frames"] == length
            and item["range_ge_0_05N_fraction"] is not None
        ]
        participant_range = (
            f"{min(macro_values):.3%}–{max(macro_values):.3%}"
            if macro_values
            else "NA"
        )
        lines.append(
            f"| {length} | {row['window_count']} | {row['range_mean_N']:.4f} | "
            f"{row['std_mean_N']:.4f} | {row['range_ge_0_05N_fraction']:.3%} | "
            f"{row['range_ge_0_1N_fraction']:.3%} | {participant_range} |"
        )
    participant_retention = [
        row for row in participant_coverage if row["scope"] == "participant"
    ]
    lines.extend(
        [
            "",
            "### Participant retention in common support",
            "",
            "All 434 episodes and seven participants retain candidate support. This table shows the range across participants for common support divided by each candidate's natural support; exact episode counts are in `participant_coverage.parquet`.",
            "",
            "| Task | Per-participant common-support retention range |",
            "|---|---:|",
        ]
    )
    for task_id in ("ref_h09_w09", "h18_w09", "h30_w09", "h09_w01", "h09_w03"):
        values = [
            row["common_cutoff_count"] / row["physical_cutoff_count"]
            for row in participant_retention
            if row["task_id"] == task_id and row["physical_cutoff_count"]
        ]
        lines.append(
            f"| {task_id} | {min(values):.3%}–{max(values):.3%} |"
            if values
            else f"| {task_id} | NA |"
        )
    lines.extend(
        [
            "",
            "## Aggregation information loss for H=9",
            "",
            "The per-cutoff table stores W=1/3/9 targets and future-window min/max/range/SD, peak-to-mean difference, endpoint change, and total absolute variation. These trajectory properties are descriptive and are not inference inputs.",
            "",
            "A deterministic example-pair rule groups same-episode windows by the nearest 0.1 N W=9 mean bin, takes the within-bin minimum- and maximum-range windows, then retains pairs in stable hash order. The examples demonstrate information loss without manual cherry-picking; they are not population-level estimates.",
            "",
            f"Algorithmically selected similar-mean example pairs: {len(pairs)} episodes have a qualifying pair; see `trajectory_examples.parquet`.",
            "",
            "| Example pair | W=9 mean difference (N) | Low-range trajectory range (N) | High-range trajectory range (N) |",
            "|---|---:|---:|---:|",
        ]
    )
    for index, row in enumerate(pairs[:5], start=1):
        lines.append(
            f"| {index} | {row['target_mean_difference_N']:.4f} | "
            f"{row['low_range_N']:.4f} | {row['high_range_N']:.4f} |"
        )
    feature_arrays = {
        name: np.asarray([row[name] for row in aggregation], dtype=np.float64)
        for name in (
            "target_w01_N",
            "target_w03_N",
            "target_w09_N",
            "range_N",
            "std_N",
            "within_window_absolute_variation_N",
        )
    }
    lines.extend(
        [
            "",
            (
                "Across the natural H=9 support, pooled mean targets for W=1/3/9 are "
                f"{feature_arrays['target_w01_N'].mean():.4f}/"
                f"{feature_arrays['target_w03_N'].mean():.4f}/"
                f"{feature_arrays['target_w09_N'].mean():.4f} N. W=9 trajectory range averages "
                f"{feature_arrays['range_N'].mean():.4f} N (90th percentile "
                f"{np.quantile(feature_arrays['range_N'], 0.9):.4f} N); within-window SD averages "
                f"{feature_arrays['std_N'].mean():.4f} N and total absolute variation averages "
                f"{feature_arrays['within_window_absolute_variation_N'].mean():.4f} N. Episode and participant rows remain available for heterogeneity checks."
            ),
        ]
    )
    lines.extend(
        [
            "",
            "## Common support and comparison guidance",
            "",
            "The common cutoff set uses the same 16-frame history for every task; target starts are strictly after the cutoff and follow each task's H/W definition. Candidate task support is also saved in `candidate_support.parquet` so T1.1 can materialize task manifests without reopening pressure grids.",
            "",
            "H=18/H=30 support loss comes from the additional future frames required within the same valid segment. No interpolation, padding, or cross-episode target construction was used. Nominal 30 Hz frame conversions are approximate dataset descriptors, not timestamp-verified timing.",
            "",
            "## Limitations",
            "",
            "- The audit inherits Stage 0's published load conversion (raw Sensel counts summed and divided by 1736). This is the published aggregate mat load, not independently calibrated absolute force.",
            "- The local subset has seven development participants only; no final-test population exists here.",
            "- No timestamp-level synchronization residual is available, so millisecond precision is not claimed.",
            "- Sequence names are preserved as opaque identifiers. No inferred task taxonomy or contact/event labels are used.",
            "- The proposed feasibility thresholds are transparent advisory criteria defined for T1.0; scientific interpretation should also consider the full support and composition tables.",
            "- No E1 prediction, model score, or downstream experiment informed task classification.",
            "",
        ]
    )
    return "\n".join(lines)


def run_t1_temporal_audit(
    project_root: str | Path,
    config_path: str | Path = "configs/experiments/t1_0_temporal_audit.yaml",
) -> dict[str, Any]:
    """Build the T1.0 audit from existing Stage 0 products without mutation."""
    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config_bytes = config_file.read_bytes()
    config = yaml.safe_load(config_bytes)
    preprocessed = root / "01_preprocessed"
    sample_root = root / "02_benchmark_samples"
    splits_path = sample_root / "splits.json"
    forecast_path = sample_root / "forecast_manifest.parquet"
    stage0_protocol_path = preprocessed / "protocol.json"
    split_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    roles = _roles(split_doc)
    tasks = config["tasks"]
    history_frames = int(config["observation"]["history_frames"])
    expected_segments: dict[tuple[str, str], list[np.ndarray]] = {}
    labels_by_episode: dict[tuple[str, str], dict[int, float]] = {}
    locations_by_episode: dict[tuple[str, str], dict[int, tuple[int, int]]] = {}
    all_candidate_rows = []
    candidate_by_task: dict[str, dict[tuple[str, str, int], dict[str, Any]]] = {
        task["task_id"]: {} for task in tasks
    }
    for frame_path in sorted((preprocessed / "frames").glob("p_*/*.parquet")):
        participant = frame_path.parent.name
        sequence = frame_path.stem
        label_path = preprocessed / "labels" / participant / f"{sequence}.parquet"
        segment_frames, segments, labels, locations = _segment_sequence(
            participant, sequence, frame_path, label_path
        )
        expected_segments[(participant, sequence)] = segments
        labels_by_episode[(participant, sequence)] = labels
        locations_by_episode[(participant, sequence)] = locations
        rows, task_rows = _candidate_rows(
            participant,
            sequence,
            segment_frames,
            labels,
            locations,
            history_frames,
            tasks,
            roles[participant],
        )
        all_candidate_rows.extend(rows)
        for task_id, mapping in task_rows.items():
            overlap = set(candidate_by_task[task_id]) & set(mapping)
            if overlap:
                raise RuntimeError(f"duplicate physical cutoff in candidate support: {task_id}")
            candidate_by_task[task_id].update(mapping)

    # Verify reference support and target values against the frozen Stage 0 manifest.
    reference_manifest = []
    reference_columns = [
        "participant",
        "sequence",
        "cutoff_frame",
        "history_start_frame",
        "history_end_frame",
        "target_force_N",
        "fold_id",
        "split",
    ]
    manifest_file = pq.ParquetFile(forecast_path)
    for batch in manifest_file.iter_batches(batch_size=100_000, columns=reference_columns):
        reference_manifest.extend(batch.to_pylist())
    reference_map = {}
    for row in reference_manifest:
        key = (row["participant"], row["sequence"], int(row["cutoff_frame"]))
        reference_map.setdefault(key, row)
        if row["fold_id"] in roles[row["participant"]]["train_fold_ids"] + [
            roles[row["participant"]]["validation_fold_id"],
            roles[row["participant"]]["calibration_fold_id"],
        ]:
            expected_split = split_doc["folds"][
                int(row["fold_id"].split("_")[-1])
            ]["assignments"][row["participant"]]
            if row["split"] != expected_split:
                raise RuntimeError("Stage 0 fold role mismatch in reference manifest")
    reference = candidate_by_task["ref_h09_w09"]
    if set(reference) != set(reference_map):
        missing = len(set(reference_map) - set(reference))
        extra = len(set(reference) - set(reference_map))
        raise RuntimeError(f"reference support mismatch against Stage 0: missing={missing}, extra={extra}")
    max_target_delta = max(
        abs(reference[key]["target_force_N"] - float(row["target_force_N"]))
        for key, row in reference_map.items()
    )
    tolerance = 1.0e-10
    if max_target_delta > tolerance:
        raise RuntimeError(f"(9,9) target differs from Stage 0 reference: {max_target_delta}")

    common_keys = common_support_keys(candidate_by_task)
    reference_keys = set(reference)
    task_counts = []
    episode_coverage_rows = []
    participant_counts: dict[str, dict[str, int]] = defaultdict(dict)
    for task in tasks:
        task_id = task["task_id"]
        mapping = candidate_by_task[task_id]
        participants = {key[0] for key in mapping}
        episodes = {(key[0], key[1]) for key in mapping}
        task_counts.append(
            {
                **task,
                "physical_cutoff_count": len(mapping),
                "fold_expanded_manifest_rows": len(mapping) * len(split_doc["folds"]),
                "episode_count": len(episodes),
                "participant_count": len(participants),
                "reference_retention_fraction": len(mapping) / len(reference_keys),
                "reference_cutoffs_lost": len(reference_keys - set(mapping)),
                "common_support_count": len(common_keys),
                "common_support_retention_fraction": len(common_keys) / len(mapping),
                "common_support_fraction_of_reference": len(common_keys) / len(reference_keys),
            }
        )
        for participant in split_doc["participants"]:
            participant_keys = [key for key in mapping if key[0] == participant]
            participant_counts[participant][task_id] = len(participant_keys)
            participant_episodes = {(key[0], key[1]) for key in participant_keys}
            episode_coverage_rows.append(
                {
                    "task_id": task_id,
                    "scope": "participant",
                    "participant": participant,
                    "sequence": None,
                    "physical_cutoff_count": len(participant_keys),
                    "fold_expanded_manifest_rows": len(participant_keys) * 7,
                    "episode_count": len(participant_episodes),
                    "validation_fold_id": roles[participant]["validation_fold_id"],
                    "calibration_fold_id": roles[participant]["calibration_fold_id"],
                    "common_cutoff_count": sum(key in common_keys for key in participant_keys),
                }
            )
        episode_groups: dict[tuple[str, str], list[tuple[str, str, int]]] = defaultdict(list)
        for key in mapping:
            episode_groups[(key[0], key[1])].append(key)
        for (participant, sequence), keys in sorted(episode_groups.items()):
            episode_coverage_rows.append(
                {
                    "task_id": task_id,
                    "scope": "episode",
                    "participant": participant,
                    "sequence": sequence,
                    "physical_cutoff_count": len(keys),
                    "fold_expanded_manifest_rows": len(keys) * 7,
                    "episode_count": 1,
                    "validation_fold_id": roles[participant]["validation_fold_id"],
                    "calibration_fold_id": roles[participant]["calibration_fold_id"],
                    "common_cutoff_count": sum(key in common_keys for key in keys),
                }
            )

    # Common support has one physical row with all target values and role metadata.
    common_rows = []
    for key in sorted(common_keys):
        base = reference_map[key]
        reference_source = reference[key]
        common_rows.append(
            {
                "participant": key[0],
                "sequence": key[1],
                "cutoff_frame": key[2],
                "history_start_frame": base["history_start_frame"],
                "history_end_frame": base["history_end_frame"],
                "source_ref": reference_source["source_ref"],
                "validation_fold_id": roles[key[0]]["validation_fold_id"],
                "calibration_fold_id": roles[key[0]]["calibration_fold_id"],
                "train_fold_ids": roles[key[0]]["train_fold_ids"],
                "fold_reference_count": 7,
                **{
                    f"{task_id}_target_N": candidate_by_task[task_id][key]["target_force_N"]
                    for task_id in candidate_by_task
                },
                **{
                    f"{task_id}_target_start_frame": candidate_by_task[task_id][key]["target_start_frame"]
                    for task_id in candidate_by_task
                },
                **{
                    f"{task_id}_target_end_frame": candidate_by_task[task_id][key]["target_end_frame"]
                    for task_id in candidate_by_task
                },
            }
        )

    stats_rows = _statistics_rows(candidate_by_task, common_keys)
    physical_rows = _physical_rows(
        expected_segments,
        list(map(int, config["analysis"]["autocorrelation_lags_frames"])),
        list(map(int, config["analysis"]["variability_window_lengths_frames"])),
    )
    aggregation_rows, trajectory_pairs = _aggregation_rows(
        reference, labels_by_episode
    )
    example_count = int(config["analysis"]["trajectory_example_count"])
    trajectory_pairs = trajectory_pairs[:example_count]

    proposed = config["feasibility_criteria_proposed_for_T1_0"]
    classifications = {}
    for row in task_counts:
        participants = row["participant_count"]
        episode_retention = row["episode_count"] / len(expected_segments)
        cutoff_retention = row["reference_retention_fraction"]
        common_retention = row["common_support_retention_fraction"]
        objective_failures = 0
        if (
            participants >= proposed["supported"]["min_participants"]
            and episode_retention >= proposed["supported"]["min_reference_episode_retention"]
            and cutoff_retention >= proposed["supported"]["min_reference_cutoff_retention"]
            and common_retention >= proposed["supported"]["min_common_support_retention"]
            and objective_failures == 0
        ):
            status = "supported"
        elif (
            participants >= proposed["limited"]["min_participants"]
            and episode_retention >= proposed["limited"]["min_reference_episode_retention"]
            and cutoff_retention >= proposed["limited"]["min_reference_cutoff_retention"]
            and objective_failures == 0
        ):
            status = "limited"
        else:
            status = "unsupported"
        row["episode_retention_fraction"] = episode_retention
        row["objective_validity_failures"] = objective_failures
        row["feasibility_status"] = status
        classifications[row["task_id"]] = status

    output_root = root / config["output"]["artifact_root"]
    output_root.mkdir(parents=True, exist_ok=True)
    _write_table(output_root / "horizon_coverage.parquet", task_counts)
    _write_table(output_root / "participant_coverage.parquet", episode_coverage_rows)
    _write_table(output_root / "target_statistics.parquet", stats_rows)
    _write_table(output_root / "physical_timescales.parquet", physical_rows)
    _write_table(output_root / "aggregation_loss.parquet", aggregation_rows)
    _write_table(output_root / "common_support.parquet", common_rows)
    _write_table(output_root / "candidate_support.parquet", all_candidate_rows)
    _write_table(output_root / "trajectory_examples.parquet", trajectory_pairs)
    _write_table(
        output_root / "participant_retention.parquet",
        [
            {
                "participant": participant,
                "task_id": task["task_id"],
                "physical_cutoff_count": participant_counts[participant][task["task_id"]],
                "reference_cutoff_count": participant_counts[participant]["ref_h09_w09"],
                "retention_fraction": participant_counts[participant][task["task_id"]]
                / participant_counts[participant]["ref_h09_w09"],
            }
            for task in tasks
            for participant in split_doc["participants"]
        ],
    )

    inputs = [
        stage0_protocol_path,
        preprocessed / "sequence_manifest.parquet",
        splits_path,
        forecast_path,
        config_file,
    ]
    input_hashes = {path.relative_to(root).as_posix(): _sha256(path) for path in inputs}
    frame_label_hashes = {}
    for kind in ("frames", "labels"):
        for path in sorted((preprocessed / kind).glob("p_*/*.parquet")):
            frame_label_hashes[path.relative_to(root).as_posix()] = _sha256(path)
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    implementation_hash = _sha256(Path(__file__).resolve())
    audit_id = audit_content_hash(
        config_hash, input_hashes, frame_label_hashes, implementation_hash
    )
    candidates_json = {
        "schema_version": config["schema_version"],
        "tasks": [
            {
                **row,
                "formula": "mean(F_pub(t+H-W+1 .. t+H))",
                "target_start_offset": row["horizon_frames"] - row["window_frames"] + 1,
                "target_end_offset": row["horizon_frames"],
                "nominal_seconds_at_30_Hz": row["horizon_frames"] / 30.0,
                "interpretation": "descriptive forecast offset; timestamps/sync precision unavailable",
            }
            for row in task_counts
        ],
        "common_support_physical_cutoffs": len(common_keys),
        "common_support_reference_retention": len(common_keys) / len(reference_keys),
        "feasibility_criteria": proposed,
        "feasibility_status_by_task": classifications,
        "category_note": "Sequence names are treated as opaque IDs; no inferred task taxonomy is used.",
    }
    (output_root / "candidate_tasks.json").write_text(
        json.dumps(candidates_json, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = _summary_report(
        task_counts,
        episode_coverage_rows,
        stats_rows,
        physical_rows,
        aggregation_rows,
        trajectory_pairs,
        classifications,
        len(common_keys),
        len(reference_keys),
        config,
    )
    report_path = output_root / "audit_report.md"
    report_path.write_text(report, encoding="utf-8")
    doc_path = root / "docs/t1/t1_temporal_audit.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(report, encoding="utf-8")
    manifest = {
        "audit_id": config["audit_id"],
        "audit_content_hash": audit_id,
        "status": "complete",
        "raw_data_read": False,
        "stage0_modified": False,
        "e1_artifacts_modified": False,
        "models_trained_or_scored": False,
        "dataset_version": config["dataset"]["version"],
        "conversion_version": config["dataset"]["label_conversion"],
        "software_version": __version__,
        "implementation_sha256": implementation_hash,
        "config_path": config_file.relative_to(root).as_posix(),
        "config_sha256": config_hash,
        "input_hashes": input_hashes,
        "frame_and_label_hashes": frame_label_hashes,
        "reference_manifest_physical_cutoffs": len(reference_keys),
        "reference_manifest_fold_expanded_rows": manifest_file.metadata.num_rows,
        "common_support_physical_cutoffs": len(common_keys),
        "reference_target_max_abs_error_N": max_target_delta,
        "reference_target_tolerance_N": tolerance,
        "participant_count": len(split_doc["participants"]),
        "episode_count": len(expected_segments),
        "outputs": [
            f"{config['output']['artifact_root']}/candidate_tasks.json",
            f"{config['output']['artifact_root']}/horizon_coverage.parquet",
            f"{config['output']['artifact_root']}/participant_coverage.parquet",
            f"{config['output']['artifact_root']}/participant_retention.parquet",
            f"{config['output']['artifact_root']}/target_statistics.parquet",
            f"{config['output']['artifact_root']}/physical_timescales.parquet",
            f"{config['output']['artifact_root']}/aggregation_loss.parquet",
            f"{config['output']['artifact_root']}/common_support.parquet",
            f"{config['output']['artifact_root']}/candidate_support.parquet",
            f"{config['output']['artifact_root']}/trajectory_examples.parquet",
            f"{config['output']['artifact_root']}/audit_report.md",
            "docs/t1/t1_temporal_audit.md",
        ],
    }
    manifest["output_hashes"] = {
        relative_path: {
            "sha256": _sha256(root / relative_path),
            "bytes": (root / relative_path).stat().st_size,
        }
        for relative_path in manifest["outputs"]
    }
    (output_root / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/experiments/t1_0_temporal_audit.yaml")
    args = parser.parse_args()
    result = run_t1_temporal_audit(args.project_root, args.config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
