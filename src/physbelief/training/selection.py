"""Validation aggregation used for checkpoint selection (no torch dependency)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

CHECKPOINT_AGGREGATIONS = frozenset({"window_micro", "episode_macro"})


def checkpoint_aggregation(training_config: Mapping[str, Any]) -> str:
    """Return how Validation CRPS is averaged when selecting checkpoints.

    Frozen E1 protocols predate this key and selected on the window-micro mean,
    so ``window_micro`` stays the default for exact historical reproduction.
    New protocols should declare ``checkpoint_aggregation: episode_macro`` so
    that selection matches the reported sample -> episode aggregation (as E2
    already does with its Energy Score selector).
    """
    value = str(training_config.get("checkpoint_aggregation", "window_micro"))
    if value not in CHECKPOINT_AGGREGATIONS:
        raise ValueError(
            f"unknown checkpoint_aggregation {value!r}; "
            f"expected one of {sorted(CHECKPOINT_AGGREGATIONS)}"
        )
    return value


def episode_macro_mean(
    values: Sequence[float] | np.ndarray,
    participants: Sequence[str],
    sequences: Sequence[str],
) -> float:
    """Average rows within each (participant, sequence) episode, then episodes equally."""
    scores = np.asarray(values, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("episode macro mean needs a non-empty one-dimensional score vector")
    if len(participants) != scores.size or len(sequences) != scores.size:
        raise ValueError("episode identities must align with scores")
    if not np.isfinite(scores).all():
        raise ValueError("episode macro mean received non-finite scores")
    sums: dict[tuple[str, str], float] = {}
    counts: dict[tuple[str, str], int] = {}
    for score, key in zip(scores.tolist(), zip(participants, sequences, strict=True), strict=True):
        sums[key] = sums.get(key, 0.0) + score
        counts[key] = counts.get(key, 0) + 1
    return float(np.mean([sums[key] / counts[key] for key in sorted(sums)]))
