"""Evaluation result and evaluator contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from physbelief.models import PredictiveDistribution


@dataclass(frozen=True)
class EvaluationResult:
    count: int
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class AggregatedMetric:
    """Unweighted summary across participant-independent fold results."""

    mean: float
    sample_std: float
    standard_error: float
    folds: int


def aggregate_results(
    fold_results: Mapping[str, EvaluationResult],
) -> Mapping[str, AggregatedMetric]:
    """Aggregate identical metric sets across folds without pooling participants."""
    if not fold_results:
        raise ValueError("at least one fold result is required")
    metric_sets = {frozenset(result.metrics) for result in fold_results.values()}
    if len(metric_sets) != 1:
        raise ValueError("all folds must provide the same metric names")
    metric_names = next(iter(metric_sets))
    output: dict[str, AggregatedMetric] = {}
    for name in sorted(metric_names):
        values = np.asarray(
            [result.metrics[name] for result in fold_results.values()], dtype=np.float64
        )
        if not np.isfinite(values).all():
            raise ValueError(f"metric {name!r} contains non-finite fold values")
        sample_std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        output[name] = AggregatedMetric(
            mean=float(np.mean(values)),
            sample_std=sample_std,
            standard_error=sample_std / float(np.sqrt(values.size)),
            folds=int(values.size),
        )
    return output


class Evaluator(ABC):
    @abstractmethod
    def evaluate(
        self, predictions: PredictiveDistribution, targets: Sequence[float]
    ) -> EvaluationResult:
        """Evaluate one aligned prediction and target batch."""
