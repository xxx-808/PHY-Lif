"""Core deterministic and probabilistic scalar-regression metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from physbelief.models import PredictiveDistribution

from .base import EvaluationResult, Evaluator


@dataclass(frozen=True)
class ProbabilisticRegressionEvaluator(Evaluator):
    interval_probabilities: tuple[float, ...] = (0.5, 0.8, 0.9)

    def __post_init__(self) -> None:
        if not self.interval_probabilities or any(
            not 0.0 < probability < 1.0 for probability in self.interval_probabilities
        ):
            raise ValueError("interval probabilities must be between zero and one")
        if len(set(self.interval_probabilities)) != len(self.interval_probabilities):
            raise ValueError("interval probabilities must be unique")

    def evaluate(
        self, predictions: PredictiveDistribution, targets: Sequence[float]
    ) -> EvaluationResult:
        values = np.asarray(targets, dtype=np.float64)
        if values.ndim != 1 or values.size != predictions.size:
            raise ValueError("targets must be one-dimensional and aligned with predictions")
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("targets must be a non-empty finite batch")
        mean_errors = predictions.mean - values
        median_errors = predictions.median - values
        metrics = {
            "crps": float(np.mean(predictions.crps(values))),
            "mae": float(np.mean(np.abs(median_errors))),
            "rmse": float(np.sqrt(np.mean(np.square(mean_errors)))),
            "mean_nll": float(-np.mean(predictions.log_prob(values))),
            "mean_negative_mass": float(np.mean(predictions.cdf(0.0))),
        }
        for probability in self.interval_probabilities:
            interval_alpha = 1.0 - probability
            lower = predictions.quantile(interval_alpha / 2.0)
            upper = predictions.quantile(1.0 - interval_alpha / 2.0)
            below = values < lower
            above = values > upper
            interval_score = (
                upper
                - lower
                + (2.0 / interval_alpha) * (lower - values) * below
                + (2.0 / interval_alpha) * (values - upper) * above
            )
            suffix = f"{probability:g}"
            metrics[f"coverage_{suffix}"] = float(
                np.mean((values >= lower) & (values <= upper))
            )
            metrics[f"mean_interval_width_{suffix}"] = float(np.mean(upper - lower))
            metrics[f"interval_score_{suffix}"] = float(np.mean(interval_score))
        return EvaluationResult(
            count=int(values.size),
            metrics=metrics,
        )
