"""Low-capacity probabilistic post-processing fit only on Calibration data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physbelief.models import NormalDistribution, PredictiveDistribution

from .contracts import ProbabilisticCalibrator


@dataclass
class GaussianDispersionCalibrator(ProbabilisticCalibrator):
    minimum_factor: float = 0.05
    maximum_factor: float = 20.0
    factor: float | None = None

    def fit(
        self, predictions: PredictiveDistribution, targets: np.ndarray
    ) -> GaussianDispersionCalibrator:
        if not isinstance(predictions, NormalDistribution):
            raise TypeError("Gaussian dispersion calibration needs NormalDistribution")
        values = np.asarray(targets, dtype=np.float64)
        if values.shape != predictions.mean.shape or not np.isfinite(values).all():
            raise ValueError("calibration targets must align with predictions")
        standardized_square = np.square(
            (values - predictions.location) / predictions.scale
        )
        factor = float(np.sqrt(np.mean(standardized_square)))
        self.factor = float(np.clip(factor, self.minimum_factor, self.maximum_factor))
        return self

    def apply(self, predictions: PredictiveDistribution) -> PredictiveDistribution:
        if self.factor is None:
            raise RuntimeError("calibrator has not been fit")
        if not isinstance(predictions, NormalDistribution):
            raise TypeError("Gaussian dispersion calibration needs NormalDistribution")
        return NormalDistribution(predictions.location, predictions.scale * self.factor)
