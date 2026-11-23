"""Minimal batch distribution contract for probabilistic regression."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import erf, erfc, pi, sqrt
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _normal_cdf_array(values: FloatArray) -> FloatArray:
    """Normal CDF with fast central values and accurate representable tails."""
    values = np.asarray(values, dtype=np.float64)
    absolute = np.abs(values) / sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * absolute)
    polynomial = (
        (
            (
                (1.061405429 * t - 1.453152027) * t
                + 1.421413741
            )
            * t
            - 0.284496736
        )
        * t
        + 0.254829592
    ) * t
    erf_approximation = 1.0 - polynomial * np.exp(-np.square(absolute))
    erf_approximation = np.copysign(erf_approximation, values)
    output = 0.5 * (1.0 + erf_approximation)
    # The polynomial approximation is fast for the bulk metrics but loses the
    # very small tail probabilities needed by adaptive extreme quantiles.
    tail = np.abs(values) > 5.0
    if np.any(tail):
        output[tail] = np.fromiter(
            (0.5 * erfc(-float(value) / sqrt(2.0)) for value in values[tail]),
            dtype=np.float64,
            count=int(np.count_nonzero(tail)),
        )
    return output


def _normal_survival_array(values: FloatArray) -> FloatArray:
    """Normal survival function without cancellation in the positive tail."""
    values = np.asarray(values, dtype=np.float64)
    output = 1.0 - _normal_cdf_array(values)
    tail = values > 5.0
    if np.any(tail):
        output[tail] = np.fromiter(
            (0.5 * erfc(float(value) / sqrt(2.0)) for value in values[tail]),
            dtype=np.float64,
            count=int(np.count_nonzero(tail)),
        )
    return output


def _gaussian_absolute_expectation(offset: FloatArray, scale: FloatArray) -> FloatArray:
    standardized = offset / scale
    density = np.exp(-0.5 * np.square(standardized)) / sqrt(2.0 * pi)
    return 2.0 * scale * density + offset * (
        2.0 * _normal_cdf_array(standardized) - 1.0
    )


class PredictiveDistribution(ABC):
    """One scalar predictive distribution per input observation."""

    @property
    @abstractmethod
    def mean(self) -> FloatArray:
        """Predictive means with shape ``(n,)``."""

    @property
    @abstractmethod
    def variance(self) -> FloatArray:
        """Predictive variances with shape ``(n,)``."""

    @property
    @abstractmethod
    def median(self) -> FloatArray:
        """Predictive medians with shape ``(n,)``."""

    @abstractmethod
    def log_prob(self, values: npt.ArrayLike) -> FloatArray:
        """Log density for one target per prediction."""

    @abstractmethod
    def quantile(self, probability: float) -> FloatArray:
        """Marginal quantile for each prediction."""

    @abstractmethod
    def cdf(self, values: npt.ArrayLike) -> FloatArray:
        """Marginal cumulative probability for each prediction."""

    @abstractmethod
    def sample(self, count: int, *, seed: int | None = None) -> FloatArray:
        """Draw samples with shape ``(count, n)``."""

    @abstractmethod
    def crps(self, values: npt.ArrayLike) -> FloatArray:
        """Continuous ranked probability score per prediction."""

    @property
    def size(self) -> int:
        return int(self.mean.size)


@dataclass(frozen=True)
class NormalDistribution(PredictiveDistribution):
    """Independent univariate normal predictions for a batch."""

    location: npt.ArrayLike
    scale: npt.ArrayLike

    def __post_init__(self) -> None:
        location = np.asarray(self.location, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        if location.ndim != 1 or scale.ndim != 1 or location.shape != scale.shape:
            raise ValueError("normal location and scale must be matching one-dimensional arrays")
        if not np.isfinite(location).all() or not np.isfinite(scale).all():
            raise ValueError("normal parameters must be finite")
        if np.any(scale <= 0):
            raise ValueError("normal scale must be positive")
        object.__setattr__(self, "location", location)
        object.__setattr__(self, "scale", scale)

    @property
    def mean(self) -> FloatArray:
        return self.location

    @property
    def variance(self) -> FloatArray:
        return np.square(self.scale)

    @property
    def median(self) -> FloatArray:
        return self.location

    def _targets(self, values: npt.ArrayLike) -> FloatArray:
        targets = np.asarray(values, dtype=np.float64)
        if targets.ndim == 0:
            targets = np.full(self.mean.shape, float(targets), dtype=np.float64)
        if targets.shape != self.mean.shape or not np.isfinite(targets).all():
            raise ValueError("targets must be finite and match the prediction batch shape")
        return targets

    def log_prob(self, values: npt.ArrayLike) -> FloatArray:
        targets = self._targets(values)
        standardized = (targets - self.location) / self.scale
        return -0.5 * np.square(standardized) - np.log(self.scale) - 0.5 * np.log(
            2.0 * np.pi
        )

    def quantile(self, probability: float) -> FloatArray:
        if not 0.0 < probability < 1.0:
            raise ValueError("quantile probability must be strictly between zero and one")
        z_score = NormalDist().inv_cdf(probability)
        return self.location + z_score * self.scale

    def cdf(self, values: npt.ArrayLike) -> FloatArray:
        standardized = (self._targets(values) - self.location) / (self.scale * sqrt(2.0))
        return np.fromiter(
            (0.5 * (1.0 + erf(float(value))) for value in standardized),
            dtype=np.float64,
            count=self.size,
        )

    def sample(self, count: int, *, seed: int | None = None) -> FloatArray:
        if count <= 0:
            raise ValueError("sample count must be positive")
        generator = np.random.default_rng(seed)
        return generator.normal(self.location, self.scale, size=(count, self.size))

    def crps(self, values: npt.ArrayLike) -> FloatArray:
        targets = self._targets(values)
        standardized = (targets - self.location) / self.scale
        cdf = np.fromiter(
            (0.5 * (1.0 + erf(float(value) / sqrt(2.0))) for value in standardized),
            dtype=np.float64,
            count=self.size,
        )
        density = np.exp(-0.5 * np.square(standardized)) / sqrt(2.0 * pi)
        scores = self.scale * (
            standardized * (2.0 * cdf - 1.0) + 2.0 * density - 1.0 / sqrt(pi)
        )
        if not np.isfinite(scores).all() or np.any(scores < -1e-12):
            raise RuntimeError("normal CRPS produced an invalid score")
        return np.maximum(scores, 0.0)


@dataclass(frozen=True)
class GaussianMixtureDistribution(PredictiveDistribution):
    """A fixed-size univariate Gaussian mixture for every batch item."""

    weights: npt.ArrayLike
    component_locations: npt.ArrayLike
    component_scales: npt.ArrayLike

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=np.float64)
        locations = np.asarray(self.component_locations, dtype=np.float64)
        scales = np.asarray(self.component_scales, dtype=np.float64)
        if (
            weights.ndim != 2
            or weights.shape != locations.shape
            or weights.shape != scales.shape
            or weights.shape[1] < 1
        ):
            raise ValueError("GMM parameters must share a non-empty [N,K] shape")
        if not (
            np.isfinite(weights).all()
            and np.isfinite(locations).all()
            and np.isfinite(scales).all()
        ):
            raise ValueError("GMM parameters must be finite")
        if np.any(weights < 0) or np.any(scales <= 0):
            raise ValueError("GMM weights must be nonnegative and scales positive")
        if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-8, rtol=1e-8):
            raise ValueError("GMM weights must sum to one for every prediction")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "component_locations", locations)
        object.__setattr__(self, "component_scales", scales)

    @property
    def components(self) -> int:
        return int(self.weights.shape[1])

    @property
    def mean(self) -> FloatArray:
        return np.sum(self.weights * self.component_locations, axis=1)

    @property
    def variance(self) -> FloatArray:
        second_moment = np.sum(
            self.weights
            * (np.square(self.component_scales) + np.square(self.component_locations)),
            axis=1,
        )
        return np.maximum(second_moment - np.square(self.mean), 0.0)

    @property
    def median(self) -> FloatArray:
        return self.quantile(0.5)

    def _targets(self, values: npt.ArrayLike) -> FloatArray:
        targets = np.asarray(values, dtype=np.float64)
        if targets.ndim == 0:
            targets = np.full(self.mean.shape, float(targets), dtype=np.float64)
        if targets.shape != self.mean.shape or not np.isfinite(targets).all():
            raise ValueError("targets must be finite and match the GMM batch shape")
        return targets

    def log_prob(self, values: npt.ArrayLike) -> FloatArray:
        targets = self._targets(values)[:, None]
        standardized = (targets - self.component_locations) / self.component_scales
        with np.errstate(divide="ignore"):
            component_log_prob = (
                np.log(self.weights)
                - 0.5 * np.square(standardized)
                - np.log(self.component_scales)
                - 0.5 * np.log(2.0 * np.pi)
            )
        maximum = np.max(component_log_prob, axis=1, keepdims=True)
        output = maximum[:, 0] + np.log(
            np.sum(np.exp(component_log_prob - maximum), axis=1)
        )
        if not np.isfinite(output).all():
            raise RuntimeError("GMM log probability produced a non-finite value")
        return output

    def cdf(self, values: npt.ArrayLike) -> FloatArray:
        targets = self._targets(values)[:, None]
        standardized = (targets - self.component_locations) / self.component_scales
        return np.sum(self.weights * _normal_cdf_array(standardized), axis=1)

    def _survival(self, values: npt.ArrayLike) -> FloatArray:
        targets = self._targets(values)[:, None]
        standardized = (targets - self.component_locations) / self.component_scales
        return np.sum(self.weights * _normal_survival_array(standardized), axis=1)

    def quantile(self, probability: float) -> FloatArray:
        if not 0.0 < probability < 1.0:
            raise ValueError("quantile probability must be strictly between zero and one")
        minimum_location = np.min(self.component_locations, axis=1)
        maximum_location = np.max(self.component_locations, axis=1)
        maximum_scale = np.max(self.component_scales, axis=1)
        finite_limit = np.finfo(np.float64).max
        expansion_limit = finite_limit / 4.0
        spread = np.minimum(maximum_location - minimum_location, expansion_limit)
        initial_step = np.minimum(np.maximum(maximum_scale, spread), expansion_limit)
        if not np.isfinite(initial_step).all() or np.any(initial_step <= 0):
            raise RuntimeError("GMM quantile could not construct a finite positive step")

        lower = np.maximum(minimum_location - initial_step, -finite_limit)
        upper = np.minimum(maximum_location + initial_step, finite_limit)
        if (
            not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
            or np.any(lower >= upper)
        ):
            raise RuntimeError("GMM quantile initial bounds are not finite and ordered")

        step = initial_step.copy()
        upper_tail = probability > 0.5
        tail_probability = 1.0 - probability

        def below_target(values: FloatArray) -> npt.NDArray[np.bool_]:
            if upper_tail:
                return self._survival(values) > tail_probability
            return self.cdf(values) < probability

        for _ in range(256):
            lower_below = below_target(lower)
            upper_below = below_target(upper)
            need_lower = ~lower_below
            need_upper = upper_below
            if not bool(np.any(need_lower) or np.any(need_upper)):
                break
            next_step = np.minimum(step * 2.0, expansion_limit)
            next_lower = np.maximum(lower - next_step, -finite_limit)
            next_upper = np.minimum(upper + next_step, finite_limit)
            stalled = (need_lower & (next_lower == lower)) | (
                need_upper & (next_upper == upper)
            )
            if np.any(stalled):
                raise RuntimeError(
                    "GMM quantile could not bracket the probability within float64 limits"
                )
            lower = np.where(need_lower, next_lower, lower)
            upper = np.where(need_upper, next_upper, upper)
            step = next_step
        else:
            raise RuntimeError("GMM quantile adaptive bracketing did not converge")

        if np.any(~below_target(lower)) or np.any(below_target(upper)):
            raise RuntimeError("GMM quantile probability is not bracketed")

        absolute_tolerance = 1e-12
        relative_tolerance = 1e-12
        for _ in range(256):
            midpoint = 0.5 * (lower + upper)
            below = below_target(midpoint)
            lower = np.where(below, midpoint, lower)
            upper = np.where(below, upper, midpoint)
            width = upper - lower
            scale = np.maximum(np.maximum(np.abs(lower), np.abs(upper)), 1.0)
            if np.all(width <= absolute_tolerance + relative_tolerance * scale):
                return 0.5 * (lower + upper)
        raise RuntimeError("GMM quantile root finding did not reach its tolerance")

    def sample(self, count: int, *, seed: int | None = None) -> FloatArray:
        if count <= 0:
            raise ValueError("sample count must be positive")
        generator = np.random.default_rng(seed)
        output = np.empty((count, self.size), dtype=np.float64)
        for index in range(self.size):
            components = generator.choice(
                self.components, size=count, p=self.weights[index]
            )
            output[:, index] = generator.normal(
                self.component_locations[index, components],
                self.component_scales[index, components],
            )
        return output

    def crps(self, values: npt.ArrayLike) -> FloatArray:
        targets = self._targets(values)
        first = np.sum(
            self.weights
            * _gaussian_absolute_expectation(
                targets[:, None] - self.component_locations,
                self.component_scales,
            ),
            axis=1,
        )
        location_difference = (
            self.component_locations[:, :, None]
            - self.component_locations[:, None, :]
        )
        pair_scale = np.sqrt(
            np.square(self.component_scales[:, :, None])
            + np.square(self.component_scales[:, None, :])
        )
        pair_weight = self.weights[:, :, None] * self.weights[:, None, :]
        second = 0.5 * np.sum(
            pair_weight
            * _gaussian_absolute_expectation(location_difference, pair_scale),
            axis=(1, 2),
        )
        scores = first - second
        if not np.isfinite(scores).all() or np.any(scores < -1e-7):
            raise RuntimeError("GMM CRPS produced an invalid score")
        return np.maximum(scores, 0.0)
