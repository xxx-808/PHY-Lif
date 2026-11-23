"""Independent reference CRPS calculations for the T1.2.5 audit.

This module deliberately does not call ``PredictiveDistribution.crps`` or any
production scoring helper.  It provides the Gaussian and Gaussian-mixture
closed forms plus a distribution-family-independent adaptive CDF integral.
"""

from __future__ import annotations

from math import pi, sqrt
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.special import erf, ndtr

FloatArray = NDArray[np.float64]


def _validate_positive_finite(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive")
    return array


def _absolute_normal_expectation(offset: ArrayLike, scale: ArrayLike) -> FloatArray:
    """Return E|N(offset, scale**2)| using the absolute-value identity."""
    delta, sigma = np.broadcast_arrays(
        np.asarray(offset, dtype=np.float64),
        _validate_positive_finite(scale, "scale"),
    )
    z = np.abs(delta) / sigma
    return np.abs(delta) * erf(z / sqrt(2.0)) + sigma * sqrt(2.0 / pi) * np.exp(
        -0.5 * np.square(z)
    )


def gaussian_crps_independent(
    location: ArrayLike, scale: ArrayLike, target: ArrayLike
) -> FloatArray:
    """Gaussian CRPS in the supplied physical units, with scale as SD."""
    mu = np.asarray(location, dtype=np.float64)
    sigma = _validate_positive_finite(scale, "scale")
    y = np.asarray(target, dtype=np.float64)
    if not np.isfinite(mu).all() or not np.isfinite(y).all():
        raise ValueError("location and target must be finite")
    mu, sigma, y = np.broadcast_arrays(mu, sigma, y)
    result = _absolute_normal_expectation(y - mu, sigma) - sigma / sqrt(pi)
    if not np.isfinite(result).all() or np.any(result < -1e-12):
        raise ArithmeticError("independent Gaussian CRPS is not finite/nonnegative")
    return np.maximum(result, 0.0)


def gaussian_mixture_crps_independent(
    weights: ArrayLike,
    locations: ArrayLike,
    scales: ArrayLike,
    target: ArrayLike,
) -> FloatArray:
    """Gaussian-mixture CRPS via the independent absolute-expectation identity.

    Parameters are shaped ``(..., K)`` and target has the broadcastable leading
    shape.  Every component cross term is included.
    """
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(locations, dtype=np.float64)
    sigma = _validate_positive_finite(scales, "component scales")
    y = np.asarray(target, dtype=np.float64)
    if w.ndim < 1 or mu.shape != w.shape or sigma.shape != w.shape:
        raise ValueError("mixture weights, locations, and scales must share (..., K) shape")
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("mixture weights must be finite and nonnegative")
    if not np.isfinite(mu).all() or not np.isfinite(y).all():
        raise ValueError("mixture locations and targets must be finite")
    if not np.allclose(np.sum(w, axis=-1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("mixture weights must sum to one")

    lead_shape = np.broadcast_shapes(w.shape[:-1], y.shape)
    w = np.broadcast_to(w, (*lead_shape, w.shape[-1]))
    mu = np.broadcast_to(mu, (*lead_shape, mu.shape[-1]))
    sigma = np.broadcast_to(sigma, (*lead_shape, sigma.shape[-1]))
    y = np.broadcast_to(y, lead_shape)

    first = np.sum(w * _absolute_normal_expectation(y[..., None] - mu, sigma), axis=-1)
    delta = mu[..., :, None] - mu[..., None, :]
    pair_sigma = np.sqrt(np.square(sigma[..., :, None]) + np.square(sigma[..., None, :]))
    pair_weight = w[..., :, None] * w[..., None, :]
    second = 0.5 * np.sum(pair_weight * _absolute_normal_expectation(delta, pair_sigma), axis=(-2, -1))
    result = first - second
    if not np.isfinite(result).all() or np.any(result < -1e-10):
        raise ArithmeticError("independent GMM CRPS is not finite/nonnegative")
    return np.maximum(result, 0.0)


def gaussian_mixture_crps_cdf_integral(
    weights: ArrayLike,
    locations: ArrayLike,
    scales: ArrayLike,
    target: float,
    *,
    epsabs: float = 1e-10,
    epsrel: float = 1e-10,
) -> dict[str, Any]:
    """Adaptive, infinite-domain CDF-integral reference for one forecast row.

    Integrates ``F(z)**2`` on ``(-inf, y)`` and the mixture survival function
    squared on ``(y, inf)``.  Stable component survival probabilities avoid
    cancellation in ``1 - F``.  Infinite bounds are handled by QUADPACK; no
    arbitrary finite truncation is introduced.
    """
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(locations, dtype=np.float64)
    sigma = _validate_positive_finite(scales, "component scales")
    y = float(target)
    if w.ndim != 1 or mu.shape != w.shape or sigma.shape != w.shape:
        raise ValueError("one mixture row with K component parameters is required")
    if not np.isfinite(w).all() or np.any(w < 0.0) or not np.isclose(
        w.sum(), 1.0, rtol=0.0, atol=1e-12
    ):
        raise ValueError("weights must be finite, nonnegative, and sum to one")
    if not np.isfinite(mu).all() or not np.isfinite(y):
        raise ValueError("locations and target must be finite")

    def cdf(z: float) -> float:
        return float(np.dot(w, ndtr((z - mu) / sigma)))

    def survival(z: float) -> float:
        return float(np.dot(w, ndtr((mu - z) / sigma)))

    with np.errstate(all="ignore"):
        left, left_error = quad(
            lambda z: cdf(z) ** 2,
            -np.inf,
            y,
            epsabs=epsabs,
            epsrel=epsrel,
            limit=300,
        )
        right, right_error = quad(
            lambda z: survival(z) ** 2,
            y,
            np.inf,
            epsabs=epsabs,
            epsrel=epsrel,
            limit=300,
        )
    score = float(left + right)
    error = float(left_error + right_error)
    return {
        "crps": score,
        "estimated_abs_error": error,
        "left_integral": float(left),
        "right_integral": float(right),
        "evaluations": None,
        "reliable": bool(np.isfinite(score) and np.isfinite(error) and error <= 1e-7),
    }
