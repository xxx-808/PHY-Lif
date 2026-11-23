from __future__ import annotations

import numpy as np
import pytest

from physbelief.evaluation.t1_2_5_crps import (
    gaussian_crps_independent,
    gaussian_mixture_crps_cdf_integral,
    gaussian_mixture_crps_independent,
)
from physbelief.models import GaussianMixtureDistribution, NormalDistribution


def test_gaussian_independent_formula_matches_adaptive_cdf_integral() -> None:
    for location, scale, target in [(0.0, 1.0, 0.0), (4.2, 0.07, 22.0), (-3, 2.5, 1.1)]:
        expected = float(gaussian_crps_independent(location, scale, target))
        actual = gaussian_mixture_crps_cdf_integral([1.0], [location], [scale], target)
        assert actual["reliable"]
        assert abs(expected - actual["crps"]) <= 2e-8 * max(1.0, expected)


@pytest.mark.parametrize(
    ("weights", "locations", "scales", "target"),
    [
        ([1.0], [0.0], [1.0], 0.0),
        ([0.25, 0.75], [-5.0, 2.0], [0.1, 3.0], 1.0),
        ([1e-4, 0.9999], [-100.0, 0.0], [0.01, 0.2], 10.0),
        ([0.5, 0.5], [-30.0, 30.0], [0.5, 0.5], 0.0),
    ],
)
def test_gmm_independent_formula_matches_cdf_integral(
    weights: list[float],
    locations: list[float],
    scales: list[float],
    target: float,
) -> None:
    expected = float(
        gaussian_mixture_crps_independent(weights, locations, scales, target)
    )
    actual = gaussian_mixture_crps_cdf_integral(weights, locations, scales, target)
    assert actual["reliable"]
    assert abs(expected - actual["crps"]) <= 2e-8 * max(1.0, expected)


def test_k1_identical_components_and_production_agreement() -> None:
    y = np.asarray([-20.0, 0.0, 0.02, 100.0])
    loc = np.asarray([0.0, 0.0, 3.0, -10.0])
    scale = np.asarray([1e-9, 0.5, 4.0, 0.03])
    gaussian = gaussian_crps_independent(loc, scale, y)
    k1 = gaussian_mixture_crps_independent(
        np.ones((len(y), 1)), loc[:, None], scale[:, None], y
    )
    repeated = gaussian_mixture_crps_independent(
        np.full((len(y), 3), 1 / 3),
        np.repeat(loc[:, None], 3, axis=1),
        np.repeat(scale[:, None], 3, axis=1),
        y,
    )
    np.testing.assert_allclose(k1, gaussian, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(repeated, gaussian, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(NormalDistribution(loc, scale).crps(y), gaussian, rtol=1e-6, atol=1e-7)


def test_mixture_permutation_translation_and_positive_scale_equivariance() -> None:
    w = np.asarray([[0.1, 0.3, 0.6], [0.7, 0.2, 0.1]])
    mu = np.asarray([[-2.0, 0.0, 9.0], [4.0, 4.0, 5.0]])
    sig = np.asarray([[0.2, 1.0, 3.0], [0.5, 2.0, 4.0]])
    y = np.asarray([1.1, -3.0])
    score = gaussian_mixture_crps_independent(w, mu, sig, y)
    permutation = [2, 0, 1]
    np.testing.assert_allclose(
        gaussian_mixture_crps_independent(w[:, permutation], mu[:, permutation], sig[:, permutation], y),
        score,
        rtol=1e-12,
        atol=1e-12,
    )
    shift = 123.4
    np.testing.assert_allclose(
        gaussian_mixture_crps_independent(w, mu + shift, sig, y + shift), score, rtol=1e-12, atol=1e-12
    )
    factor = 17.0
    np.testing.assert_allclose(
        gaussian_mixture_crps_independent(w, mu * factor, sig * factor, y * factor),
        score * factor,
        rtol=1e-11,
        atol=1e-11,
    )


def test_distribution_parameter_validation_is_strict() -> None:
    with pytest.raises(ValueError):
        gaussian_mixture_crps_independent([0.2, 0.2], [0.0, 1.0], [1.0, 1.0], 0.0)
    with pytest.raises(ValueError):
        gaussian_mixture_crps_independent([0.5, 0.5], [0.0, 1.0], [0.0, 1.0], 0.0)
    assert np.isfinite(
        gaussian_mixture_crps_independent([0.2, 0.8], [0.0, 1e6], [1e-8, 2e-8], 100.0)
    )
