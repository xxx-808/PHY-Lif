from __future__ import annotations

import unittest
from math import pi, sqrt

import numpy as np

from physbelief.evaluation import ProbabilisticRegressionEvaluator
from physbelief.models import GaussianMixtureDistribution, NormalDistribution
from physbelief.training import GaussianDispersionCalibrator, TargetStandardizer


class NormalDistributionTests(unittest.TestCase):
    def test_analytic_crps_at_the_mean(self):
        distribution = NormalDistribution([0.0], [2.0])
        expected = 2.0 * (sqrt(2.0) - 1.0) / sqrt(pi)
        self.assertAlmostEqual(distribution.crps([0.0])[0], expected, places=12)

    def test_cdf_quantile_sampling_and_finite_validation(self):
        distribution = NormalDistribution([0.0, 1.0], [1.0, 2.0])
        np.testing.assert_allclose(distribution.cdf(distribution.median), 0.5)
        np.testing.assert_allclose(distribution.quantile(0.5), distribution.median)
        self.assertEqual(distribution.sample(4, seed=7).shape, (4, 2))
        with self.assertRaises(ValueError):
            distribution.cdf([np.nan, 1.0])

    def test_evaluator_uses_median_and_all_registered_intervals(self):
        distribution = NormalDistribution([0.0, 2.0], [1.0, 1.0])
        result = ProbabilisticRegressionEvaluator().evaluate(distribution, [0.0, 1.0])
        self.assertAlmostEqual(result.metrics["mae"], 0.5)
        self.assertIn("crps", result.metrics)
        self.assertIn("coverage_0.5", result.metrics)
        self.assertIn("interval_score_0.8", result.metrics)
        self.assertIn("mean_interval_width_0.9", result.metrics)
        self.assertIn("mean_negative_mass", result.metrics)


class GaussianMixtureDistributionTests(unittest.TestCase):
    def test_one_component_matches_normal_distribution(self):
        location = np.asarray([-1.0, 0.5, 3.0])
        scale = np.asarray([0.25, 1.5, 2.0])
        targets = np.asarray([-0.8, 2.0, 1.0])
        normal = NormalDistribution(location, scale)
        mixture = GaussianMixtureDistribution(
            np.ones((3, 1)), location[:, None], scale[:, None]
        )

        np.testing.assert_allclose(mixture.mean, normal.mean, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(mixture.variance, normal.variance, atol=1e-14)
        np.testing.assert_allclose(mixture.log_prob(targets), normal.log_prob(targets))
        np.testing.assert_allclose(mixture.cdf(targets), normal.cdf(targets), atol=8e-8)
        np.testing.assert_allclose(mixture.quantile(0.8), normal.quantile(0.8), atol=3e-7)
        np.testing.assert_allclose(mixture.crps(targets), normal.crps(targets), atol=3e-7)

    def test_multi_component_moments_sampling_and_constraints(self):
        mixture = GaussianMixtureDistribution(
            [[0.25, 0.75], [0.5, 0.5]],
            [[0.0, 4.0], [-2.0, 2.0]],
            [[1.0, 1.0], [0.5, 0.5]],
        )
        np.testing.assert_allclose(mixture.mean, [3.0, 0.0])
        self.assertTrue(np.all(mixture.variance > 0.0))
        self.assertEqual(mixture.sample(7, seed=3).shape, (7, 2))
        self.assertTrue(np.isfinite(mixture.crps([2.0, 0.0])).all())
        self.assertTrue(np.isfinite(mixture.quantile(0.5)).all())

        with self.assertRaises(ValueError):
            GaussianMixtureDistribution([[0.4, 0.4]], [[0.0, 1.0]], [[1.0, 1.0]])
        with self.assertRaises(ValueError):
            GaussianMixtureDistribution([[0.5, 0.5]], [[0.0, 1.0]], [[1.0, 0.0]])


class StandardizationAndCalibrationTests(unittest.TestCase):
    def test_inverse_distribution_restores_mean_and_scale(self):
        standardizer = TargetStandardizer.fit(np.asarray([8.0, 10.0, 12.0]))
        location, scale = standardizer.inverse_distribution(
            np.asarray([0.0]), np.asarray([2.0])
        )
        self.assertAlmostEqual(location[0], 10.0)
        self.assertAlmostEqual(scale[0], 2.0 * standardizer.scale_N)

    def test_dispersion_calibration_preserves_location(self):
        raw = NormalDistribution([1.0, 2.0], [0.5, 0.5])
        calibrator = GaussianDispersionCalibrator().fit(raw, np.asarray([2.0, 0.0]))
        calibrated = calibrator.apply(raw)
        np.testing.assert_array_equal(calibrated.location, raw.location)
        self.assertTrue(np.all(calibrated.scale > raw.scale))


if __name__ == "__main__":
    unittest.main()
