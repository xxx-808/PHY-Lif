from __future__ import annotations

import unittest

import numpy as np

from physbelief.evaluation.e1_trust import _episode_mean, _group_name, _metrics


class E1TrustAuditTests(unittest.TestCase):
    def test_episode_macro_does_not_weight_long_episode_more(self):
        values = np.asarray([0.0, 0.0, 6.0])
        sequences = ["long", "long", "short"]
        self.assertEqual(float(values.mean()), 2.0)
        self.assertEqual(_episode_mean(values, sequences), 3.0)

    def test_load_groups_and_gaussian_metrics(self):
        targets = np.asarray([0.0, 0.5, 2.0])
        np.testing.assert_array_equal(
            _group_name(targets),
            np.asarray(["exact_zero", "positive_le_1N", "above_1N"]),
        )
        metrics = _metrics(np.zeros(3), np.ones(3), targets)
        self.assertGreater(metrics["crps"], 0.0)
        self.assertGreater(metrics["width_0.8_N"], 0.0)
        self.assertGreaterEqual(metrics["coverage_0.8"], 0.0)
        self.assertLessEqual(metrics["coverage_0.8"], 1.0)


if __name__ == "__main__":
    unittest.main()
