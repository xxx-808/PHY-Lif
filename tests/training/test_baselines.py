from __future__ import annotations

import unittest

import torch

from physbelief.evaluation.e1_runs import _expected_runs
from physbelief.models.baselines import TimeOnlyGaussian
from physbelief.models.visual import gaussian_nll


class E1BaselineTests(unittest.TestCase):
    def test_time_only_gaussian_has_positive_scale_and_backpropagates(self):
        model = TimeOnlyGaussian(8, hidden_dimensions=(4, 4), minimum_scale=1e-3)
        features = torch.randn(5, 8)
        targets = torch.randn(5)
        location, scale = model(features)
        self.assertEqual(location.shape, targets.shape)
        self.assertTrue(bool((scale > 0).all()))
        gaussian_nll(location, scale, targets).backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_formal_run_grid_has_expected_fold_and_seed_isolation(self):
        folds = [f"dev_fold_{index:02d}" for index in range(7)]
        runs = _expected_runs(folds, [0, 1, 2])
        self.assertEqual(len(runs), 70)
        self.assertEqual(sum(model == "prior" for model, _, _ in runs), 7)
        self.assertEqual(
            sum(model == "temporal_gru" for model, _, _ in runs), 21
        )


if __name__ == "__main__":
    unittest.main()
