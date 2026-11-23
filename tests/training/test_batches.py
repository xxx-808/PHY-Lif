from __future__ import annotations

import unittest

import numpy as np

from physbelief.training import ModelBatch, TargetBatch


class BatchSeparationTests(unittest.TestCase):
    def test_model_batch_contains_only_authorized_inputs(self):
        batch = ModelBatch(
            rgb_features=np.zeros((2, 16, 384), dtype=np.float32),
            attention_mask=np.ones((2, 16), dtype=np.bool_),
            observation_cutoff_frame=np.asarray([20, 30]),
            decision_frame=np.asarray([20, 34]),
            target_start_offset=np.asarray([1, 5]),
            target_end_offset=np.asarray([9, 13]),
        )
        self.assertEqual(batch.rgb_features.shape, (2, 16, 384))
        self.assertFalse(hasattr(batch, "target_force_N"))

    def test_target_batch_rejects_mixed_folds(self):
        with self.assertRaises(ValueError):
            TargetBatch(
                target_force_N=np.asarray([1.0, 2.0]),
                sample_id=("a", "b"),
                fold_id=("dev_fold_00", "dev_fold_01"),
            )


if __name__ == "__main__":
    unittest.main()
