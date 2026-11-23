from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.data.dataset import Stage0Dataset, resolve_rgb_history_bounds


class RGBPermissionTests(unittest.TestCase):
    def test_forecast_history_must_end_at_authorized_cutoff(self):
        sample = {
            "history_start_frame": 10,
            "history_end_frame": 25,
            "cutoff_frame": 25,
            "target_start_frame": 26,
        }
        self.assertEqual(resolve_rgb_history_bounds(sample), (10, 25, 25, 25))
        sample["history_end_frame"] = 26
        with self.assertRaisesRegex(ValueError, "authorized observation cutoff"):
            resolve_rgb_history_bounds(sample)

    def test_e4_no_new_uses_independent_observation_cutoff(self):
        sample = {
            "history_start_frame": 10,
            "history_end_frame": 25,
            "observation_cutoff_frame": 25,
            "decision_frame": 29,
            "target_start_frame": 34,
        }
        self.assertEqual(resolve_rgb_history_bounds(sample), (10, 25, 25, 29))
        sample["history_end_frame"] = sample["decision_frame"]
        with self.assertRaises(ValueError):
            Stage0Dataset(".", ".").load_rgb_history(sample)


class FoldViewTests(unittest.TestCase):
    def test_fold_view_filters_rows_and_records_model_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = root / "02_benchmark_samples"
            samples.mkdir()
            (samples / "splits.json").write_text(
                json.dumps(
                    {
                        "folds": [
                            {
                                "fold_id": "fold_0",
                                "assignments": {"p_001": "train"},
                            },
                            {
                                "fold_id": "fold_1",
                                "assignments": {"p_001": "calibration"},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            table = pa.table(
                {
                    "sample_id": ["s0", "s1"],
                    "fold_id": ["fold_0", "fold_1"],
                    "split": ["train", "calibration"],
                    "participant": ["p_001", "p_001"],
                    "sequence": ["sequence", "sequence"],
                }
            )
            pq.write_table(table, samples / "forecast_manifest.parquet")
            dataset = Stage0Dataset(root, root / "raw")
            fold = dataset.for_fold("fold_0")
            rows = fold.forecast_samples("train").to_pylist()
            self.assertEqual([row["sample_id"] for row in rows], ["s0"])
            provenance = fold.prediction_provenance(rows[0], model_id="model-fold-0")
            self.assertEqual(provenance["model_fold_id"], "fold_0")
            with self.assertRaises(ValueError):
                fold.prediction_provenance(table.to_pylist()[1], model_id="wrong-fold")


if __name__ == "__main__":
    unittest.main()
