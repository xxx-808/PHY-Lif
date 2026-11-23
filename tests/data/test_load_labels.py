from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from physbelief.data.load_labels import published_load_newtons, scan_force_labels

from .helpers import write_pressure


class LoadLabelTests(unittest.TestCase):
    def test_official_counts_conversion_is_applied_once(self):
        values = np.zeros(105 * 185, dtype=np.float32)
        values[:2] = 868.0
        self.assertAlmostEqual(published_load_newtons(values), 1.0)

    def test_shape_finiteness_and_null_optional_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pressure.parquet"
            good = [1.0] * 6
            nonfinite = [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0]
            write_pressure(path, [1, 2, 3], [good, nonfinite, None])
            scan = scan_force_labels(
                path, "p_001", "seq", expected_cells=6, counts_per_newton=2.0
            )
            self.assertAlmostEqual(scan.rows[0]["force_N"], 3.0)
            self.assertFalse(scan.rows[1]["force_valid"])
            self.assertFalse(scan.rows[2]["force_valid"])
            self.assertEqual(scan.nonfinite_frames, 1)
            self.assertEqual(scan.malformed_frames, 1)


if __name__ == "__main__":
    unittest.main()

