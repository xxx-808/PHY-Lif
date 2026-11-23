from __future__ import annotations

import unittest
from pathlib import Path

from physbelief.data.indexing import scan_shard_frames
from physbelief.data.load_labels import scan_force_labels


class RealSequenceSmokeTest(unittest.TestCase):
    def test_representative_real_sequence(self):
        root = Path(__file__).resolve().parents[2] / ".." / "Phy-data"
        sequence = root.resolve() / "data/p_001/p_001_index_press_high_x5_left"
        if not sequence.is_dir():
            self.skipTest("local EgoPressure development subset is unavailable")
        rgb = scan_shard_frames(sequence / "cam-d.color.parquet", validate_rgb_field=True)
        pressure = scan_shard_frames(sequence / "pressure.parquet")
        labels = scan_force_labels(
            sequence / "pressure.parquet", "p_001", sequence.name
        )
        self.assertEqual(rgb.errors, [])
        self.assertEqual(pressure.errors, [])
        self.assertEqual(rgb.ordered_frames, pressure.ordered_frames)
        self.assertEqual(len(labels.rows), len(rgb.ordered_frames))
        self.assertTrue(all(row["force_valid"] for row in labels.rows))


if __name__ == "__main__":
    unittest.main()

