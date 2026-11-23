from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from physbelief.data.indexing import (
    SequenceSource,
    build_frame_rows,
    scan_shard_frames,
    verify_recorded_locations,
)

from .helpers import jpeg_bytes, write_pressure, write_rgb


class FrameIndexingTests(unittest.TestCase):
    def test_int_alignment_nonzero_start_and_row_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb_path = root / "data/p_001/seq/cam-d.color.parquet"
            pressure_path = root / "data/p_001/seq/pressure.parquet"
            frames = [3, 4, 5, 6, 7]
            write_rgb(rgb_path, frames, [jpeg_bytes()] * len(frames), row_group_size=2)
            write_pressure(pressure_path, frames, [[1.0] * 6] * len(frames), row_group_size=3)
            rgb = scan_shard_frames(rgb_path, validate_rgb_field=True)
            pressure = scan_shard_frames(pressure_path)
            source = SequenceSource("p_001", "seq", rgb_path, pressure_path, root / "config.json")
            rows, errors = build_frame_rows(
                source, root, rgb, pressure, {frame: True for frame in frames}
            )
            self.assertEqual(errors, [])
            self.assertEqual(rgb.frame_type, "int32")
            self.assertEqual(pressure.frame_type, "int64")
            self.assertEqual(rows[0]["frame"], 3)
            self.assertEqual((rows[2]["rgb_row_group"], rows[2]["rgb_row_in_group"]), (1, 0))
            self.assertEqual(
                (rows[3]["pressure_row_group"], rows[3]["pressure_row_in_group"]), (1, 0)
            )
            self.assertEqual(verify_recorded_locations(rows, rgb_path, pressure_path), [])

    def test_duplicate_out_of_order_and_missing_frames_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.parquet"
            write_pressure(path, [2, 4, 3, 3], [[1.0]] * 4)
            scan = scan_shard_frames(path)
            codes = {error["code"] for error in scan.errors}
            self.assertIn("duplicate_frame", codes)
            self.assertIn("out_of_order_frames", codes)
            self.assertIn("frame_discontinuity", codes)

    def test_null_rgb_payload_is_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rgb.parquet"
            write_rgb(path, [1, 2], [jpeg_bytes(), None])
            scan = scan_shard_frames(path, validate_rgb_field=True)
            self.assertTrue(scan.payload_valid[1])
            self.assertFalse(scan.payload_valid[2])


if __name__ == "__main__":
    unittest.main()

