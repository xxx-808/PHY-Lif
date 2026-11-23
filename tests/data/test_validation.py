from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from physbelief.data.indexing import SequenceSource, build_frame_rows, scan_shard_frames
from physbelief.data.validation import validate_jpeg_sample

from .helpers import write_pressure, write_rgb


class JpegValidationTests(unittest.TestCase):
    def test_malformed_jpeg_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rgb_path = root / "data/p_001/seq/cam-d.color.parquet"
            pressure_path = root / "data/p_001/seq/pressure.parquet"
            write_rgb(rgb_path, [1], [b"not-a-jpeg"])
            write_pressure(pressure_path, [1], [[0.0] * 6])
            source = SequenceSource("p_001", "seq", rgb_path, pressure_path, root / "config.json")
            rows, errors = build_frame_rows(
                source,
                root,
                scan_shard_frames(rgb_path, validate_rgb_field=True),
                scan_shard_frames(pressure_path),
                {1: True},
            )
            self.assertEqual(errors, [])
            decoded, jpeg_errors = validate_jpeg_sample(
                rows,
                root,
                expected_width=8,
                expected_height=6,
                samples_per_sequence=1,
            )
            self.assertEqual(decoded, 0)
            self.assertEqual(jpeg_errors[0]["code"], "jpeg_decode_failure")


if __name__ == "__main__":
    unittest.main()

