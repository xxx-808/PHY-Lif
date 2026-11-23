from __future__ import annotations

import unittest

from physbelief.data.forecast_samples import generate_sequence_forecasts
from physbelief.data.revision_chains import generate_sequence_chains, _observation_rows


def frame_rows(sequence="p_001_no-contact_left", count=40, start=3):
    return [
        {
            "participant": "p_001",
            "sequence": sequence,
            "frame": frame,
            "joint_valid": True,
            "joint_segment_id": f"{sequence}:segment-000",
        }
        for frame in range(start, start + count)
    ]


class ForecastTests(unittest.TestCase):
    def test_exact_nine_future_frames_and_no_contact_preserved(self):
        rows = frame_rows(count=30)
        labels = {row["frame"]: float(row["frame"]) for row in rows}
        samples = generate_sequence_forecasts(
            rows, labels, history_frames=16, horizon_frames=9, window_frames=9
        )
        self.assertTrue(samples)
        first = samples[0]
        self.assertEqual(first["target_start_frame"], first["cutoff_frame"] + 1)
        self.assertEqual(first["target_end_frame"], first["cutoff_frame"] + 9)
        self.assertEqual(first["history_end_frame"], first["cutoff_frame"])
        self.assertIn("no-contact", first["sequence"])

    def test_short_or_split_segments_do_not_cross_boundaries(self):
        rows = frame_rows(count=20)
        rows[10]["joint_segment_id"] = "other-segment"
        labels = {row["frame"]: 0.0 for row in rows}
        samples = generate_sequence_forecasts(
            rows, labels, history_frames=16, horizon_frames=9, window_frames=9
        )
        self.assertEqual(samples, [])


class RevisionTests(unittest.TestCase):
    def test_fixed_target_order_and_no_new_semantics(self):
        rows = frame_rows(count=50)
        labels = {row["frame"]: float(row["frame"]) for row in rows}
        chains = generate_sequence_chains(
            rows,
            labels,
            history_frames=16,
            horizon_frames=9,
            window_frames=9,
            early_to_intermediate_frames=4,
            intermediate_to_full_frames=4,
        )
        chain = {**chains[0], "chain_id": "c", "fold_id": "f", "split": "train"}
        observations = _observation_rows(chain, 16)
        self.assertLess(chain["early_cutoff_frame"], chain["intermediate_cutoff_frame"])
        self.assertLess(chain["intermediate_cutoff_frame"], chain["full_cutoff_frame"])
        self.assertLess(chain["full_cutoff_frame"], chain["target_start_frame"])
        e4 = {row["condition"]: row for row in observations if row["task"] == "E4"}
        self.assertEqual(e4["no_new"]["decision_frame"], e4["full"]["decision_frame"])
        self.assertGreater(e4["no_new"]["observation_age_frames"], 0)
        self.assertEqual(e4["full"]["observation_age_frames"], 0)
        self.assertEqual(e4["no_new"]["target_force_N"], e4["full"]["target_force_N"])
        by_key = {(row["task"], row["condition"]): row for row in observations}
        self.assertEqual(
            by_key[("E3", "early")]["decision_to_target_start_frames"], 9
        )
        self.assertEqual(
            by_key[("E3", "intermediate")]["decision_to_target_start_frames"], 5
        )
        self.assertEqual(
            by_key[("E3", "full")]["decision_to_target_start_frames"], 1
        )
        self.assertEqual(e4["no_new"]["decision_to_target_start_frames"], 5)
        self.assertEqual(e4["no_new"]["observation_to_target_start_frames"], 9)
        self.assertEqual(e4["full"]["observation_to_target_start_frames"], 5)


if __name__ == "__main__":
    unittest.main()

