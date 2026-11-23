from __future__ import annotations

import unittest

from physbelief.data.splits import build_rotating_protocol, validate_protocol


class SplitTests(unittest.TestCase):
    def test_rotating_split_is_deterministic_and_leak_free(self):
        participants = [f"p_{index:03d}" for index in range(1, 8)]
        first = build_rotating_protocol(participants)
        second = build_rotating_protocol(list(reversed(participants)))
        self.assertEqual(first, second)
        self.assertEqual(validate_protocol(first), [])
        for fold in first["folds"]:
            assignments = fold["assignments"]
            self.assertEqual(len(assignments), 7)
            self.assertEqual(list(assignments.values()).count("train"), 5)
            self.assertEqual(list(assignments.values()).count("validation"), 1)
            self.assertEqual(list(assignments.values()).count("calibration"), 1)


if __name__ == "__main__":
    unittest.main()

