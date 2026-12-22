"""Pure-Python contract tests for the V6 Cycles corpus generator."""
from __future__ import annotations

import unittest

from generate_v6_cycles_dataset import assign_split, validate_scene_counts


class V6CyclesCorpusPlanTests(unittest.TestCase):
    def test_splits_are_deterministic_and_exactly_cover_the_corpus(self):
        total = validate_scene_counts(7, 2, 3)
        observed = [
            assign_split(index, 7, 2, 3)
            for index in range(total)
        ]
        self.assertEqual(observed.count("train"), 7)
        self.assertEqual(observed.count("validation"), 2)
        self.assertEqual(observed.count("test"), 3)
        self.assertEqual(observed[:7], ["train"] * 7)
        self.assertEqual(observed[7:9], ["validation"] * 2)
        self.assertEqual(observed[9:], ["test"] * 3)

    def test_every_split_must_be_nonempty(self):
        with self.assertRaises(ValueError):
            validate_scene_counts(10, 0, 2)

    def test_out_of_range_scene_index_is_rejected(self):
        with self.assertRaises(ValueError):
            assign_split(12, 7, 2, 3)

    def test_negative_scene_index_is_rejected(self):
        with self.assertRaises(ValueError):
            assign_split(-1, 7, 2, 3)


if __name__ == "__main__":
    unittest.main()
