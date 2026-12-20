"""Pure selection tests for the UHD-IQA 2,048/512 V6 corpus builder."""
import unittest

from prepare_uhd_iqa_dataset import (
    normalize_source_id,
    normalize_split,
    source_id_aliases,
    stratified_select,
)


class UhdIqaSelectionTests(unittest.TestCase):
    def test_source_id_aliases_cover_original_lucid_split_prefix(self):
        self.assertIn("test_1079", source_id_aliases("test_1079.png"))
        self.assertIn("1079", source_id_aliases("test_1079.png"))

    def test_source_id_normalization_ignores_path_and_extension(self):
        self.assertEqual(normalize_source_id("folder/TEST_1079.PNG"), "test_1079")

    def test_split_normalization_accepts_expected_upstream_labels(self):
        self.assertEqual(normalize_split("training"), "train")
        self.assertEqual(normalize_split("validation"), "validation")
        self.assertEqual(normalize_split("test"), "test")
        self.assertIsNone(normalize_split("unknown"))

    def test_stratified_selection_is_repeatable_and_unique(self):
        rows = [
            {"source_id": f"photo_{index:03d}", "subset": "exclusive" if index % 3 == 0 else "common"}
            for index in range(100)
        ]
        first = stratified_select(rows, 40, seed=7, group_fields=("subset",))
        second = stratified_select(rows, 40, seed=7, group_fields=("subset",))
        self.assertEqual(
            [row["source_id"] for row in first],
            [row["source_id"] for row in second],
        )
        self.assertEqual(len({row["source_id"] for row in first}), 40)

    def test_selection_rejects_too_small_source_split(self):
        rows = [{"source_id": "only_one", "subset": "common"}]
        with self.assertRaises(RuntimeError):
            stratified_select(rows, 2, seed=1, group_fields=("subset",))


if __name__ == "__main__":
    unittest.main()
