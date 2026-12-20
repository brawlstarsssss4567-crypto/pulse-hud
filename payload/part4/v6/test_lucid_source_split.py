"""Unit tests for source-photo grouping and split integrity."""
import unittest

from prepare_lucid_source_split import source_photo_id


class LUCIDSourceIdTests(unittest.TestCase):
    def test_extracts_source_photo_suffix(self):
        self.assertEqual(source_photo_id("shard-00001/00005_1687400.png"), "1687400")

    def test_rejects_non_image_or_unstructured_member_names(self):
        self.assertIsNone(source_photo_id("metadata.csv"))
        self.assertIsNone(source_photo_id("image_no_source.png"))

    def test_handles_duplicate_crops_from_same_source(self):
        values = {
            source_photo_id("00005_1687400.png"),
            source_photo_id("00033_1687400.png"),
            source_photo_id("00017_571143.png"),
        }
        self.assertEqual(values, {"1687400", "571143"})


if __name__ == "__main__":
    unittest.main()
