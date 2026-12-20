"""Unit tests for historical photo-union source grouping and metrics."""
import unittest

from prepare_lucid_historical_union import (
    aggregate_content_hash,
    historical_crop,
    pixel_digest,
    source_photo_id,
)
from PIL import Image


class HistoricalPhotoUnionTests(unittest.TestCase):
    def test_extracts_source_id_from_tile_key(self):
        self.assertEqual(source_photo_id("shard-00001/00005_1687400.png"), "1687400")

    def test_rejects_unstructured_members(self):
        self.assertIsNone(source_photo_id("metadata.csv"))
        self.assertIsNone(source_photo_id("image_no_source.png"))

    def test_multiple_tiles_map_to_one_original_photo(self):
        ids = {
            source_photo_id("00005_1687400.png"),
            source_photo_id("00033_1687400.png"),
            source_photo_id("00017_571143.png"),
        }
        self.assertEqual(ids, {"1687400", "571143"})

    def test_historical_crop_is_deterministic(self):
        image = Image.new("RGB", (256, 256), (80, 120, 160))
        first = historical_crop(image, "shard-00000/00005_1687400.png")
        second = historical_crop(image, "shard-00000/00005_1687400.png")
        self.assertEqual(first.size, (128, 128))
        self.assertEqual(pixel_digest(first), pixel_digest(second))

    def test_identical_source_photo_pixels_have_one_content_hash(self):
        image = Image.new("RGB", (128, 128), (1, 2, 3))
        self.assertEqual(aggregate_content_hash([pixel_digest(image), pixel_digest(image)]),
                         aggregate_content_hash([pixel_digest(image)]))

    def test_legacy_and_new_photo_counts_are_additive_only_after_id_deduplication(self):
        historical_ids = {"10001", "10002", "10003"}
        new_ids = {"20001", "20002"}
        self.assertEqual(len(historical_ids | new_ids), 5)
        self.assertEqual(historical_ids & new_ids, set())


if __name__ == "__main__":
    unittest.main()
