from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from prepare_lucid_dataset import extract_images, select_spread


class DatasetSamplingTests(unittest.TestCase):
    def test_select_spread_covers_the_full_shard_list(self) -> None:
        shards = [f"shard-{index:03d}.tar" for index in range(9)]
        selected = select_spread(shards, 4)
        self.assertEqual(selected, [shards[0], shards[3], shards[5], shards[8]])

    def test_select_spread_rejects_non_positive_count(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "count must be positive"):
            select_spread(["one.tar"], 0)

    def test_extract_images_is_seeded_and_samples_across_tar_members(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = root / "images.tar"
            with tarfile.open(archive_path, "w") as archive:
                for index in range(40):
                    encoded = io.BytesIO()
                    Image.new("RGB", (128, 128), (index, index, index)).save(encoded, format="PNG")
                    payload = encoded.getvalue()
                    entry = tarfile.TarInfo(f"images/{index:03d}.png")
                    entry.size = len(payload)
                    archive.addfile(entry, io.BytesIO(payload))

            first = extract_images(archive_path, root / "first", limit=8, seed=7123)
            second = extract_images(archive_path, root / "second", limit=8, seed=7123)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 8)
            selected_indices = [int(Path(name).stem) for name in first]
            self.assertGreater(max(selected_indices), 8)
            self.assertLess(min(selected_indices), 32)
            self.assertEqual(len(set(selected_indices)), 8)


if __name__ == "__main__":
    unittest.main()
