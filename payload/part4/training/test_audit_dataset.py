import tempfile
import unittest
from pathlib import Path

from PIL import Image

from audit_dataset import audit_dataset


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "train").mkdir()
        (self.root / "val").mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def write_image(self, folder: str, name: str, color: tuple[int, int, int], size=(128, 128)):
        Image.new("RGB", size, color).save(self.root / folder / name)

    def test_accepts_disjoint_valid_splits(self):
        self.write_image("train", "train.png", (10, 20, 30))
        self.write_image("val", "val.png", (30, 20, 10))
        report = audit_dataset(self.root, "Owned test images; training and distribution rights cleared.")
        self.assertEqual(report["train_images"], 1)
        self.assertEqual(report["validation_images"], 1)
        self.assertEqual(report["exact_content_overlap"], 0)

    def test_rejects_byte_identical_validation_leakage(self):
        self.write_image("train", "train.png", (10, 20, 30))
        source = self.root / "train" / "train.png"
        (self.root / "val" / "copy.png").write_bytes(source.read_bytes())
        with self.assertRaisesRegex(RuntimeError, "Dataset leakage"):
            audit_dataset(self.root, "Owned test images; training and distribution rights cleared.")

    def test_reports_undersized_and_corrupt_images(self):
        self.write_image("train", "valid.png", (10, 20, 30))
        self.write_image("train", "small.png", (1, 2, 3), size=(64, 64))
        (self.root / "val" / "valid.png").write_bytes(b"not-an-image")
        self.write_image("val", "good.png", (30, 20, 10))
        report = audit_dataset(self.root, "Owned test images; training and distribution rights cleared.")
        self.assertEqual(report["train_rejected"][0]["reason"], "image-smaller-than-128x128")
        self.assertTrue(report["validation_rejected"][0]["reason"].startswith("unreadable:"))

    def test_rejects_missing_provenance(self):
        self.write_image("train", "train.png", (10, 20, 30))
        self.write_image("val", "val.png", (30, 20, 10))
        with self.assertRaisesRegex(RuntimeError, "provenance"):
            audit_dataset(self.root, "unknown")


if __name__ == "__main__":
    unittest.main()
