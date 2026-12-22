import hashlib
import json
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

    def write_image(self, split, name, color, size=(128, 128)):
        path = self.root / split / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)
        return path

    def provenance(self):
        return "Owned test images; training and distribution rights cleared."

    def write_source_manifest(self, sources):
        (self.root / "dataset_sources.json").write_text(
            json.dumps({"sources": sources}), encoding="utf-8"
        )

    def source(self, source_id, split, digest):
        return {"id": source_id, "split": split, "video_sha256": digest}

    def digest(self, char):
        return char * 64

    def test_accepts_disjoint_valid_splits(self):
        self.write_image("train", "train.png", (10, 20, 30))
        self.write_image("val", "val.png", (30, 20, 10))
        report = audit_dataset(self.root, self.provenance())
        self.assertEqual(report["train_images"], 1)
        self.assertEqual(report["validation_images"], 1)
        self.assertEqual(report["exact_content_overlap"], 0)

    def test_rejects_byte_identical_validation_leakage(self):
        source = self.write_image("train", "train.png", (10, 20, 30))
        (self.root / "val" / "copy.png").write_bytes(source.read_bytes())
        with self.assertRaisesRegex(RuntimeError, "Dataset leakage"):
            audit_dataset(self.root, self.provenance())

    def test_rejects_pixel_identical_validation_leakage_across_encodings(self):
        source = self.write_image("train", "train.png", (10, 20, 30))
        with Image.open(source) as image:
            image.save(self.root / "val" / "reencoded.bmp", format="BMP")
        self.assertNotEqual(
            source.read_bytes(),
            (self.root / "val" / "reencoded.bmp").read_bytes(),
        )
        with self.assertRaisesRegex(RuntimeError, "Dataset leakage"):
            audit_dataset(self.root, self.provenance())

    def test_counts_reencoded_pixel_duplicates_once_within_training(self):
        self.write_image("train", "train.png", (10, 20, 30))
        self.write_image("train", "duplicate.bmp", (10, 20, 30))
        self.write_image("val", "validation.png", (30, 20, 10))
        report = audit_dataset(self.root, self.provenance())
        self.assertEqual(report["train_images"], 1)
        self.assertEqual(report["validation_images"], 1)

    def test_reports_undersized_and_corrupt_images(self):
        self.write_image("train", "valid.png", (10, 20, 30))
        self.write_image("train", "small.png", (1, 2, 3), size=(64, 64))
        (self.root / "val" / "broken.png").write_bytes(b"not-an-image")
        self.write_image("val", "good.png", (30, 20, 10))
        report = audit_dataset(self.root, self.provenance())
        self.assertEqual(report["train_rejected"][0]["reason"], "image-smaller-than-128x128")
        self.assertTrue(report["validation_rejected"][0]["reason"].startswith("unreadable:"))

    def test_rejects_missing_provenance(self):
        self.write_image("train", "train.png", (10, 20, 30))
        self.write_image("val", "val.png", (30, 20, 10))
        with self.assertRaisesRegex(RuntimeError, "provenance"):
            audit_dataset(self.root, "unknown")

    def test_verifies_whole_source_video_split(self):
        self.write_image("train", "train-source/frame.png", (10, 20, 30))
        self.write_image("val", "validation-source/frame.png", (30, 20, 10))
        self.write_source_manifest([
            self.source("train-source", "train", self.digest("a")),
            self.source("validation-source", "val", self.digest("b")),
        ])
        report = audit_dataset(self.root, self.provenance())
        self.assertEqual(report["source_groups"]["source_group_overlap"], 0)

    def test_accepts_three_way_source_disjoint_train_val_test_manifest(self):
        self.write_image("train", "train-source/frame.png", (10, 20, 30))
        self.write_image("val", "validation-source/frame.png", (30, 20, 10))
        self.write_image("test", "test-source/frame.png", (80, 90, 100))
        self.write_source_manifest([
            self.source("train-source", "train", self.digest("a")),
            self.source("validation-source", "val", self.digest("b")),
            self.source("test-source", "test", self.digest("c")),
        ])
        report = audit_dataset(self.root, self.provenance())
        self.assertEqual(report["test_images"], 1)
        self.assertEqual(report["source_groups"]["train_sources"], 1)
        self.assertEqual(report["source_groups"]["validation_sources"], 1)
        self.assertEqual(report["source_groups"]["test_sources"], 1)
        self.assertEqual(report["source_groups"]["source_group_overlap"], 0)

    def test_rejects_pixel_identical_content_crossing_into_independent_test(self):
        self.write_image("train", "train.png", (10, 20, 30))
        self.write_image("val", "val.png", (30, 20, 10))
        train_image = self.root / "train/train.png"
        (self.root / "test").mkdir()
        (self.root / "test/copy.png").write_bytes(train_image.read_bytes())
        with self.assertRaisesRegex(RuntimeError, "test contains images already present in train"):
            audit_dataset(self.root, self.provenance())

    def test_rejects_source_group_present_in_both_splits(self):
        self.write_image("train", "same-source/frame.png", (10, 20, 30))
        self.write_image("val", "same-source/frame.png", (30, 20, 10))
        self.write_source_manifest([
            self.source("same-source", "train", self.digest("a")),
        ])
        with self.assertRaisesRegex(RuntimeError, "Source-group leakage"):
            audit_dataset(self.root, self.provenance())

    def test_rejects_same_video_registered_under_two_ids(self):
        self.write_image("train", "train-source/frame.png", (10, 20, 30))
        self.write_image("val", "validation-source/frame.png", (30, 20, 10))
        self.write_source_manifest([
            self.source("train-source", "train", self.digest("a")),
            self.source("validation-source", "val", self.digest("a")),
        ])
        with self.assertRaisesRegex(RuntimeError, "identical source video"):
            audit_dataset(self.root, self.provenance())


    def test_v6_source_photo_audit_reports_zero_validation_source_overlap(self):
        train_path = self.write_image("train", "train-photo.png", (10, 20, 30), size=(512, 512))
        validation_path = self.write_image("val", "validation-photo.png", (30, 20, 10), size=(512, 512))
        lr_dir = self.root / "benchmark" / "x2"
        lr_dir.mkdir(parents=True)
        lr_path = lr_dir / "validation-lr.png"
        Image.new("RGB", (256, 256), (20, 30, 40)).save(lr_path)
        previous = {"manifest_sha256": "b" * 64, "unique_source_ids_excluded": 50}
        manifest = {
            "schema_version": 1,
            "dataset_id": "Phips/lucid-cc0-v2-hc-512",
            "license": "cc0-1.0",
            "revision": "a" * 40,
            "train_images": 1,
            "validation_scenes": 1,
            "training_samples": [{
                "source_id": "100",
                "file": train_path.name,
                "sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            }],
            "validation_samples": [{
                "source_id": "200",
                "file": validation_path.name,
                "hr_sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
                "lr_file": lr_path.name,
                "lr_sha256": hashlib.sha256(lr_path.read_bytes()).hexdigest(),
            }],
            "previous_v6_training": previous,
        }
        (self.root / "lucid_source_split.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        report = audit_dataset(self.root, self.provenance())
        split = report["lucid_source_split"]
        self.assertEqual(split["train_source_overlap"], 0)
        self.assertEqual(split["validation_source_overlap"], 0)
        self.assertEqual(split["train_source_photos"], 1)
        self.assertEqual(split["validation_source_photos"], 1)


if __name__ == "__main__":
    unittest.main()
