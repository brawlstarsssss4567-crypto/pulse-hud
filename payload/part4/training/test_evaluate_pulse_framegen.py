"""Tests for independent, source-disjoint Frame Generation evaluation."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from evaluate_pulse_framegen import evaluate_checkpoint
from frame_interpolation_model import PULSEFrameInterpolationNet


class IndependentFrameGenerationEvaluationTests(unittest.TestCase):
    def write_source(self, root: Path, split: str, source_id: str, offset: int) -> str:
        folder = root / split / source_id
        folder.mkdir(parents=True)
        for index in range(20):
            image = Image.new("RGB", (160, 128))
            pixels = image.load()
            for y in range(128):
                for x in range(160):
                    pixels[x, y] = (
                        (x + offset + index * 13) % 256,
                        (y + offset * 3 + index * 7) % 256,
                        (x + y + offset * 5 + index * 17) % 256,
                    )
            image.save(folder / f"frame_{index + 1:08d}.png")
        return hashlib.sha256(f"{source_id}-{offset}".encode()).hexdigest()

    def make_dataset(self, root: Path) -> None:
        source_records = []
        for split, source_id, offset in (
            ("train", "training-clip", 3),
            ("val", "validation-clip", 71),
            ("test", "independent-test-clip", 143),
        ):
            digest = self.write_source(root, split, source_id, offset)
            source_records.append({
                "id": source_id,
                "split": split,
                "video_sha256": digest,
                "file": f"{source_id}.mp4",
                "title": source_id.replace("-", " ").title(),
                "source_url": f"https://example.org/{source_id}",
                "license": "CC BY 3.0",
                "license_url": "https://creativecommons.org/licenses/by/3.0/",
                "attribution": "Example source author",
                "commercial_use_allowed": True,
                "training_use_confirmed": True,
                "start_seconds": 0,
            })
        (root / "dataset_sources.json").write_text(
            json.dumps({
                "schema_version": 2,
                "split_policy": "whole-source-video; no source video crosses train/val/test",
                "extraction_fps": 15,
                "frame_counts": {"train": 20, "val": 20, "test": 20},
                "sources": source_records,
            }),
            encoding="utf-8",
        )

    def test_evaluates_only_the_independent_test_source_and_never_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            checkpoint = root / "best.pt"
            torch.save(PULSEFrameInterpolationNet().state_dict(), checkpoint)

            report = evaluate_checkpoint(
                root,
                checkpoint,
                patch_size=32,
                batch_size=2,
                device_name="cpu",
                dataset_provenance="CC BY 3.0 video fixtures with commercial and training rights confirmed.",
            )

            self.assertEqual(report["evaluation_type"], "INDEPENDENT_SOURCE_DISJOINT_TEST")
            self.assertTrue(report["test_split_only"])
            self.assertFalse(report["training_or_validation_used_for_checkpoint_selection"])
            self.assertEqual(report["test_source_count"], 1)
            self.assertEqual(report["test_image_count"], 20)
            self.assertEqual(report["test_triplet_count"], 18)
            self.assertEqual(report["quality_gate"], "NO_INDEPENDENT_TEST_GAIN")
            self.assertFalse(report["android_package_eligible"])
            self.assertEqual(report["status"], "EVALUATION_ONLY_NO_PACKAGE_PROMOTION")
            self.assertEqual(len(report["checkpoint_sha256"]), 64)

    def test_rejects_missing_independent_test_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            test_folder = root / "test" / "independent-test-clip"
            for path in test_folder.glob("*.png"):
                path.unlink()
            test_folder.rmdir()
            (root / "test").rmdir()
            manifest_path = root / "dataset_sources.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["sources"] = [item for item in payload["sources"] if item["split"] != "test"]
            payload["frame_counts"].pop("test")
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            checkpoint = root / "best.pt"
            torch.save(PULSEFrameInterpolationNet().state_dict(), checkpoint)
            with self.assertRaisesRegex(RuntimeError, "(?i)independent.*test split"):
                evaluate_checkpoint(
                    root,
                    checkpoint,
                    patch_size=32,
                    batch_size=2,
                    device_name="cpu",
                    dataset_provenance="Valid training source provenance for synthetic test fixtures.",
                )


if __name__ == "__main__":
    unittest.main()
