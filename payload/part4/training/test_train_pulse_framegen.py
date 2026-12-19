"""Tests for source-isolated PULSE Frame Generation training samples."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image

try:
    import torch
    import numpy  # noqa: F401
except ImportError:
    torch = None

if torch is not None:
    from train_pulse_framegen import (
        VideoFrameTriplets, audit_video_sources, candidate_improves_quality, main
    )


@unittest.skipIf(torch is None, "PyTorch/NumPy are installed only in the model-training workflow")
class FrameGenerationDatasetTests(unittest.TestCase):
    def test_candidate_gate_requires_psnr_ssim_and_scene_robustness(self) -> None:
        good = {
            "pulse_psnr_db": 53.5,
            "psnr_gain_db": 0.06,
            "mean_ssim_gain": 0.001,
            "p10_triplet_gain_db": -0.1,
            "triplet_regression_fraction": 0.05,
            "motion_pixel_fraction": 0.02,
            "motion_region_psnr_gain_db": 0.08,
            "p10_motion_region_gain_db": -0.2,
        }
        self.assertTrue(candidate_improves_quality(good, 53.2))
        bad_ssim = dict(good, mean_ssim_gain=-0.0001)
        self.assertFalse(candidate_improves_quality(bad_ssim, 53.2))
        bad_tail = dict(good, p10_triplet_gain_db=-0.51)
        self.assertFalse(candidate_improves_quality(bad_tail, 53.2))
        too_many_regressions = dict(good, triplet_regression_fraction=0.251)
        self.assertFalse(candidate_improves_quality(too_many_regressions, 53.2))
        no_psnr_gain = dict(good, pulse_psnr_db=53.2)
        self.assertFalse(candidate_improves_quality(no_psnr_gain, 53.2))
        low_mean_gain = dict(good, psnr_gain_db=0.049)
        self.assertFalse(candidate_improves_quality(low_mean_gain, 53.2))
        no_motion = dict(good, motion_pixel_fraction=0.001)
        self.assertFalse(candidate_improves_quality(no_motion, 53.2))
        motion_quality_regression = dict(good, motion_region_psnr_gain_db=-0.1)
        self.assertFalse(candidate_improves_quality(motion_quality_regression, 53.2))

    def create_split(self, root: Path, split: str, source_id: str, offset: int) -> str:
        clip = root / split / source_id
        clip.mkdir(parents=True)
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
            image.save(clip / f"frame_{index + 1:08d}.png")
        return hashlib.sha256(f"{source_id}-{offset}".encode()).hexdigest()

    def make_dataset(self, root: Path) -> None:
        train_hash = self.create_split(root, "train", "training-clip", 3)
        val_hash = self.create_split(root, "val", "validation-clip", 91)
        manifest = {
            "schema_version": 1,
            "split_policy": "whole-source-video; no source video crosses train/val",
            "extraction_fps": 30.0,
            "sources": [
                {
                    "id": "training-clip", "split": "train", "video_sha256": train_hash,
                    "file": "training-clip.mp4", "title": "Training clip",
                    "source_url": "https://example.org/training", "license": "CC BY 4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "Example creator",
                    "commercial_use_allowed": True, "training_use_confirmed": True,
                },
                {
                    "id": "validation-clip", "split": "val", "video_sha256": val_hash,
                    "file": "validation-clip.mp4", "title": "Validation clip",
                    "source_url": "https://example.org/validation", "license": "CC BY 4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "Example creator",
                    "commercial_use_allowed": True, "training_use_confirmed": True,
                },
            ],
        }
        (root / "dataset_sources.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_triplet_dataset_pairs_consecutive_frames_with_shared_crop(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            train_data = VideoFrameTriplets(root / "train", patch_size=128, training=True)
            val_data = VideoFrameTriplets(root / "val", patch_size=128, training=False)
            self.assertEqual(len(train_data), 18)
            self.assertEqual(len(val_data), 18)
            frame0, target, frame2 = val_data[0]
            self.assertEqual(tuple(frame0.shape), (3, 128, 128))
            self.assertEqual(tuple(target.shape), (3, 128, 128))
            self.assertEqual(tuple(frame2.shape), (3, 128, 128))
            self.assertFalse((frame0 == frame2).all())

    def test_training_triplet_dataset_can_return_sample_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            indexed = VideoFrameTriplets(root / "train", patch_size=128, training=True, return_index=True)
            frame0, target, frame2, index = indexed[0]
            self.assertEqual(index, 0)
            self.assertEqual(tuple(frame0.shape), (3, 128, 128))
            self.assertEqual(tuple(target.shape), (3, 128, 128))
            self.assertEqual(tuple(frame2.shape), (3, 128, 128))
            plain = VideoFrameTriplets(root / "train", patch_size=128, training=False)
            self.assertEqual(len(plain[0]), 3)

    def test_requires_source_manifest_for_leakage_safe_training(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            (root / "dataset_sources.json").unlink()
            with self.assertRaisesRegex(RuntimeError, "Source-group manifest"):
                audit_video_sources(root, "Licensed video sources with training rights confirmed.")

    def test_rejects_unconfirmed_training_rights_in_source_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            manifest_path = root / "dataset_sources.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["sources"][0]["training_use_confirmed"] = False
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "training-use rights attestation"):
                audit_video_sources(root, "Licensed video sources with training rights confirmed.")

    def test_rejects_missing_license_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            manifest_path = root / "dataset_sources.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            del payload["sources"][0]["license_url"]
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "license_url"):
                audit_video_sources(root, "Licensed video sources with training rights confirmed.")

    def test_one_epoch_cpu_smoke_writes_checkpoint_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            output = root / "framegen-output"
            arguments = [
                "train_pulse_framegen.py",
                "--data", str(root),
                "--output", str(output),
                "--epochs", "1",
                "--batch-size", "2",
                "--patch-size", "32",
                "--num-workers", "0",
                "--max-train-triplets", "4",
                "--max-validation-triplets", "4",
                "--device", "cpu",
                "--dataset-provenance",
                "Original synthetic fixture frames; rights and source manifest declared for smoke testing.",
            ]
            with patch("sys.argv", arguments):
                main()
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "last_training_state.pt").is_file())
            report = json.loads((output / "training_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["model"], "PULSEFrameInterpolationNet-v2")
            self.assertEqual(report["model_architecture_version"], 2)
            self.assertEqual(report["model_abi"], "PULSE_FRAMEGEN_PAIR_128X128_MOTION_COMPENSATED")
            self.assertEqual(report["status"], "EXPERIMENTAL_TRAINING_ONLY")
            self.assertFalse(report["android_package_eligible"])
            self.assertEqual(report["epochs"], 1)
            self.assertEqual(report["train_sources"], 1)
            self.assertEqual(report["validation_sources"], 1)
            self.assertEqual(report["source_group_overlap"], 0)
            self.assertGreaterEqual(
                report["best_validation_psnr_db"],
                report["baseline_validation_metrics"]["pulse_psnr_db"],
            )
            self.assertIn(
                report["best_checkpoint_source"],
                ("linear_blend_baseline", "trained_epoch_1"),
            )
            self.assertIn(
                report["validation_quality_gate"],
                ("BASELINE_RETAINED_NO_VALIDATED_MODEL_GAIN", "EXPERIMENTAL_VALIDATION_GAIN"),
            )

    def test_rejects_validation_split_with_duplicate_static_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            validation_clip = root / "val" / "validation-clip"
            with Image.open(validation_clip / "frame_00000001.png") as image:
                still_frame = image.convert("RGB")
            for frame_path in validation_clip.glob("frame_*.png"):
                still_frame.save(frame_path)
            with self.assertRaisesRegex(RuntimeError, "at least 16 unique frames"):
                audit_video_sources(root, "Licensed video sources with training rights confirmed.")

    def test_resume_restores_optimizer_and_continues_remaining_epochs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            output = root / "resume-output"
            common = [
                "train_pulse_framegen.py",
                "--data", str(root),
                "--output", str(output),
                "--epochs", "2",
                "--batch-size", "2",
                "--patch-size", "32",
                "--num-workers", "0",
                "--max-train-triplets", "4",
                "--max-validation-triplets", "4",
                "--device", "cpu",
                "--seed", "20261219",
                "--dataset-provenance",
                "Original synthetic fixture frames; rights and source manifest declared for smoke testing.",
            ]
            with patch("sys.argv", common + ["--max-epochs-this-run", "1"]):
                main()
            checkpoint_path = output / "last_training_state.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["schema_version"], 3)
            self.assertEqual(checkpoint["model_architecture_version"], 2)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["epochs_planned"], 2)
            with patch("sys.argv", common + ["--resume", str(checkpoint_path)]):
                main()
            report = json.loads((output / "training_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["epochs"], 2)
            self.assertEqual(len(report["history"]), 2)
            self.assertFalse(report["amp_enabled"])

    def test_rejects_source_group_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            manifest_path = root / "dataset_sources.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["sources"][0]["split"] = "val"
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Source-group leakage or missing frames"):
                audit_video_sources(root, "Licensed video sources with training rights confirmed.")


if __name__ == "__main__":
    unittest.main()
