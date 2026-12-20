from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from astra_temporal_data import AstraTemporalDataset, audit_astra_temporal_dataset
from astra_temporal_model import PULSEAstraTemporalReconstructionNet
from evaluate_astra_temporal import evaluate
from model import PULSEReconstructionNet
from train_astra_temporal import run_training


class AstraTemporalPipelineTests(unittest.TestCase):
    def write_image(self, path: Path, seed: int) -> str:
        rng = np.random.default_rng(seed)
        pixels = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels, mode="RGB").save(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def write_motion(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        flow = np.empty((2, 12, 12), dtype=np.float32)
        flow[0].fill(2.0)
        flow[1].fill(3.0)
        confidence = np.ones((1, 12, 12), dtype=np.float32)
        guides = np.zeros((7, 12, 12), dtype=np.float32)
        np.savez_compressed(path, backward_flow=flow, motion_confidence=confidence, scene_guides=guides)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def make_dataset(self, root: Path) -> None:
        sources = []
        seed_base = 100
        for index, split in enumerate(("train", "validation", "test")):
            source_id = f"{split}-clip"
            previous = f"{split}/{source_id}/previous.png"
            current = f"{split}/{source_id}/current.png"
            motion = f"{split}/{source_id}/motion.npz"
            hashes = {
                "previous_hr": self.write_image(root / previous, seed_base + index * 2),
                "current_hr": self.write_image(root / current, seed_base + index * 2 + 1),
                "motion_npz": self.write_motion(root / motion),
            }
            sources.append({
                "id": source_id,
                "split": split,
                "source_sha256": hashlib.sha256(f"source-{source_id}".encode()).hexdigest(),
                "title": f"Test {source_id}",
                "source_url": f"https://example.org/{source_id}",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "attribution": f"Test attribution for {source_id}",
                "training_allowed": True,
                "commercial_use_allowed": True,
                "samples": [{
                    "id": f"sample-{source_id}",
                    "previous_hr": previous,
                    "current_hr": current,
                    "motion_npz": motion,
                    "sha256": hashes,
                }],
            })
        payload = {
            "schema_version": 1,
            "dataset_provenance": "Synthetic fixtures with explicit source and rights metadata for unit tests.",
            "split_policy": "whole-source-video; no source video crosses train/validation/test",
            "sources": sources,
        }
        root.mkdir(parents=True, exist_ok=True)
        (root / "astra_temporal_manifest.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def small_model(self):
        spatial = PULSEReconstructionNet(channels=8, blocks=4, growth_channels=4)
        return PULSEAstraTemporalReconstructionNet(
            spatial_model=spatial, channels=8, blocks=1, max_motion_pixels=16.0
        )

    def test_audit_and_dataset_return_aligned_tensors(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            audit = audit_astra_temporal_dataset(root, patch_size=8)
            self.assertEqual(audit["sample_counts"], {"train": 1, "validation": 1, "test": 1})
            dataset = AstraTemporalDataset(root, audit, "validation", patch_size=8)
            item = dataset[0]
            self.assertEqual(tuple(item["current_lr"].shape), (3, 8, 8))
            self.assertEqual(tuple(item["previous_lr"].shape), (3, 8, 8))
            self.assertEqual(tuple(item["backward_flow"].shape), (2, 8, 8))
            self.assertEqual(tuple(item["motion_confidence"].shape), (1, 8, 8))
            self.assertEqual(tuple(item["scene_guides"].shape), (7, 8, 8))
            self.assertEqual(tuple(item["target_hr"].shape), (3, 16, 16))

    def test_training_flips_transform_motion_vector_signs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            audit = audit_astra_temporal_dataset(root, patch_size=8)
            dataset = AstraTemporalDataset(root, audit, "train", patch_size=8)
            # Force horizontal and vertical flips while keeping the random crop valid.
            with patch("astra_temporal_data.random.random", side_effect=(0.0, 0.0)):
                item = dataset[0]
            self.assertTrue(torch.all(item["backward_flow"][0] == -2.0))
            self.assertTrue(torch.all(item["backward_flow"][1] == -3.0))
            self.assertEqual(tuple(item["target_hr"].shape), (3, 16, 16))

    def test_audit_rejects_source_leakage_across_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            path = root / "astra_temporal_manifest.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["sources"][2]["source_sha256"] = payload["sources"][0]["source_sha256"]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source video hashes cross"):
                audit_astra_temporal_dataset(root, patch_size=8)

    def test_audit_rejects_motion_tensor_shape_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            motion_path = root / "train/train-clip/motion.npz"
            np.savez_compressed(
                motion_path,
                backward_flow=np.zeros((2, 6, 12), dtype=np.float32),
                motion_confidence=np.ones((1, 12, 12), dtype=np.float32),
            )
            manifest_path = root / "astra_temporal_manifest.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["sources"][0]["samples"][0]["sha256"]["motion_npz"] = hashlib.sha256(
                motion_path.read_bytes()
            ).hexdigest()
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "backward_flow must be"):
                audit_astra_temporal_dataset(root, patch_size=8)

    def test_audit_rejects_bad_asset_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            manifest_path = root / "astra_temporal_manifest.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["sources"][0]["samples"][0]["sha256"]["current_hr"] = "0" * 64
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 does not match"):
                audit_astra_temporal_dataset(root, patch_size=8)

    def test_resume_restores_temporal_optimizer_and_checkpoint_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.make_dataset(root)
            first = run_training(
                root, output, epochs=1, batch_size=1, patch_size=8,
                learning_rate=1e-4, gradient_accumulation_steps=2, gradient_checkpointing=True, device_name="cpu", model=self.small_model(),
            )
            resume = output / "last_training_state.pt"
            self.assertTrue(resume.is_file())
            second = run_training(
                root, output, epochs=1, batch_size=1, patch_size=8,
                learning_rate=1e-4, gradient_accumulation_steps=2,
                gradient_checkpointing=True, device_name="cpu", resume=resume,
                model=self.small_model(),
            )
            self.assertEqual(first["epochs"], 1)
            self.assertEqual(second["epochs"], 1)
            self.assertEqual(len(second["history"]), 1)
            self.assertTrue((output / "best.pt").is_file())

    def test_one_epoch_temporal_training_and_independent_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.make_dataset(root)
            model = self.small_model()
            report = run_training(
                root,
                output,
                epochs=1,
                batch_size=1,
                patch_size=8,
                learning_rate=1e-4,
                device_name="cpu",
                model=model,
            )
            self.assertEqual(report["epochs"], 1)
            self.assertEqual(
                report["training_config"]["architecture_config"]["spatial_model"],
                "PULSEReconstructionNet",
            )
            self.assertEqual(report["training_config"]["gradient_accumulation_steps"], 1)
            self.assertTrue(report["training_config"]["gradient_checkpointing"])
            self.assertFalse(report["test_split_used_for_training"])
            self.assertFalse(report["test_split_used_for_checkpoint_selection"])
            self.assertTrue((output / "best.pt").is_file())
            result = evaluate(
                root,
                output / "best.pt",
                output / "independent_test.json",
                device_name="cpu",
                patch_size=8,
                model=self.small_model(),
            )
            self.assertTrue(result["independent_benchmark"])
            self.assertEqual(result["benchmark_split"], "test")
            self.assertEqual(result["samples_evaluated"], 1)
            self.assertTrue((output / "independent_test.json").is_file())


if __name__ == "__main__":
    unittest.main()
