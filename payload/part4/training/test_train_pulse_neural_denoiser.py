"""Dataset loading tests for the PULSE RTX Neural trainer."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from train_pulse_neural_denoiser import RTDenoiseTileDataset


class RTDenoiseTileDatasetTests(unittest.TestCase):
    def make_dataset(self, root: Path) -> None:
        scenes = []
        for split in ("train", "validation", "test"):
            relative = f"{split}/scene-{split}/tile.npz"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                noisy_color=np.full((64, 64, 3), 0.25, dtype=np.float32),
                clean_color=np.full((64, 64, 3), 0.50, dtype=np.float32),
                linear_depth=np.full((64, 64, 1), 0.75, dtype=np.float32),
                view_normals=np.broadcast_to(
                    np.array([0.0, 0.0, 1.0], dtype=np.float32), (64, 64, 3)
                ).copy(),
                diffuse_albedo=np.full((64, 64, 3), 0.40, dtype=np.float32),
            )
            scenes.append({
                "scene_id": f"scene-{split}",
                "split": split,
                "tiles": [{"file": relative}],
            })
        (root / "rt_denoise_manifest.json").write_text(json.dumps({
            "schema_version": 1,
            "radiance_peak": 1.0,
            "scenes": scenes,
        }), encoding="utf-8")

    def test_channel_order_normalization_and_target_pairing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            dataset = RTDenoiseTileDataset(root, "train", 1.0, training=False, return_index=True)
            guides, target, index = dataset[0]
            self.assertEqual(index, 0)
            self.assertEqual(tuple(guides.shape), (10, 64, 64))
            self.assertEqual(tuple(target.shape), (3, 64, 64))
            self.assertTrue(torch.allclose(guides[:3], torch.full((3, 64, 64), 0.25)))
            self.assertTrue(torch.allclose(guides[3:4], torch.full((1, 64, 64), 0.75)))
            self.assertTrue(torch.allclose(guides[4:7], torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1).expand(3, 64, 64)))
            self.assertTrue(torch.allclose(guides[7:10], torch.full((3, 64, 64), 0.40)))
            self.assertTrue(torch.allclose(target, torch.full((3, 64, 64), 0.50)))

    def test_validation_dataset_returns_pair_without_index_or_augmentation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            dataset = RTDenoiseTileDataset(root, "validation", 1.0, training=False)
            item = dataset[0]
            self.assertEqual(len(item), 2)
            self.assertEqual(tuple(item[0].shape), (10, 64, 64))

    def test_rejects_bad_split_peak_and_empty_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            with self.assertRaises(ValueError):
                RTDenoiseTileDataset(root, "test-hidden", 1.0)
            with self.assertRaises(ValueError):
                RTDenoiseTileDataset(root, "train", 0.0)
            with self.assertRaisesRegex(ValueError, "split must be train"):
                RTDenoiseTileDataset(root, "missing-split", 1.0)


if __name__ == "__main__":
    unittest.main()
