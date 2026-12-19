"""Dataset loading tests for the PULSE RTX Neural trainer."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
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


    def test_cpu_training_smoke_writes_resumable_sampler_and_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "paired-render-data"
            data_root.mkdir()
            scenes = []

            scene_specs = [
                ("train-a", "train", 1),
                ("train-b", "train", 2),
                ("validation-a", "validation", 3),
                ("test-a", "test", 4),
            ]
            for scene_id, split, offset in scene_specs:
                relative = f"{split}/{scene_id}/tile.npz"
                tile_path = data_root / relative
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                noisy_value = 0.15 + offset * 0.05
                np.savez_compressed(
                    tile_path,
                    noisy_color=np.full((64, 64, 3), noisy_value, dtype=np.float32),
                    clean_color=np.full((64, 64, 3), min(noisy_value + 0.1, 0.95), dtype=np.float32),
                    linear_depth=np.full((64, 64, 1), 0.2 + offset * 0.05, dtype=np.float32),
                    view_normals=np.broadcast_to(
                        np.array([0.0, 0.0, 1.0], dtype=np.float32), (64, 64, 3)
                    ).copy(),
                    diffuse_albedo=np.full((64, 64, 3), 0.3 + offset * 0.05, dtype=np.float32),
                )
                scenes.append({
                    "scene_id": scene_id,
                    "source_group_id": f"source-{scene_id}",
                    "split": split,
                    "source_sha256": hashlib.sha256(scene_id.encode("utf-8")).hexdigest(),
                    "source_url": f"https://example.org/{scene_id}",
                    "attribution": "PULSE integration-test fixture",
                    "license": "CC0-1.0",
                    "commercial_use_allowed": True,
                    "training_use_confirmed": True,
                    "render_engine": "Test fixture",
                    "render_engine_version": "1",
                    "clean_reference_method": "paired synthetic clean target",
                    "noisy_spp": 4,
                    "reference_spp": 64,
                    "tiles": [{
                        "tile_id": "tile-000001",
                        "file": relative,
                        "sha256": hashlib.sha256(tile_path.read_bytes()).hexdigest(),
                    }],
                })

            manifest = {
                "schema_version": 1,
                "pipeline": "PULSE_RTX_NEURAL_DENOISE",
                "tile_size": 64,
                "radiance_encoding": "linear_rgb_float32",
                "radiance_peak": 1.0,
                "depth_far": 100.0,
                "guide_order": [
                    "noisy_color.rgb", "linear_depth.r", "view_normals.xyz", "diffuse_albedo.rgb"
                ],
                "scenes": scenes,
            }
            (data_root / "rt_denoise_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            output_root = root / "training-output"
            script = Path(__file__).with_name("train_pulse_neural_denoiser.py")
            result = subprocess.run(
                [
                    sys.executable, str(script),
                    "--data", str(data_root),
                    "--output", str(output_root),
                    "--epochs", "2",
                    "--batch-size", "1",
                    "--learning-rate", "0.0001",
                    "--active-learning-replay-fraction", "0.5",
                    "--active-learning-warmup-epochs", "0",
                    "--device", "cpu",
                    "--seed", "1234",
                ],
                cwd=Path(__file__).parent,
                text=True,
                capture_output=True,
                timeout=300,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)

            for artifact in ("best.pt", "last_training_state.pt", "dataset_audit.json",
                             "training_metrics.json", "experiment_ledger.jsonl"):
                self.assertTrue((output_root / artifact).is_file(), msg=artifact)

            training_metrics = json.loads(
                (output_root / "training_metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(training_metrics["epochs"], 2)
            self.assertEqual(training_metrics["active_learning_last_epoch"]["replay_draw_count"], 1)
            self.assertEqual(training_metrics["active_learning_last_epoch"]["dataset_size"], 2)

            checkpoint = torch.load(
                output_root / "last_training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            sampler_state = checkpoint["active_learning_sampler_state"]
            self.assertEqual(sampler_state["current_epoch"], 2)
            self.assertTrue(bool(sampler_state["observed"].all()))

            ledger = (output_root / "experiment_ledger.jsonl").read_text(encoding="utf-8")
            record = json.loads(ledger.strip())
            self.assertEqual(record["track"], "rtx_neural_denoise")
            self.assertEqual(record["gate"]["status"], "PENDING_INDEPENDENT_TEST")


if __name__ == "__main__":
    unittest.main()
