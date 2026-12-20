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

from train_pulse_neural_denoiser import (
    RTDenoiseTileDataset,
    augment_view_guides,
    combine_denoising_losses,
)
from active_learning_sampler import BoundedShuffleSampler


class RTXLossProfileTests(unittest.TestCase):
    def test_psnr_profile_is_exactly_mean_squared_error(self):
        prediction = torch.rand(2, 3, 16, 16, requires_grad=True)
        target = torch.rand(2, 3, 16, 16)
        loss, per_sample_mse = combine_denoising_losses(prediction, target, profile="psnr")
        self.assertTrue(torch.allclose(loss, torch.nn.functional.mse_loss(prediction, target)))
        self.assertEqual(tuple(per_sample_mse.shape), (2,))

    def test_detail_profile_adds_gradient_supervision_and_backpropagates(self):
        prediction = torch.rand(2, 3, 16, 16, requires_grad=True)
        target = torch.rand(2, 3, 16, 16)
        psnr_loss, _ = combine_denoising_losses(prediction, target, profile="psnr")
        detail_loss, per_sample_mse = combine_denoising_losses(
            prediction, target, profile="detail", gradient_weight=0.1
        )
        self.assertGreaterEqual(float(detail_loss.detach()), float(psnr_loss.detach()))
        self.assertEqual(tuple(per_sample_mse.shape), (2,))
        detail_loss.backward()
        self.assertIsNotNone(prediction.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_invalid_loss_profile_and_weight_are_rejected(self):
        prediction = torch.rand(1, 3, 16, 16)
        with self.assertRaisesRegex(ValueError, "loss profile"):
            combine_denoising_losses(prediction, torch.rand_like(prediction), profile="unknown")
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            combine_denoising_losses(prediction, torch.rand_like(prediction), gradient_weight=float("nan"))


class BoundedShuffleSamplerTests(unittest.TestCase):
    def test_large_epoch_is_a_complete_permutation_with_bounded_buffer(self):
        sampler = BoundedShuffleSampler(100_000, buffer_size=257, seed=77)
        sampler.set_epoch(3)
        indices = list(sampler)
        self.assertEqual(len(indices), 100_000)
        self.assertEqual(len(set(indices)), 100_000)
        self.assertEqual(min(indices), 0)
        self.assertEqual(max(indices), 99_999)
        self.assertEqual(sampler.last_epoch_stats["shuffle_buffer_size"], 257)

    def test_same_seed_and_epoch_reproduce_order_but_next_epoch_changes_it(self):
        first = BoundedShuffleSampler(1000, buffer_size=64, seed=5)
        second = BoundedShuffleSampler(1000, buffer_size=64, seed=5)
        first.set_epoch(2)
        second.set_epoch(2)
        self.assertEqual(list(first), list(second))
        first.set_epoch(3)
        second.set_epoch(3)
        self.assertEqual(list(first), list(second))

    def test_sampler_state_round_trip_restores_generator(self):
        first = BoundedShuffleSampler(1000, buffer_size=64, seed=5)
        first.set_epoch(4)
        state = first.state_dict()
        second = BoundedShuffleSampler(1000, buffer_size=64, seed=5)
        second.load_state_dict(state)
        self.assertEqual(second.current_epoch, 4)
        self.assertEqual(list(first), list(second))

    def test_invalid_buffer_and_mismatched_state_are_rejected(self):
        with self.assertRaises(ValueError):
            BoundedShuffleSampler(100, buffer_size=1)
        first = BoundedShuffleSampler(100, buffer_size=16)
        with self.assertRaisesRegex(ValueError, "dataset size"):
            BoundedShuffleSampler(101, buffer_size=16).load_state_dict(first.state_dict())


class RTDenoiseTileDatasetTests(unittest.TestCase):
    def make_guide_pair(self):
        guides = torch.zeros(10, 4, 4, dtype=torch.float32)
        guides[3] = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        guides[4].fill_(0.25)  # view-space normal X
        guides[5].fill_(0.75)  # view-space normal Y
        guides[6].fill_(0.50)  # view-space normal Z
        guides[7:10].fill_(0.40)
        target = torch.arange(48, dtype=torch.float32).reshape(3, 4, 4)
        return guides, target

    def test_horizontal_flip_negates_view_normal_x_and_keeps_guides_aligned(self):
        guides, target = self.make_guide_pair()
        transformed, transformed_target = augment_view_guides(
            guides, target, horizontal_flip=True
        )
        self.assertTrue(torch.allclose(transformed[4], torch.full((4, 4), -0.25)))
        self.assertTrue(torch.allclose(transformed[5], torch.full((4, 4), 0.75)))
        self.assertTrue(torch.allclose(transformed[3], torch.flip(guides[3], dims=(1,))))
        self.assertTrue(torch.equal(transformed_target, torch.flip(target, dims=(2,))))
        self.assertTrue(torch.equal(guides[4], torch.full((4, 4), 0.25)))

    def test_vertical_flip_negates_view_normal_y_and_keeps_guides_aligned(self):
        guides, target = self.make_guide_pair()
        transformed, transformed_target = augment_view_guides(
            guides, target, vertical_flip=True
        )
        self.assertTrue(torch.allclose(transformed[4], torch.full((4, 4), 0.25)))
        self.assertTrue(torch.allclose(transformed[5], torch.full((4, 4), -0.75)))
        self.assertTrue(torch.allclose(transformed[3], torch.flip(guides[3], dims=(0,))))
        self.assertTrue(torch.equal(transformed_target, torch.flip(target, dims=(1,))))

    def test_counter_clockwise_rotation_rotates_view_normal_xy(self):
        guides, target = self.make_guide_pair()
        transformed, transformed_target = augment_view_guides(
            guides, target, rotate_quarters=1
        )
        self.assertTrue(torch.allclose(transformed[4], torch.full((4, 4), -0.75)))
        self.assertTrue(torch.allclose(transformed[5], torch.full((4, 4), 0.25)))
        self.assertTrue(torch.allclose(transformed[3], torch.rot90(guides[3], 1, (0, 1))))
        self.assertTrue(torch.equal(transformed_target, torch.rot90(target, 1, (1, 2))))

    def test_combined_flips_and_rotation_apply_composed_normal_transform(self):
        guides, target = self.make_guide_pair()
        transformed, transformed_target = augment_view_guides(
            guides, target,
            horizontal_flip=True,
            vertical_flip=True,
            rotate_quarters=1,
        )
        self.assertTrue(torch.allclose(transformed[4], torch.full((4, 4), 0.75)))
        self.assertTrue(torch.allclose(transformed[5], torch.full((4, 4), -0.25)))
        expected_target = torch.rot90(torch.flip(torch.flip(target, (2,)), (1,)), 1, (1, 2))
        self.assertTrue(torch.equal(transformed_target, expected_target))

    def test_rejects_misaligned_guide_shapes_and_invalid_rotation(self):
        guides, target = self.make_guide_pair()
        with self.assertRaisesRegex(ValueError, "aligned CHW"):
            augment_view_guides(guides[:9], target)
        with self.assertRaisesRegex(ValueError, "integer"):
            augment_view_guides(guides, target, rotate_quarters=1.5)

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


    def test_large_corpus_profile_uses_bounded_sampler_without_per_tile_replay_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "paired-render-data"
            data_root.mkdir()
            scenes = []
            for scene_id, split, offset in (
                ("train-a", "train", 1),
                ("train-b", "train", 2),
                ("validation-a", "validation", 3),
                ("test-a", "test", 4),
            ):
                relative = f"{split}/{scene_id}/tile.npz"
                tile_path = data_root / relative
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                noisy = 0.15 + offset * 0.05
                np.savez_compressed(
                    tile_path,
                    noisy_color=np.full((64, 64, 3), noisy, dtype=np.float32),
                    clean_color=np.full((64, 64, 3), noisy + 0.1, dtype=np.float32),
                    linear_depth=np.full((64, 64, 1), 0.3, dtype=np.float32),
                    view_normals=np.broadcast_to(np.array([0, 0, 1], dtype=np.float32), (64, 64, 3)).copy(),
                    diffuse_albedo=np.full((64, 64, 3), 0.4, dtype=np.float32),
                )
                scenes.append({
                    "scene_id": scene_id,
                    "source_group_id": f"source-{scene_id}",
                    "split": split,
                    "source_sha256": hashlib.sha256(scene_id.encode()).hexdigest(),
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
            (data_root / "rt_denoise_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            output_root = root / "bounded-output"
            script = Path(__file__).with_name("train_pulse_neural_denoiser.py")
            result = subprocess.run(
                [
                    sys.executable, str(script), "--data", str(data_root),
                    "--output", str(output_root), "--epochs", "1",
                    "--batch-size", "1", "--device", "cpu",
                    "--streaming-sampler-threshold", "1",
                    "--shuffle-buffer-size", "2",
                    "--gradient-accumulation-steps", "2",
                    "--seed", "55",
                ],
                cwd=Path(__file__).parent, text=True, capture_output=True,
                timeout=300, check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)
            metrics = json.loads((output_root / "training_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["sampler_kind"], "bounded_shuffle_v1")
            self.assertEqual(metrics["active_learning_last_epoch"]["shuffle_buffer_size"], 2)
            self.assertEqual(metrics["active_learning_last_epoch"]["draw_count"], 2)
            self.assertEqual(metrics["history"][0]["training_draws"], 2)
            self.assertEqual(metrics["history"][0]["gradient_accumulation_steps"], 2)
            self.assertGreater(metrics["history"][0]["training_tiles_per_second"], 0)
            checkpoint = torch.load(output_root / "last_training_state.pt", map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["sampler_kind"], "bounded_shuffle_v1")
            self.assertNotIn("difficulty_ema", checkpoint["active_learning_sampler_state"])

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
                    "--loss-profile", "detail",
                    "--gradient-loss-weight", "0.05",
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
            self.assertEqual(training_metrics["loss_config"]["profile"], "detail")
            self.assertEqual(training_metrics["loss_config"]["gradient_weight"], 0.05)
            self.assertEqual(training_metrics["active_learning_last_epoch"]["replay_draw_count"], 1)
            self.assertEqual(training_metrics["active_learning_last_epoch"]["dataset_size"], 2)

            checkpoint = torch.load(
                output_root / "last_training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            sampler_state = checkpoint["active_learning_sampler_state"]
            self.assertEqual(sampler_state["current_epoch"], 2)
            self.assertEqual(checkpoint["loss_config"]["profile"], "detail")
            self.assertTrue(bool(sampler_state["observed"].all()))

            ledger = (output_root / "experiment_ledger.jsonl").read_text(encoding="utf-8")
            record = json.loads(ledger.strip())
            self.assertEqual(record["track"], "rtx_neural_denoise")
            self.assertEqual(record["gate"]["status"], "PENDING_INDEPENDENT_TEST")


if __name__ == "__main__":
    unittest.main()
