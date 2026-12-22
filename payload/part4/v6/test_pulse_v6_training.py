"""CPU-only tests for PULSE V6 model, trainer and same-scene comparison."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from compare_pulse_v5_v6 import compare
from pulse_v6_spatial_model import PULSEV6SpatialNet
from train_pulse_v6_spatial import compute_replay_difficulty, compute_spatial_reconstruction_loss, run_training


class V6SpatialModelTests(unittest.TestCase):
    def test_x2_output_shape_and_finite_values(self):
        model = PULSEV6SpatialNet(channels=8, depth=1, heads=2, window_size=4).eval()
        with torch.inference_mode():
            output = model(torch.rand(1, 3, 16, 20))
        self.assertEqual(tuple(output.shape), (1, 3, 32, 40))
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_odd_dimensions_are_supported(self):
        model = PULSEV6SpatialNet(channels=8, depth=1, heads=2, window_size=4).eval()
        with torch.inference_mode():
            output = model(torch.rand(1, 3, 15, 19))
        self.assertEqual(tuple(output.shape), (1, 3, 30, 38))

    def test_model_has_stable_architecture_metadata(self):
        model = PULSEV6SpatialNet(channels=16, depth=2, heads=4, window_size=8)
        self.assertEqual(
            model.architecture_config,
            {"channels": 16, "depth": 2, "heads": 4, "window_size": 8},
        )

    def test_backward_produces_finite_gradients(self):
        model = PULSEV6SpatialNet(channels=8, depth=1, heads=2, window_size=4)
        source = torch.rand(1, 3, 16, 16)
        target = torch.rand(1, 3, 32, 32)
        torch.nn.functional.mse_loss(model(source), target).backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        self.assertTrue(any(gradient is not None for gradient in gradients))
        self.assertTrue(all(gradient is None or torch.isfinite(gradient).all() for gradient in gradients))


class V6DetailAwareLossTests(unittest.TestCase):
    def test_zero_detail_weights_are_exactly_pixel_mse(self):
        prediction = torch.rand(2, 3, 24, 24, requires_grad=True)
        target = torch.rand(2, 3, 24, 24)
        total, per_sample, edge, laplacian = compute_spatial_reconstruction_loss(
            prediction, target, edge_loss_weight=0.0, laplacian_loss_weight=0.0
        )
        torch.testing.assert_close(total, torch.nn.functional.mse_loss(prediction, target))
        self.assertEqual(tuple(per_sample.shape), (2,))
        self.assertEqual(float(edge), 0.0)
        self.assertEqual(float(laplacian), 0.0)

    def test_detail_terms_are_finite_and_backpropagate(self):
        prediction = torch.rand(2, 3, 24, 24, requires_grad=True)
        target = torch.roll(prediction.detach(), shifts=1, dims=-1)
        total, per_sample, edge, laplacian = compute_spatial_reconstruction_loss(
            prediction, target, edge_loss_weight=0.01, laplacian_loss_weight=0.0015
        )
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(per_sample).all())
        self.assertGreater(float(edge), 0.0)
        self.assertGreater(float(laplacian), 0.0)
        total.backward()
        self.assertIsNotNone(prediction.grad)
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_negative_or_unbounded_detail_weights_are_rejected(self):
        prediction = torch.rand(1, 3, 8, 8)
        with self.assertRaises(ValueError):
            compute_spatial_reconstruction_loss(prediction, prediction, edge_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            compute_spatial_reconstruction_loss(prediction, prediction, laplacian_loss_weight=0.2)


    def test_replay_priority_combines_mse_and_detail_errors(self):
        mse = torch.tensor([0.10, 0.10, 0.20])
        edge = torch.tensor([0.00, 0.20, 0.00])
        high = torch.tensor([0.00, 0.10, 0.00])
        priority = compute_replay_difficulty(mse, edge, high)
        torch.testing.assert_close(priority, torch.tensor([0.10, 0.115, 0.20]))
        self.assertGreater(priority[1].item(), mse[1].item())

    def test_zero_replay_detail_weights_preserve_mse_order(self):
        mse = torch.tensor([0.20, 0.10])
        edge = torch.tensor([9.0, 0.0])
        high = torch.tensor([7.0, 0.0])
        priority = compute_replay_difficulty(
            mse, edge, high, edge_weight=0.0, high_frequency_weight=0.0
        )
        torch.testing.assert_close(priority, mse)

    def test_replay_priority_rejects_invalid_metrics_and_weights(self):
        mse = torch.tensor([0.1, 0.2])
        edge = torch.tensor([0.0, 0.1])
        high = torch.tensor([0.0, 0.1])
        with self.assertRaises(ValueError):
            compute_replay_difficulty(mse, edge[:1], high)
        with self.assertRaises(ValueError):
            compute_replay_difficulty(mse, edge, high, edge_weight=float("nan"))
        with self.assertRaises(ValueError):
            compute_replay_difficulty(mse, edge, torch.tensor([0.0, float("inf")]))


class V6TrainingSmokeTests(unittest.TestCase):
    def test_one_epoch_creates_audited_checkpoint_and_metrics(self):
        with tempfile.TemporaryDirectory(prefix="pulse-v6-test-") as directory:
            root = Path(directory) / "dataset"
            output = Path(directory) / "artifacts"
            (root / "train").mkdir(parents=True)
            (root / "val").mkdir(parents=True)
            rng = np.random.default_rng(20261220)
            for split, count in (("train", 2), ("val", 2)):
                for index in range(count):
                    pixels = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
                    Image.fromarray(pixels, mode="RGB").save(root / split / f"{index:02d}.png")
            metrics = run_training(
                root, output, epochs=1, batch_size=1, learning_rate=1e-4,
                num_workers=0, device_name="cpu", max_train_images=2,
                max_validation_images=2, seed=11,
                dataset_provenance="Synthetic random test fixtures; not a licensed production training dataset.",
                replay_fraction=0.0, warmup_epochs=1, gradient_checkpointing=False,
                model_config={"channels": 8, "depth": 1, "heads": 2, "window_size": 4},
            )
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "last_training_state.pt").is_file())
            self.assertEqual(metrics["model_architecture_version"], 6)
            self.assertEqual(metrics["epochs"], 1)
            self.assertEqual(metrics["train_images_used"], 2)


    def test_warm_start_loads_only_model_weights_on_new_audited_data(self):
        with tempfile.TemporaryDirectory(prefix="pulse-v6-warmstart-") as directory:
            root = Path(directory) / "dataset"
            output = Path(directory) / "artifacts"
            initial_path = Path(directory) / "initial.pt"
            (root / "train").mkdir(parents=True)
            (root / "val").mkdir(parents=True)
            rng = np.random.default_rng(42)
            for split in ("train", "val"):
                pixels = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
                Image.fromarray(pixels, mode="RGB").save(root / split / "sample.png")
            initial = PULSEV6SpatialNet(channels=8, depth=1, heads=2, window_size=4)
            torch.save(initial.state_dict(), initial_path)
            metrics = run_training(
                root, output, epochs=1, batch_size=1, learning_rate=1e-4,
                num_workers=0, device_name="cpu", max_train_images=1,
                max_validation_images=1, seed=12,
                dataset_provenance="Synthetic warm-start test fixtures only; not production data.",
                replay_fraction=0.0, warmup_epochs=1, gradient_checkpointing=False,
                model_config={"channels": 8, "depth": 1, "heads": 2, "window_size": 4},
                initialize_from=initial_path, validation_interval=2,
            )
            self.assertTrue(metrics["warm_started"])
            self.assertEqual(metrics["validation_interval"], 2)
            self.assertEqual(metrics["epochs"], 1)
            self.assertEqual(metrics["initial_weights_sha256"], __import__("hashlib").sha256(initial_path.read_bytes()).hexdigest())

    def test_v5_v6_comparison_rejects_different_test_pairs(self):
        base = {
            "benchmark_pairs_sha256": "a" * 64,
            "dataset_provenance": "same benchmark source and licence",
            "images_evaluated": 1,
            "per_image": [{"image": "scene.png", "pulse_psnr_db": 30.0, "pulse_ssim": 0.9}],
            "pulse_global_psnr_db": 30.0,
            "pulse_mean_ssim": 0.9,
        }
        changed = dict(base, benchmark_pairs_sha256="b" * 64)
        with self.assertRaises(ValueError):
            compare(base, changed)

    def test_v5_v6_comparison_reports_quality_delta(self):
        v5 = {
            "benchmark_pairs_sha256": "a" * 64,
            "dataset_provenance": "same benchmark source and licence",
            "images_evaluated": 1,
            "per_image": [{"image": "scene.png", "pulse_psnr_db": 30.0, "pulse_ssim": 0.9}],
            "pulse_global_psnr_db": 30.0,
            "pulse_mean_ssim": 0.9,
        }
        v6 = {
            **v5,
            "per_image": [{"image": "scene.png", "pulse_psnr_db": 30.2, "pulse_ssim": 0.91}],
            "pulse_global_psnr_db": 30.2,
            "pulse_mean_ssim": 0.91,
        }
        result = compare(v5, v6)
        self.assertAlmostEqual(result["delta"]["psnr_db"], 0.2)
        self.assertTrue(result["v6_beats_v5_on_both_global_metrics"])


if __name__ == "__main__":
    unittest.main()
