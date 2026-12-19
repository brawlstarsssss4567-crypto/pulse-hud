from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evaluate_paired_sr import pair_files, psnr_from_mse, percentile, ssim_score, run_x2_tiled
try:
    import torch
except ImportError:
    torch = None


class PairedSrEvaluationTests(unittest.TestCase):
    def write_placeholder(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"placeholder image; pairing is filename-only")

    def test_pairs_by_relative_path_not_directory_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_placeholder(root / "hr/a/one.png")
            self.write_placeholder(root / "lr/a/one.png")
            self.write_placeholder(root / "hr/b/two.png")
            self.write_placeholder(root / "lr/b/two.png")
            pairs = pair_files(root / "hr", root / "lr")
            self.assertEqual([x[2] for x in pairs], ["a/one.png", "b/two.png"])

    def test_rejects_missing_lr_counterpart(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_placeholder(root / "hr/one.png")
            self.write_placeholder(root / "lr/other.png")
            with self.assertRaisesRegex(RuntimeError, "file sets do not match"):
                pair_files(root / "hr", root / "lr")

    @unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
    def test_x2_tiled_runner_uses_exact_64_by_64_runtime_tiles(self):
        from torch import nn
        from torch.nn import functional as F

        class RecordingUpscaler(nn.Module):
            def __init__(self):
                super().__init__()
                self.shapes = []

            def forward(self, tile):
                self.shapes.append(tuple(tile.shape))
                return F.interpolate(tile, scale_factor=2, mode="nearest")

        model = RecordingUpscaler().eval()
        low = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            actual = run_x2_tiled(model, low)
            expected = F.interpolate(low, scale_factor=2, mode="nearest")
        torch.testing.assert_close(actual, expected)
        self.assertEqual(model.shapes, [(1, 3, 64, 64)])

    @unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
    def test_x2_tiled_runner_stitches_and_crops_non_multiple_dimensions(self):
        from torch import nn
        from torch.nn import functional as F

        class RecordingUpscaler(nn.Module):
            def __init__(self):
                super().__init__()
                self.shapes = []

            def forward(self, tile):
                self.shapes.append(tuple(tile.shape))
                return F.interpolate(tile, scale_factor=2, mode="nearest")

        model = RecordingUpscaler().eval()
        low = torch.rand(1, 3, 70, 130)
        with torch.no_grad():
            actual = run_x2_tiled(model, low)
            padded = F.pad(low, (0, 62, 0, 58), mode="replicate")
            expected = F.interpolate(padded, scale_factor=2, mode="nearest")[:, :, :140, :260]
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.shape, (1, 3, 140, 260))
        self.assertEqual(len(model.shapes), 6)
        self.assertTrue(all(shape == (1, 3, 64, 64) for shape in model.shapes))

    @unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
    def test_x2_tiled_runner_rejects_non_android_tile_size(self):
        from torch import nn
        with self.assertRaisesRegex(ValueError, "fixed at 64x64"):
            run_x2_tiled(nn.Identity(), torch.rand(1, 3, 64, 64), tile_size=128)

    def test_percentile_interpolates_between_ordered_values(self) -> None:
        self.assertAlmostEqual(percentile([4.0, 1.0, 3.0, 2.0], 0.25), 1.75)

    def test_percentile_rejects_empty_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            percentile([], 0.5)

    def test_psnr_is_capped_for_exact_reconstruction(self) -> None:
        self.assertEqual(psnr_from_mse(0.0), 120.0)

    def test_psnr_improves_when_mse_is_smaller(self) -> None:
        self.assertGreater(psnr_from_mse(0.0001), psnr_from_mse(0.01))

    @unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
    def test_ssim_is_one_for_identical_images(self) -> None:
        image = torch.rand(1, 3, 32, 32)
        self.assertAlmostEqual(ssim_score(image, image), 1.0, places=5)

    @unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
    def test_ssim_drops_for_perturbed_image(self) -> None:
        image = torch.rand(1, 3, 32, 32)
        perturbed = torch.clamp(image + 0.1, 0.0, 1.0)
        self.assertLess(ssim_score(perturbed, image), 1.0)

    @unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
    def test_ssim_is_finite_and_bounded_for_low_variance_images(self) -> None:
        image = torch.full((1, 3, 32, 32), 0.5, dtype=torch.float32)
        almost_identical = image + 1e-4
        score = ssim_score(almost_identical, image)
        self.assertTrue(torch.isfinite(torch.tensor(score)).item())
        self.assertGreaterEqual(score, -1.0)
        self.assertLessEqual(score, 1.0)

        exact = ssim_score(image, image)
        self.assertAlmostEqual(exact, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
