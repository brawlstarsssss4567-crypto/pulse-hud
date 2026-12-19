from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from evaluate_paired_sr import pair_files, psnr


class PairedSrEvaluationTests(unittest.TestCase):
    def write_image(self, path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)

    def test_pairs_by_relative_path_not_directory_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_image(root / "hr/a/one.png", (128, 128), (1, 2, 3))
            self.write_image(root / "lr/a/one.png", (64, 64), (1, 2, 3))
            self.write_image(root / "hr/b/two.png", (128, 128), (3, 2, 1))
            self.write_image(root / "lr/b/two.png", (64, 64), (3, 2, 1))
            pairs = pair_files(root / "hr", root / "lr")
            self.assertEqual([x[2] for x in pairs], ["a/one.png", "b/two.png"])

    def test_rejects_missing_lr_counterpart(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_image(root / "hr/one.png", (128, 128), (1, 2, 3))
            self.write_image(root / "lr/other.png", (64, 64), (1, 2, 3))
            with self.assertRaisesRegex(RuntimeError, "file sets do not match"):
                pair_files(root / "hr", root / "lr")

    def test_psnr_is_infinite_for_exact_reconstruction(self) -> None:
        target = torch.rand(1, 3, 8, 8)
        self.assertEqual(psnr(target, target), 120.0)

    def test_psnr_improves_when_error_is_smaller(self) -> None:
        target = torch.zeros(1, 3, 8, 8)
        noisy = torch.full_like(target, 0.1)
        cleaner = torch.full_like(target, 0.01)
        self.assertGreater(psnr(cleaner, target), psnr(noisy, target))


if __name__ == "__main__":
    unittest.main()
