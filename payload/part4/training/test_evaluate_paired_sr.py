from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evaluate_paired_sr import pair_files, psnr_from_mse, ssim_score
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

    def test_psnr_is_capped_for_exact_reconstruction(self) -> None:
        self.assertEqual(psnr_from_mse(0.0), 120.0)

    def test_psnr_improves_when_mse_is_smaller(self) -> None:
        self.assertGreater(psnr_from_mse(0.0001), psnr_from_mse(0.01))


if __name__ == "__main__":
    unittest.main()
