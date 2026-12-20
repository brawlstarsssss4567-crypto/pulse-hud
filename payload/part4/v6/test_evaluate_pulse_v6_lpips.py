"""CPU contract tests for the paired V5/V6 LPIPS evidence tool."""
from __future__ import annotations

import unittest

import torch

from evaluate_pulse_v6_lpips import (
    assemble_lpips_report,
    center_crop_x2,
    validate_reference_reports,
)


class FakeMetric(torch.nn.Module):
    net = "fake"

    def forward(self, prediction, target):
        return (prediction - target).abs().mean(dim=(1, 2, 3), keepdim=True)


class V6LpipsContractTests(unittest.TestCase):
    def test_center_crop_preserves_exact_x2_alignment(self):
        low = torch.rand(1, 3, 256, 256)
        high = torch.rand(1, 3, 512, 512)
        low_crop, high_crop = center_crop_x2(low, high, crop_lr_size=128)
        self.assertEqual(tuple(low_crop.shape), (1, 3, 128, 128))
        self.assertEqual(tuple(high_crop.shape), (1, 3, 256, 256))

    def test_crop_rejects_non_x2_or_non_tile_multiple(self):
        with self.assertRaises(ValueError):
            center_crop_x2(torch.rand(1, 3, 256, 256), torch.rand(1, 3, 511, 512), 128)
        with self.assertRaises(ValueError):
            center_crop_x2(torch.rand(1, 3, 256, 256), torch.rand(1, 3, 512, 512), 127)

    def test_report_contains_same_pair_and_checkpoint_fingerprints(self):
        report = assemble_lpips_report(
            v5_scores=[0.1] * 512,
            v6_scores=[0.09] * 512,
            scene_names=[f"scene_{index:04d}.png" for index in range(512)],
            pairs_sha256="a" * 64,
            v5_checkpoint_sha256="b" * 64,
            v6_checkpoint_sha256="c" * 64,
            network="alex",
            crop_lr_size=128,
            package_version="0.1.4",
        )
        self.assertAlmostEqual(report["v5_mean_lpips"], 0.1)
        self.assertAlmostEqual(report["v6_mean_lpips"], 0.09)
        self.assertAlmostEqual(report["delta"], -0.01)
        self.assertTrue(report["v6_no_lpips_regression"])
        self.assertEqual(report["images_evaluated"], 512)

    def test_report_rejects_fewer_than_512_scenes(self):
        with self.assertRaisesRegex(ValueError, "512"):
            assemble_lpips_report(
                v5_scores=[0.1] * 511,
                v6_scores=[0.09] * 511,
                scene_names=[f"scene_{index:04d}.png" for index in range(511)],
                pairs_sha256="a" * 64,
                v5_checkpoint_sha256="b" * 64,
                v6_checkpoint_sha256="c" * 64,
                network="alex",
                crop_lr_size=128,
                package_version="0.1.4",
            )

    def test_reference_validation_rejects_pair_or_checkpoint_mismatch(self):
        v5_training = {"model_architecture_version": 5}
        v6_training = {"model_architecture_version": 6, "architecture": "PULSEV6SpatialNet-x2"}
        v5_report = {"checkpoint_sha256": "b" * 64, "images_evaluated": 512, "benchmark_pairs_sha256": "a" * 64, "dataset_provenance": "same source provenance"}
        v6_report = {"checkpoint_sha256": "c" * 64, "images_evaluated": 512, "benchmark_pairs_sha256": "a" * 64, "dataset_provenance": "same source provenance"}
        comparison = {
            "images_evaluated": 512,
            "benchmark_pairs_sha256": "a" * 64,
            "v5": {"checkpoint_sha256": "b" * 64},
            "v6": {"checkpoint_sha256": "c" * 64},
        }
        validate_reference_reports(
            v5_training, v6_training, v5_report, v6_report, comparison,
            "b" * 64, "c" * 64, "a" * 64, 512,
        )
        with self.assertRaisesRegex(ValueError, "V5 benchmark"):
            validate_reference_reports(
                v5_training, v6_training, {**v5_report, "checkpoint_sha256": "d" * 64},
                v6_report, comparison, "b" * 64, "c" * 64, "a" * 64, 512,
            )


if __name__ == "__main__":
    unittest.main()
