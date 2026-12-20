from __future__ import annotations

import math
import unittest

from astra_benchmark import (
    TWENTY_X_PSNR_GAIN_DB,
    compare_v4_v5,
)
from astra_spatial_model import ASTRA_SPATIAL_ARCHITECTURE_VERSION


class AstraBenchmarkTests(unittest.TestCase):
    def make_quality(self, psnr: float, *, names=("scene-a.png", "scene-b.png"), provenance=None,
                     model="PULSEReconstructionNet-x2", architecture_version=4):
        rows = [
            {
                "image": name,
                "pulse_psnr_db": psnr,
                "bicubic_psnr_db": psnr - 1.0,
                "gain_db": 1.0,
                "pulse_ssim": 0.9,
                "bicubic_ssim": 0.8,
                "ssim_gain": 0.1,
            }
            for name in names
        ]
        return {
            "schema_version": 1,
            "model": model,
            "model_architecture_version": architecture_version,
            "checkpoint_sha256": "a" * 64,
            "dataset_provenance": provenance or "LUCID held-out CC0 benchmark revision 123",
            "benchmark_pairs_sha256": "c" * 64,
            "scale_factor": 2,
            "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
            "tile_size": 64,
            "images_evaluated": len(rows),
            "pulse_global_psnr_db": psnr,
            "pulse_mean_ssim": 0.9,
            "per_image": rows,
        }

    def make_training(self, throughput: float, **overrides):
        result = {
            "device": "cuda:0",
            "torch_version": "2.8.0+cu128",
            "amp_enabled": True,
            "amp_dtype": "bf16",
            "effective_batch_size": 8,
            "num_workers": 4,
            "prefetch_factor": 4,
            "gradient_checkpointing": False,
            "dataset_audit_sha256": "b" * 64,
            "train_content_sha256": "d" * 64,
            "validation_content_sha256": "e" * 64,
            "history": [{"training_samples_per_second": throughput}],
        }
        result.update(overrides)
        return result

    def compare(self, v4_psnr=30.0, v5_psnr=30.1, v4_speed=50.0, v5_speed=55.0,
                v4_runtime=None, v5_runtime=None, v4_quality=None, v5_quality=None):
        return compare_v4_v5(
            v4_quality or self.make_quality(v4_psnr, model="PULSEReconstructionNet-x2", architecture_version=4),
            v5_quality or self.make_quality(v5_psnr, model="PULSEAstraSpatialReconstructionNet-x2", architecture_version=ASTRA_SPATIAL_ARCHITECTURE_VERSION),
            v4_runtime or self.make_training(v4_speed),
            v5_runtime or self.make_training(v5_speed),
        )

    def test_twenty_x_mse_reduction_requires_about_thirteen_db(self):
        report = self.compare(v4_psnr=27.0, v5_psnr=27.0 + TWENTY_X_PSNR_GAIN_DB)
        quality = report["quality"]
        self.assertAlmostEqual(quality["mse_reduction_factor"], 20.0, places=8)
        self.assertTrue(quality["twenty_x_quality_target_reached"])
        self.assertAlmostEqual(quality["psnr_gain_db"], TWENTY_X_PSNR_GAIN_DB, places=8)

    def test_twenty_x_quality_does_not_claim_twenty_x_training_speed(self):
        report = self.compare(
            v4_psnr=27.0,
            v5_psnr=27.0 + TWENTY_X_PSNR_GAIN_DB,
            v4_speed=50.0,
            v5_speed=55.0,
        )
        self.assertTrue(report["quality"]["twenty_x_quality_target_reached"])
        self.assertFalse(report["training_performance"]["twenty_x_throughput_target_reached"])
        self.assertTrue(report["overall_twenty_x_claim_verified"])

    def test_small_psnr_gain_is_not_reported_as_twenty_x_quality(self):
        report = self.compare(v4_psnr=30.0, v5_psnr=30.1)
        self.assertLess(report["quality"]["mse_reduction_factor"], 2.0)
        self.assertFalse(report["quality"]["twenty_x_quality_target_reached"])
        self.assertFalse(report["overall_twenty_x_claim_verified"])

    def test_twenty_x_throughput_requires_matching_runtime(self):
        report = self.compare(v4_speed=50.0, v5_speed=1000.0)
        self.assertTrue(report["training_performance"]["runtime_comparable"])
        self.assertTrue(report["training_performance"]["twenty_x_throughput_target_reached"])
        self.assertTrue(report["overall_twenty_x_claim_verified"])

    def test_runtime_config_mismatch_blocks_speed_claim(self):
        old = self.make_training(50.0)
        new = self.make_training(2000.0, num_workers=8)
        report = self.compare(v4_runtime=old, v5_runtime=new)
        self.assertFalse(report["training_performance"]["runtime_comparable"])
        self.assertFalse(report["training_performance"]["twenty_x_throughput_target_reached"])
        self.assertIn("num_workers", report["training_performance"]["runtime_control_differences"])

    def test_audit_serialization_difference_does_not_block_identical_dataset_speed_claim(self):
        old = self.make_training(50.0, dataset_audit_sha256="b" * 64)
        new = self.make_training(100.0, dataset_audit_sha256="c" * 64)
        report = self.compare(v4_runtime=old, v5_runtime=new)
        self.assertTrue(report["training_performance"]["dataset_content_match"])
        self.assertTrue(report["training_performance"]["runtime_comparable"])
        self.assertEqual(report["training_performance"]["throughput_speedup"], 2.0)

    def test_different_training_content_blocks_speed_claim(self):
        old = self.make_training(50.0)
        new = self.make_training(2000.0, train_content_sha256="f" * 64)
        report = self.compare(v4_runtime=old, v5_runtime=new)
        self.assertFalse(report["training_performance"]["dataset_content_match"])
        self.assertIn("train_content_sha256", report["training_performance"]["dataset_content_differences"])
        self.assertFalse(report["training_performance"]["runtime_comparable"])

    def test_benchmark_scene_order_must_match(self):
        report_v4 = self.make_quality(30.0, names=("a.png", "b.png"))
        report_v5 = self.make_quality(
            31.0, names=("b.png", "a.png"),
            model="PULSEAstraSpatialReconstructionNet-x2", architecture_version=ASTRA_SPATIAL_ARCHITECTURE_VERSION,
        )
        with self.assertRaises(ValueError):
            self.compare(v4_quality=report_v4, v5_quality=report_v5)

    def test_benchmark_pair_content_hash_must_match(self):
        report_v4 = self.make_quality(30.0)
        report_v5 = self.make_quality(
            31.0, model="PULSEAstraSpatialReconstructionNet-x2", architecture_version=ASTRA_SPATIAL_ARCHITECTURE_VERSION
        )
        report_v5["benchmark_pairs_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "byte-identical ordered"):
            self.compare(v4_quality=report_v4, v5_quality=report_v5)

    def test_benchmark_provenance_must_match(self):
        report_v4 = self.make_quality(30.0, provenance="Dataset revision A with CC0 licence")
        report_v5 = self.make_quality(
            31.0, provenance="Dataset revision B with CC0 licence",
            model="PULSEAstraSpatialReconstructionNet-x2", architecture_version=ASTRA_SPATIAL_ARCHITECTURE_VERSION,
        )
        with self.assertRaises(ValueError):
            self.compare(v4_quality=report_v4, v5_quality=report_v5)

    def test_duplicate_scene_names_and_non_finite_metrics_are_rejected(self):
        duplicate = self.make_quality(30.0, names=("a.png", "a.png"))
        with self.assertRaises(ValueError):
            self.compare(v4_quality=duplicate)
        invalid = self.make_quality(float("nan"))
        with self.assertRaises(ValueError):
            self.compare(v4_quality=invalid)

    def test_training_metrics_need_completed_epoch_throughput(self):
        bad = self.make_training(50.0, history=[])
        with self.assertRaises(ValueError):
            self.compare(v4_runtime=bad)


if __name__ == "__main__":
    unittest.main()
