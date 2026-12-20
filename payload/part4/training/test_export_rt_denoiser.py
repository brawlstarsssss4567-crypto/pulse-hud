"""ONNX export contract tests for the PULSE RTX Neural model."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

try:
    import onnx
    import onnxruntime
    import torch
except ImportError:
    onnx = None
    onnxruntime = None
    torch = None

if torch is not None and onnx is not None and onnxruntime is not None:
    from export_rt_denoiser import export_checkpoint
    from neural_denoiser import PULSENeuralDenoiser


@unittest.skipIf(
    torch is None or onnx is None or onnxruntime is None,
    "PyTorch, ONNX and ONNX Runtime are installed only in model-training workflows",
)
class RTDenoiserExportTests(unittest.TestCase):
    def test_exported_onnx_passes_checker_and_cpu_runtime_parity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = PULSENeuralDenoiser().eval()
            checkpoint = root / "best.pt"
            torch.save(model.state_dict(), checkpoint)
            manifest = export_checkpoint(
                checkpoint,
                root / "export",
                radiance_peak=16.0,
                depth_far=1000.0,
                dataset_audit_sha256=hashlib.sha256(b"audit").hexdigest(),
            )
            onnx_path = root / "export" / "model.onnx"
            manifest_path = root / "export" / "manifest.json"
            self.assertTrue(onnx_path.is_file())
            self.assertTrue(manifest_path.is_file())
            onnx.checker.check_model(onnx.load(str(onnx_path)))
            self.assertLessEqual(manifest["onnxRuntimeParityMaxAbsError"], 1e-4)
            self.assertEqual(manifest["inputChannels"], 10)
            self.assertEqual(manifest["outputChannels"], 3)
            self.assertEqual(manifest["tileWidth"], 64)
            self.assertEqual(manifest["fileName"], "model.onnx")
            self.assertFalse(manifest["productionEligible"])
            self.assertFalse(manifest["packageEligible"])
            self.assertEqual(manifest["independentTestStatus"], "NOT_EVALUATED")


if __name__ == "__main__":
    unittest.main()


class RTXPackageEligibilityTests(unittest.TestCase):
    def test_package_gate_requires_full_scale_and_independent_scene_quality(self):
        from export_rt_denoiser import assess_package_eligibility

        evidence = {
            "independent_benchmark": True,
            "benchmark_split": "test",
            "scenes_evaluated": 100,
            "psnr_gain_over_noisy_db": 0.08,
            "mean_ssim_gain": 0.001,
            "research_quality_gate": {"status": "RESEARCH_QUALITY_PASS"},
        }
        passed = assess_package_eligibility(
            training_tiles_used=1_000_000,
            training_epochs=20,
            test_manifest_sha256="a" * 64,
            independent_test_metrics=evidence,
        )
        self.assertTrue(passed["eligible"])
        self.assertFalse(passed["production_eligible"])

        rejected = assess_package_eligibility(
            training_tiles_used=24,
            training_epochs=3,
            test_manifest_sha256="a" * 64,
            independent_test_metrics=evidence,
        )
        self.assertFalse(rejected["eligible"])
        self.assertIn("INSUFFICIENT_TRAINING_TILES", rejected["reasons"])
        self.assertIn("INSUFFICIENT_TRAINING_EPOCHS", rejected["reasons"])

        missing_test = assess_package_eligibility(
            training_tiles_used=1_000_000,
            training_epochs=20,
            test_manifest_sha256="",
            independent_test_metrics=None,
        )
        self.assertFalse(missing_test["eligible"])
        self.assertIn("INDEPENDENT_TEST_NOT_VERIFIED", missing_test["reasons"])
