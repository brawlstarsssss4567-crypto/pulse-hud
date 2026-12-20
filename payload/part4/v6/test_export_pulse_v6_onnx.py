"""Tests for the V6 Android export evidence and ONNX tile ABI."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from pulse_v6_spatial_model import PULSEV6SpatialNet
from export_pulse_v6_onnx import (
    ARCHITECTURE,
    build_manifest,
    canonical_json_sha256,
    export_onnx,
    validate_v6_export_evidence,
)


class V6ExportEvidenceTests(unittest.TestCase):
    def evidence(self):
        training = {
            "architecture": ARCHITECTURE,
            "model_architecture_version": 6,
            "architecture_config": {"channels": 48, "depth": 4, "heads": 4, "window_size": 8},
            "warm_started": True,
            "dataset_provenance": "Phips LUCID CC0-1.0 audited historical photo union",
            "dataset_audit_sha256": "a" * 64,
            "checkpoint_sha256": "b" * 64,
            "train_images_used": 6782,
            "train_images_audited": 6782,
            "validation_images_used": 512,
            "validation_images_audited": 512,
            "epochs": 20,
            "epochs_planned": 20,
            "best_validation_psnr_db": 35.1,
        }
        source_manifest = {
            "format": "pulse.v6.historical-photo-union.v2",
            "dataset_id": "PULSE-HISTORICAL-LUCID-PLUS-HC512",
            "license": "cc0-1.0",
            "train_images": 6782,
            "validation_scenes": 512,
            "train_source_overlap": 0,
            "validation_source_overlap": 0,
            "historical_training": {
                "license": "cc0-1.0",
                "unique_source_photos_after_deduplication": 2686,
            },
            "new_training": {"license": "cc0-1.0", "source_photos": 4096},
            "previous_v6_training": {"all_previous_v6_sources_restored": True},
        }
        source_manifest_sha = hashlib.sha256(
            (json.dumps(source_manifest, ensure_ascii=False, indent=2) + "\n").encode()
        ).hexdigest()
        audit = {
            "train_images": 6782,
            "validation_images": 512,
            "exact_content_overlap": 0,
            "lucid_source_split": {
                "dataset_id": "PULSE-HISTORICAL-LUCID-PLUS-HC512",
                "train_source_photos": 6782,
                "validation_source_photos": 512,
                "train_source_overlap": 0,
                "validation_source_overlap": 0,
                "historical_source_photos": 2686,
                "new_source_photos": 4096,
                "manifest_sha256": source_manifest_sha,
            },
        }
        training["dataset_audit_sha256"] = canonical_json_sha256(audit)
        benchmark = {
            "model": ARCHITECTURE,
            "model_architecture_version": 6,
            "checkpoint_sha256": "b" * 64,
            "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
            "tile_size": 64,
            "benchmark_pairs_sha256": "d" * 64,
            "images_evaluated": 512,
            "dataset_provenance": training["dataset_provenance"],
            "training_metrics_sha256": "f" * 64,
            "training_dataset_audit_sha256": training["dataset_audit_sha256"],
            "pulse_global_psnr_db": 35.2,
            "bicubic_global_psnr_db": 34.8,
            "pulse_mean_ssim": 0.92,
            "bicubic_mean_ssim": 0.90,
        }
        comparison = {
            "benchmark_pairs_sha256": "d" * 64,
            "images_evaluated": 512,
            "v5": {"checkpoint_sha256": "e" * 64, "psnr_db": 35.10, "mean_ssim": 0.919},
            "v6": {"checkpoint_sha256": "b" * 64, "psnr_db": 35.18, "mean_ssim": 0.920},
            "delta": {"psnr_db": 0.08, "ssim": 0.001},
            "v6_beats_v5_on_both_global_metrics": True,
        }
        lpips = {
            "benchmark_pairs_sha256": "d" * 64,
            "images_evaluated": 512,
            "v5_checkpoint_sha256": "e" * 64,
            "v6_checkpoint_sha256": "b" * 64,
            "v5_mean_lpips": 0.12,
            "v6_mean_lpips": 0.118,
            "delta": -0.002,
        }
        return training, audit, source_manifest, benchmark, comparison, lpips

    def test_complete_source_isolated_evidence_passes(self):
        training, audit, source, benchmark, comparison, lpips = self.evidence()
        result = validate_v6_export_evidence(
            training, audit, source, benchmark, comparison, lpips, "b" * 64,
            hashlib.sha256((json.dumps(source, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            "f" * 64
        )
        self.assertEqual(result["train_images"], 6782)
        self.assertEqual(result["validation_images"], 512)
        self.assertAlmostEqual(result["v5_psnr_delta_db"], 0.08)
        self.assertAlmostEqual(result["v5_lpips_delta"], -0.002)

    def test_export_is_blocked_without_lpips_evidence(self):
        training, audit, source, benchmark, comparison, lpips = self.evidence()
        lpips["v6_mean_lpips"] = None
        with self.assertRaisesRegex(ValueError, "LPIPS"):
            validate_v6_export_evidence(
                training, audit, source, benchmark, comparison, lpips, "b" * 64,
            hashlib.sha256((json.dumps(source, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            "f" * 64
            )

    def test_export_is_blocked_on_source_leakage(self):
        training, audit, source, benchmark, comparison, lpips = self.evidence()
        audit["lucid_source_split"]["train_source_overlap"] = 1
        training["dataset_audit_sha256"] = canonical_json_sha256(audit)
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_v6_export_evidence(
                training, audit, source, benchmark, comparison, lpips, "b" * 64,
            hashlib.sha256((json.dumps(source, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            "f" * 64
            )

    def test_export_is_blocked_if_v6_does_not_beat_v5(self):
        training, audit, source, benchmark, comparison, lpips = self.evidence()
        comparison["delta"]["psnr_db"] = 0.049
        with self.assertRaisesRegex(ValueError, "V5"):
            validate_v6_export_evidence(
                training, audit, source, benchmark, comparison, lpips, "b" * 64,
            hashlib.sha256((json.dumps(source, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            "f" * 64
            )

    def test_export_is_blocked_when_holdout_fingerprint_differs(self):
        training, audit, source, benchmark, comparison, lpips = self.evidence()
        lpips["benchmark_pairs_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "same independent scene pairs"):
            validate_v6_export_evidence(
                training, audit, source, benchmark, comparison, lpips, "b" * 64,
            hashlib.sha256((json.dumps(source, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            "f" * 64
            )

    def test_export_is_blocked_on_invalid_checkpoint_hash(self):
        training, audit, source, benchmark, comparison, lpips = self.evidence()
        training["checkpoint_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "checkpoint hash"):
            validate_v6_export_evidence(
                training, audit, source, benchmark, comparison, lpips, "b" * 64,
            hashlib.sha256((json.dumps(source, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            "f" * 64
            )

    def test_onnx_export_preserves_exact_android_tile_abi(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory(prefix="pulse-v6-onnx-test-") as directory:
            checkpoint = Path(directory) / "small_v6.pt"
            output = Path(directory) / "onnx"
            model = PULSEV6SpatialNet(channels=8, depth=1, heads=2, window_size=4)
            torch.save(model.state_dict(), checkpoint)
            model_path, parity = export_onnx(
                checkpoint, {"channels": 8, "depth": 1, "heads": 2, "window_size": 4}, output
            )
            self.assertTrue(model_path.is_file())
            self.assertLessEqual(parity, 1e-4)

    def test_manifest_has_v6_architecture_and_verified_quality_fields(self):
        training, audit, source, benchmark, comparison, lpips = self.evidence()
        quality = validate_v6_export_evidence(
            training, audit, source, benchmark, comparison, lpips, "b" * 64,
            hashlib.sha256((json.dumps(source, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest(),
            "f" * 64
        )
        with tempfile.TemporaryDirectory(prefix="pulse-v6-manifest-test-") as directory:
            model_path = Path(directory) / "model.onnx"
            model_path.write_bytes(b"onnx test bytes")
            manifest = build_manifest("6.0.0", model_path, training, quality, 0.0)
            self.assertEqual(manifest["modelArchitecture"], ARCHITECTURE)
            self.assertEqual(manifest["modelArchitectureVersion"], 6)
            self.assertEqual(manifest["trainingSampleUnit"], "SOURCE_PHOTO")
            self.assertEqual(manifest["validationImagesUsed"], 512)
            self.assertEqual(manifest["benchmarkV5PsnrDeltaDb"], 0.08)
            self.assertEqual(manifest["benchmarkV5LpipsDelta"], -0.002)


if __name__ == "__main__":
    unittest.main()
