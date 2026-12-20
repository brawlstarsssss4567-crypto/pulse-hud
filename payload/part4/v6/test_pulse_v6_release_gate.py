"""Tests for the strict PULSE V6 production release gate."""
from __future__ import annotations

import unittest

from pulse_v6_release_gate import evaluate_release_readiness


def valid_evidence():
    return {
        "schema_version": 1,
        "spatial": {
            "v5_checkpoint_sha256": "a" * 64, "v6_checkpoint_sha256": "b" * 64,
            "same_independent_pairs_verified": True, "independent_scenes": 512,
            "v6_psnr_db": 35.2, "psnr_delta_db": 0.08, "ssim_delta": 0.002, "lpips_delta": -0.003,
            "v5_v6_pair_fingerprint": "f" * 64,
            "v5_p95_latency_ms": 10.0, "v6_p95_latency_ms": 10.2,
            "v5_peak_memory_mb": 100.0, "v6_peak_memory_mb": 102.0,
        },
        "temporal": {
            "checkpoint_sha256": "c" * 64, "independent_sequences": 120,
            "sequence_split_audit_passed": True, "camera_cut_reset_passed": True,
            "occlusion_test_passed": True, "disocclusion_test_passed": True,
            "motion_region_psnr_delta_db": 0.1, "candidate_ghosting_rate": 0.01,
            "baseline_ghosting_rate": 0.02,
        },
        "rtx": {
            "checkpoint_sha256": "d" * 64, "independent_scenes": 120, "hdr_linear_domain": True,
            "noisy_clean_pair_audit_passed": True, "source_split_audit_passed": True,
            "guide_inputs": ["noisy_radiance", "depth", "view_normals", "albedo"],
            "psnr_delta_db": 0.1, "ssim_delta": 0.001, "lpips_delta": -0.001,
        },
        "motion": {
            "checkpoint_sha256": "e" * 64, "independent_sequences": 120,
            "sequence_split_audit_passed": True, "beats_linear_blend": True,
            "disocclusion_test_passed": True, "frame_pacing_test_passed": True,
            "motion_region_psnr_delta_db": 0.1, "p95_latency_ms": 12.0, "frame_budget_ms": 16.67,
        },
        "renderer": {
            "real_buffer_integration_passed": True, "vulkan_sync_or_cpu_fallback_passed": True,
            "end_to_end_four_track_test_passed": True,
            "verified_buffers": ["color", "depth", "view_normals", "albedo", "forward_motion", "backward_motion"],
            "supported_renderers": ["Unity"],
        },
        "android": {
            "device_reports": [
                {"device_class": "entry", "physical_device": True, "all_tracks_inference_verified": True,
                 "thermal_stability_passed": True, "memory_budget_passed": True, "crash_free_session_passed": True,
                 "runtime_provider": "cpu", "api_level": 30},
                {"device_class": "mid", "physical_device": True, "all_tracks_inference_verified": True,
                 "thermal_stability_passed": True, "memory_budget_passed": True, "crash_free_session_passed": True,
                 "runtime_provider": "nnapi", "api_level": 34},
                {"device_class": "flagship", "physical_device": True, "all_tracks_inference_verified": True,
                 "thermal_stability_passed": True, "memory_budget_passed": True, "crash_free_session_passed": True,
                 "runtime_provider": "vulkan", "api_level": 35},
            ],
        },
        "security": {
            "all_model_signatures_verified": True, "model_manifest_hashes_verified": True,
            "apk_signature_verified": True, "release_build_not_debug": True,
        },
    }


class V6ReleaseGateTests(unittest.TestCase):
    def test_complete_evidence_passes(self):
        result = evaluate_release_readiness(valid_evidence())
        self.assertTrue(result["production_ready"])
        self.assertEqual(result["status"], "production_ready")
        self.assertEqual(result["blocker_count"], 0)

    def test_empty_evidence_is_never_promoted(self):
        result = evaluate_release_readiness({})
        self.assertFalse(result["production_ready"])
        self.assertEqual(result["status"], "beta_blocked")
        self.assertGreater(result["blocker_count"], 10)

    def test_spatial_quality_thresholds_are_enforced(self):
        evidence = valid_evidence()
        evidence["spatial"].update({
            "v6_psnr_db": 34.99, "psnr_delta_db": 0.049,
            "ssim_delta": -0.001, "lpips_delta": 0.001,
        })
        result = evaluate_release_readiness(evidence)
        self.assertFalse(result["production_ready"])
        self.assertTrue(any("35 dB" in item for item in result["blockers"]))
        self.assertTrue(any("0.05 dB" in item for item in result["blockers"]))
        self.assertTrue(any("SSIM" in item for item in result["blockers"]))
        self.assertTrue(any("LPIPS" in item for item in result["blockers"]))

    def test_same_scene_fingerprint_and_track_hashes_are_required(self):
        evidence = valid_evidence()
        evidence["spatial"]["same_independent_pairs_verified"] = False
        evidence["rtx"]["checkpoint_sha256"] = "not-a-hash"
        result = evaluate_release_readiness(evidence)
        self.assertFalse(result["production_ready"])
        self.assertTrue(any("same_independent_pairs_verified" in item for item in result["blockers"]))
        self.assertTrue(any("checkpoint_sha256" in item for item in result["blockers"]))

    def test_physical_android_device_class_coverage_is_required(self):
        evidence = valid_evidence()
        evidence["android"]["device_reports"] = evidence["android"]["device_reports"][:2]
        result = evaluate_release_readiness(evidence)
        self.assertFalse(result["production_ready"])
        self.assertTrue(any("flagship" in item for item in result["blockers"]))

    def test_malformed_collection_types_return_blockers_instead_of_crashing(self):
        evidence = valid_evidence()
        evidence["rtx"]["guide_inputs"] = [{}]
        evidence["renderer"]["verified_buffers"] = [{}]
        evidence["android"]["device_reports"][0]["device_class"] = []
        evidence["android"]["device_reports"][0]["runtime_provider"] = {}
        result = evaluate_release_readiness(evidence)
        self.assertFalse(result["production_ready"])
        self.assertTrue(any("guide" in item for item in result["blockers"]))
        self.assertTrue(any("renderer" in item for item in result["blockers"]))

    def test_renderer_and_motion_engine_evidence_is_required(self):
        evidence = valid_evidence()
        evidence["renderer"]["real_buffer_integration_passed"] = False
        evidence["motion"]["beats_linear_blend"] = False
        result = evaluate_release_readiness(evidence)
        self.assertFalse(result["production_ready"])
        self.assertTrue(any("real_buffer_integration_passed" in item for item in result["blockers"]))
        self.assertTrue(any("beats_linear_blend" in item for item in result["blockers"]))


if __name__ == "__main__":
    unittest.main()
