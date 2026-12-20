"""CPU-only tests for PULSE V6 contracts."""
from dataclasses import replace
import unittest

from contracts import (
    Backend,
    BenchmarkEvidence,
    CapabilitySnapshot,
    ContractError,
    FrameDescriptor,
    ModelManifest,
    PlanMode,
    PromotionPolicy,
    RuntimeRejected,
    RuntimeRequest,
    ThermalState,
    TemporalHistoryState,
    Track,
    TrainingContract,
    build_execution_plan,
    check_temporal_history,
    evaluate_candidate,
    fingerprint_json,
    validate_resume,
)


HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
SCENES = tuple(f"scene-{index:03d}" for index in range(100))


def make_capabilities(**overrides):
    values = dict(
        device_class="android-midrange-test",
        android_api_level=35,
        installed_providers=("nnapi", "xnnpack", "cpu", "vulkan"),
        vulkan_compute=True,
        vulkan_ray_query=False,
        nnapi=True,
        xnnpack=True,
        max_input_pixels=4_000_000,
        available_memory_bytes=512 * 1024 * 1024,
        thermal_state=ThermalState.NORMAL,
    )
    values.update(overrides)
    return CapabilitySnapshot(**values)


def make_frame(track=Track.SPATIAL_SR, **overrides):
    values = dict(
        width=1280,
        height=720,
        pixel_format="rgba16f",
        color_space="linear-srgb",
        sequence_id="sequence-001",
        timestamp_ms=1000,
    )
    if track is Track.TEMPORAL_SR:
        values.update(has_depth=True, has_forward_motion=True, has_history=True)
    elif track is Track.RTX_DENOISE:
        values.update(
            has_noisy_radiance=True,
            has_depth=True,
            has_view_normals=True,
            has_albedo=True,
        )
    elif track is Track.FRAME_GENERATION:
        values.update(
            has_future_frame=True,
            has_forward_motion=True,
            has_backward_motion=True,
            has_depth=True,
        )
    values.update(overrides)
    return FrameDescriptor(**values)


def make_model(track=Track.SPATIAL_SR, **overrides):
    values = dict(
        model_id="pulse-v6-test",
        version="0.1.0",
        track=track,
        abi_version="pulse.v6.frame/1",
        model_format="onnx",
        sha256=HASH_A,
        signed=True,
        signature_verified=True,
        supported_backends=(Backend.NNAPI, Backend.XNNPACK, Backend.CPU),
        minimum_api_level=26,
        max_input_pixels=4_000_000,
        estimated_peak_memory_bytes=64 * 1024 * 1024,
    )
    values.update(overrides)
    return ModelManifest(**values)


def make_request(track=Track.SPATIAL_SR, **overrides):
    values = dict(
        track=track,
        frame=make_frame(track),
        model=make_model(track),
        preferred_backends=(Backend.NNAPI, Backend.XNNPACK, Backend.CPU),
        max_working_set_bytes=128 * 1024 * 1024,
    )
    values.update(overrides)
    return RuntimeRequest(**values)


def make_training(**overrides):
    values = dict(
        track=Track.SPATIAL_SR,
        recipe_sha256=HASH_A,
        dataset_content_sha256=HASH_B,
        train_split_sha256=HASH_A,
        validation_split_sha256=HASH_B,
        test_split_sha256=HASH_C,
        seed=7,
        optimizer_id="adamw",
        loss_id="mse",
        target_epochs=10,
        completed_epochs=5,
    )
    # Use distinct source split hashes in valid examples.
    values.update(
        train_split_sha256="1" * 64,
        validation_split_sha256="2" * 64,
        test_split_sha256="3" * 64,
    )
    values.update(overrides)
    return TrainingContract(**values)


def make_evidence(**overrides):
    values = dict(
        scene_ids=SCENES,
        dataset_content_sha256=HASH_A,
        protocol_id="pulse-frozen-x2-v1",
        dataset_split="test",
        psnr_db=30.0,
        ssim=0.90,
        latency_ms=10.0,
        peak_memory_bytes=100_000_000,
        lpips=0.12,
    )
    values.update(overrides)
    return BenchmarkEvidence(**values)


class RuntimeContractTests(unittest.TestCase):
    def test_spatial_plan_uses_first_available_preferred_provider(self):
        plan = build_execution_plan(make_request(), make_capabilities())
        self.assertEqual(plan.backend, Backend.NNAPI)
        self.assertEqual(plan.mode, PlanMode.FULL)

    def test_provider_fallback_uses_confirmed_xnnpack(self):
        caps = make_capabilities(nnapi=False, installed_providers=("xnnpack", "cpu"))
        request = make_request()
        plan = build_execution_plan(request, caps)
        self.assertEqual(plan.backend, Backend.XNNPACK)
        self.assertEqual(plan.fallback_chain, (Backend.XNNPACK, Backend.CPU))

    def test_no_declared_runtime_provider_is_rejected(self):
        caps = make_capabilities(
            nnapi=False,
            xnnpack=False,
            vulkan_compute=False,
            installed_providers=(),
        )
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(make_request(), caps)

    def test_unsigned_model_is_rejected(self):
        model = make_model(signed=False, signature_verified=False)
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(make_request(model=model), make_capabilities())

    def test_track_model_mismatch_is_rejected(self):
        request = make_request(track=Track.TEMPORAL_SR, model=make_model(Track.SPATIAL_SR))
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(request, make_capabilities())

    def test_temporal_track_requires_depth_and_motion(self):
        frame = make_frame(Track.TEMPORAL_SR, has_forward_motion=False)
        request = make_request(track=Track.TEMPORAL_SR, frame=frame)
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(request, make_capabilities())

    def test_temporal_camera_cut_uses_only_declared_spatial_fallback(self):
        frame = make_frame(Track.TEMPORAL_SR, has_history=False, camera_cut=True)
        model = make_model(Track.TEMPORAL_SR, supports_spatial_fallback=True)
        request = make_request(track=Track.TEMPORAL_SR, frame=frame, model=model)
        plan = build_execution_plan(request, make_capabilities())
        self.assertFalse(plan.temporal_history_enabled)
        self.assertEqual(plan.mode, PlanMode.REDUCED_QUALITY)

    def test_temporal_camera_cut_without_fallback_is_rejected(self):
        frame = make_frame(Track.TEMPORAL_SR, has_history=False, camera_cut=True)
        request = make_request(track=Track.TEMPORAL_SR, frame=frame)
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(request, make_capabilities())

    def test_rtx_track_requires_aligned_guides(self):
        frame = make_frame(Track.RTX_DENOISE, has_albedo=False)
        request = make_request(track=Track.RTX_DENOISE, frame=frame)
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(request, make_capabilities())

    def test_frame_generation_requires_bidirectional_motion(self):
        frame = make_frame(Track.FRAME_GENERATION, has_backward_motion=False)
        request = make_request(track=Track.FRAME_GENERATION, frame=frame)
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(request, make_capabilities())

    def test_critical_thermal_state_suspends_inference(self):
        caps = make_capabilities(thermal_state=ThermalState.CRITICAL)
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(make_request(), caps)

    def test_severe_thermal_state_returns_degraded_plan(self):
        caps = make_capabilities(thermal_state=ThermalState.SEVERE)
        plan = build_execution_plan(make_request(), caps)
        self.assertEqual(plan.mode, PlanMode.REDUCED_QUALITY)

    def test_memory_limit_is_enforced(self):
        request = make_request(max_working_set_bytes=1024)
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(request, make_capabilities())

    def test_optional_ray_query_forces_vulkan_provider(self):
        request = make_request(
            track=Track.RTX_DENOISE,
            frame=make_frame(Track.RTX_DENOISE),
            model=make_model(
                Track.RTX_DENOISE,
                supported_backends=(Backend.NNAPI, Backend.VULKAN),
            ),
            preferred_backends=(Backend.NNAPI, Backend.VULKAN),
            enable_optional_ray_query=True,
        )
        plan = build_execution_plan(
            request, make_capabilities(vulkan_ray_query=True)
        )
        self.assertEqual(plan.backend, Backend.VULKAN)
        self.assertTrue(plan.ray_query_enabled)

    def test_optional_ray_query_requires_runtime_capability(self):
        frame = make_frame(Track.RTX_DENOISE)
        request = make_request(
            track=Track.RTX_DENOISE,
            frame=frame,
            model=make_model(Track.RTX_DENOISE, supported_backends=(Backend.VULKAN,)),
            preferred_backends=(Backend.VULKAN,),
            enable_optional_ray_query=True,
        )
        with self.assertRaises(RuntimeRejected):
            build_execution_plan(request, make_capabilities(vulkan_ray_query=False))


class TemporalHistoryTests(unittest.TestCase):
    def setUp(self):
        self.previous = TemporalHistoryState(
            "seq", 1920, 1080, "linear-srgb", "rgba16f", 1000
        )
        self.current = replace(self.previous, timestamp_ms=1016)

    def test_compatible_history_is_reused(self):
        decision = check_temporal_history(self.previous, self.current)
        self.assertTrue(decision.reusable)

    def test_camera_cut_invalidates_history(self):
        decision = check_temporal_history(
            self.previous, replace(self.current, camera_cut=True)
        )
        self.assertFalse(decision.reusable)

    def test_sequence_change_invalidates_history(self):
        decision = check_temporal_history(
            self.previous, replace(self.current, sequence_id="other")
        )
        self.assertFalse(decision.reusable)

    def test_large_time_gap_invalidates_history(self):
        decision = check_temporal_history(
            self.previous, replace(self.current, timestamp_ms=1200), max_gap_ms=100
        )
        self.assertFalse(decision.reusable)

    def test_non_monotonic_time_invalidates_history(self):
        decision = check_temporal_history(
            self.previous, replace(self.current, timestamp_ms=999)
        )
        self.assertFalse(decision.reusable)


class TrainingAndQualityTests(unittest.TestCase):
    def test_resume_can_extend_epoch_budget(self):
        previous = make_training(target_epochs=5, completed_epochs=5)
        requested = make_training(target_epochs=10, completed_epochs=5)
        validate_resume(previous, requested)

    def test_resume_rejects_changed_recipe(self):
        previous = make_training()
        requested = make_training(recipe_sha256="9" * 64)
        with self.assertRaises(RuntimeRejected):
            validate_resume(previous, requested)

    def test_resume_rejects_changed_dataset(self):
        previous = make_training()
        requested = make_training(dataset_content_sha256="9" * 64)
        with self.assertRaises(RuntimeRejected):
            validate_resume(previous, requested)

    def test_split_fingerprints_must_be_disjoint(self):
        with self.assertRaises(ContractError):
            make_training(test_split_sha256="1" * 64)

    def test_candidate_research_acceptance_and_production_are_separate(self):
        incumbent = make_evidence(psnr_db=34.8)
        candidate = make_evidence(psnr_db=35.1, ssim=0.901, lpips=0.11)
        decision = evaluate_candidate(incumbent, candidate)
        self.assertTrue(decision.research_accepted)
        self.assertTrue(decision.production_ready)

    def test_candidate_is_not_accepted_without_required_psnr_gain(self):
        incumbent = make_evidence(psnr_db=30.0)
        candidate = make_evidence(psnr_db=30.02)
        decision = evaluate_candidate(incumbent, candidate)
        self.assertFalse(decision.research_accepted)

    def test_candidate_is_rejected_for_quality_regression(self):
        incumbent = make_evidence()
        candidate = make_evidence(psnr_db=30.2, ssim=0.89)
        decision = evaluate_candidate(incumbent, candidate)
        self.assertFalse(decision.research_accepted)
        self.assertTrue(any("SSIM" in reason for reason in decision.reasons))

    def test_candidate_is_rejected_for_latency_regression(self):
        incumbent = make_evidence()
        candidate = make_evidence(psnr_db=30.2, latency_ms=11.0)
        decision = evaluate_candidate(incumbent, candidate)
        self.assertFalse(decision.research_accepted)

    def test_candidate_requires_same_test_content_and_protocol(self):
        incumbent = make_evidence()
        candidate = make_evidence(
            psnr_db=30.2, dataset_content_sha256=HASH_B, protocol_id="different"
        )
        decision = evaluate_candidate(incumbent, candidate)
        self.assertFalse(decision.research_accepted)

    def test_candidate_rejects_non_finite_metrics(self):
        incumbent = make_evidence()
        candidate = make_evidence(psnr_db=float("nan"))
        decision = evaluate_candidate(incumbent, candidate)
        self.assertFalse(decision.research_accepted)

    def test_candidate_requires_unique_independent_test_scenes(self):
        repeated = SCENES[:-1] + (SCENES[0],)
        incumbent = make_evidence(scene_ids=repeated)
        candidate = make_evidence(scene_ids=repeated, psnr_db=30.2)
        decision = evaluate_candidate(incumbent, candidate)
        self.assertFalse(decision.research_accepted)

    def test_candidate_psnr_below_35_can_be_research_accepted_only(self):
        incumbent = make_evidence(psnr_db=30.0)
        candidate = make_evidence(psnr_db=30.2, ssim=0.901, lpips=0.11)
        decision = evaluate_candidate(incumbent, candidate)
        self.assertTrue(decision.research_accepted)
        self.assertFalse(decision.production_ready)

    def test_configuration_fingerprint_is_deterministic(self):
        first = fingerprint_json({"lr": 0.001, "batch": 8})
        second = fingerprint_json({"batch": 8, "lr": 0.001})
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
