"""Safety and fallback tests for the unified V6 track planner."""
from __future__ import annotations
import unittest

from contracts import (
    Backend, CapabilitySnapshot, FrameDescriptor, ModelManifest,
    RuntimeRejected, ThermalState, Track,
)
from pulse_v6_pipeline import build_pipeline_plan

HASH = "a" * 64


def model(track: Track, *, spatial_fallback: bool = False) -> ModelManifest:
    return ModelManifest(
        model_id=f"pulse-v6-{track.value}", version="0.1.0-experimental",
        track=track, abi_version="pulse.v6.frame/1", model_format="onnx",
        sha256=HASH, signed=True, signature_verified=True,
        supported_backends=(Backend.CPU,), minimum_api_level=26,
        max_input_pixels=2_000_000, estimated_peak_memory_bytes=16 * 1024 * 1024,
        supports_spatial_fallback=spatial_fallback,
    )


def capabilities(**overrides) -> CapabilitySnapshot:
    values = dict(
        device_class="cpu-test", android_api_level=35,
        installed_providers=("cpu",), vulkan_compute=False, vulkan_ray_query=False,
        nnapi=False, xnnpack=False, max_input_pixels=2_000_000,
        available_memory_bytes=512 * 1024 * 1024, thermal_state=ThermalState.NORMAL,
    )
    values.update(overrides)
    return CapabilitySnapshot(**values)


def frame(**overrides) -> FrameDescriptor:
    values = dict(
        width=1280, height=720, pixel_format="rgba16f",
        color_space="linear-srgb", sequence_id="sequence-1", timestamp_ms=1000,
        has_depth=True, has_view_normals=True, has_albedo=True, has_noisy_radiance=True,
        has_forward_motion=True, has_backward_motion=True, has_future_frame=True,
        has_history=True, estimated_input_bytes=32 * 1024 * 1024,
    )
    values.update(overrides)
    return FrameDescriptor(**values)


class PULSEV6PipelineTests(unittest.TestCase):
    def test_all_tracks_are_planned_in_dependency_order(self):
        models = {track: model(track, spatial_fallback=(track is Track.TEMPORAL_SR)) for track in Track}
        result = build_pipeline_plan(frame(), capabilities(), models)
        self.assertEqual(result.execution_order, (
            Track.RTX_DENOISE, Track.SPATIAL_SR, Track.TEMPORAL_SR, Track.FRAME_GENERATION,
        ))
        self.assertTrue(result.all_requested_ready)
        self.assertFalse(result.degraded)

    def test_missing_optional_track_is_reported_as_skipped(self):
        result = build_pipeline_plan(
            frame(), capabilities(), {Track.SPATIAL_SR: model(Track.SPATIAL_SR)},
        )
        self.assertEqual(result.execution_order, (Track.SPATIAL_SR,))
        self.assertFalse(result.all_requested_ready)
        missing = [item for item in result.decisions if item.track is Track.TEMPORAL_SR]
        self.assertEqual(missing[0].status, "SKIPPED_MODEL_MISSING")

    def test_temporal_uses_declared_spatial_fallback_after_camera_cut(self):
        models = {
            Track.SPATIAL_SR: model(Track.SPATIAL_SR),
            Track.TEMPORAL_SR: model(Track.TEMPORAL_SR, spatial_fallback=True),
        }
        result = build_pipeline_plan(
            frame(camera_cut=True), capabilities(), models,
            requested_tracks=(Track.SPATIAL_SR, Track.TEMPORAL_SR),
        )
        temporal = [item for item in result.decisions if item.track is Track.TEMPORAL_SR][0]
        self.assertEqual(temporal.status, "READY_DEGRADED")
        self.assertFalse(temporal.plan.temporal_history_enabled)
        self.assertTrue(result.degraded)

    def test_spatial_track_is_mandatory(self):
        with self.assertRaises(RuntimeRejected):
            build_pipeline_plan(
                frame(), capabilities(),
                {Track.TEMPORAL_SR: model(Track.TEMPORAL_SR, spatial_fallback=True)},
            )

    def test_duplicate_tracks_are_rejected(self):
        with self.assertRaises(ValueError):
            build_pipeline_plan(
                frame(), capabilities(), {Track.SPATIAL_SR: model(Track.SPATIAL_SR)},
                requested_tracks=(Track.SPATIAL_SR, Track.SPATIAL_SR),
            )

    def test_optional_track_with_missing_guides_is_skipped(self):
        models = {
            Track.SPATIAL_SR: model(Track.SPATIAL_SR),
            Track.RTX_DENOISE: model(Track.RTX_DENOISE),
        }
        result = build_pipeline_plan(
            frame(has_albedo=False), capabilities(), models,
            requested_tracks=(Track.SPATIAL_SR, Track.RTX_DENOISE),
        )
        rtx = [item for item in result.decisions if item.track is Track.RTX_DENOISE][0]
        self.assertEqual(rtx.status, "SKIPPED_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
