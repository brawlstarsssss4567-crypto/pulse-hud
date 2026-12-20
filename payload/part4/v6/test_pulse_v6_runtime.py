"""CPU inference tests for the four-track PULSE V6 experimental runtime."""
from __future__ import annotations

import unittest

import torch

from contracts import (
    Backend,
    CapabilitySnapshot,
    FrameDescriptor,
    ModelManifest,
    RuntimeRejected,
    ThermalState,
    Track,
)
from pulse_v6_motion_model import PULSEV6MotionEngineNet
from pulse_v6_rtx_model import PULSEV6NeuralRTXNet
from pulse_v6_runtime import PULSEV6InferenceInputs, PULSEV6TorchRuntime
from pulse_v6_spatial_model import PULSEV6SpatialNet
from pulse_v6_temporal_model import PULSEV6TemporalReconstructionNet


HASH = "b" * 64


def manifest(track: Track, *, spatial_fallback: bool = False, backends=(Backend.CPU,)):
    return ModelManifest(
        model_id=f"pulse-v6-{track.value}",
        version="0.1.0-experimental",
        track=track,
        abi_version="pulse.v6.frame/1",
        model_format="pytorch",
        sha256=HASH,
        signed=True,
        signature_verified=True,
        supported_backends=tuple(backends),
        minimum_api_level=26,
        max_input_pixels=2_000_000,
        estimated_peak_memory_bytes=16 * 1024 * 1024,
        supports_spatial_fallback=spatial_fallback,
    )


def capabilities(**overrides):
    values = dict(
        device_class="cpu-test",
        android_api_level=35,
        installed_providers=("cpu",),
        vulkan_compute=False,
        vulkan_ray_query=False,
        nnapi=False,
        xnnpack=False,
        max_input_pixels=2_000_000,
        available_memory_bytes=512 * 1024 * 1024,
        thermal_state=ThermalState.NORMAL,
    )
    values.update(overrides)
    return CapabilitySnapshot(**values)


def frame(**overrides):
    values = dict(
        width=64,
        height=64,
        pixel_format="rgba32f",
        color_space="linear-srgb",
        sequence_id="cpu-smoke-sequence",
        timestamp_ms=1000,
        has_depth=True,
        has_view_normals=True,
        has_albedo=True,
        has_noisy_radiance=True,
        has_forward_motion=True,
        has_backward_motion=True,
        has_future_frame=True,
        has_history=True,
        estimated_input_bytes=32 * 1024 * 1024,
    )
    values.update(overrides)
    return FrameDescriptor(**values)


def small_modules():
    return {
        Track.RTX_DENOISE: PULSEV6NeuralRTXNet(base_channels=8),
        Track.SPATIAL_SR: PULSEV6SpatialNet(channels=8, depth=1, heads=2, window_size=4),
        Track.TEMPORAL_SR: PULSEV6TemporalReconstructionNet(
            spatial_channels=8,
            spatial_depth=1,
            spatial_heads=2,
            spatial_window_size=4,
            temporal_channels=8,
            temporal_blocks=1,
            max_motion_pixels=16.0,
        ),
        Track.FRAME_GENERATION: PULSEV6MotionEngineNet(
            channels=8, blocks=1, max_motion_pixels=8.0,
        ),
    }


class PULSEV6RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.modules = small_modules()
        self.manifests = {
            track: manifest(track, spatial_fallback=(track is Track.TEMPORAL_SR))
            for track in Track
        }
        self.runtime = PULSEV6TorchRuntime(self.modules, self.manifests)
        self.current = torch.rand(1, 3, 64, 64)
        self.previous = torch.rand_like(self.current)
        self.inputs = PULSEV6InferenceInputs(
            current_lr=self.current,
            rtx_guides=torch.cat((
                self.current,
                torch.rand(1, 1, 64, 64),
                torch.rand(1, 3, 64, 64) * 2.0 - 1.0,
                torch.rand(1, 3, 64, 64),
            ), dim=1),
            previous_lr=self.previous,
            backward_flow=torch.zeros(1, 2, 64, 64),
            motion_confidence=torch.ones(1, 1, 64, 64),
            scene_guides=torch.rand(1, 7, 64, 64),
            frame0_hr=torch.rand(1, 3, 128, 128),
            frame2_hr=torch.rand(1, 3, 128, 128),
        )

    def test_all_four_tracks_execute_and_return_expected_shapes(self):
        result = self.runtime.infer(frame(), capabilities(), self.inputs)
        self.assertEqual(result.plan.execution_order, (
            Track.RTX_DENOISE,
            Track.SPATIAL_SR,
            Track.TEMPORAL_SR,
            Track.FRAME_GENERATION,
        ))
        self.assertEqual(tuple(result.outputs["denoised_radiance"].shape), (1, 3, 64, 64))
        self.assertEqual(tuple(result.outputs["spatial_rgb"].shape), (1, 3, 128, 128))
        self.assertEqual(tuple(result.outputs["temporal_rgb"].shape), (1, 3, 128, 128))
        self.assertEqual(tuple(result.outputs["intermediate_rgb"].shape), (1, 3, 128, 128))
        self.assertTrue(result.plan.all_requested_ready)

    def test_optional_tracks_can_be_omitted_without_faking_execution(self):
        result = self.runtime.infer(
            frame(), capabilities(), self.inputs,
            requested_tracks=(Track.SPATIAL_SR,),
        )
        self.assertEqual(list(result.outputs), ["spatial_rgb"])
        self.assertEqual(result.plan.execution_order, (Track.SPATIAL_SR,))

    def test_camera_cut_uses_temporal_spatial_fallback(self):
        with torch.inference_mode():
            expected_temporal_fallback = self.modules[Track.TEMPORAL_SR].spatial_model(self.current)
        result = self.runtime.infer(
            frame(camera_cut=True, has_history=False),
            capabilities(),
            PULSEV6InferenceInputs(current_lr=self.current),
            requested_tracks=(Track.SPATIAL_SR, Track.TEMPORAL_SR),
        )
        self.assertTrue(torch.equal(
            result.outputs["temporal_rgb"], expected_temporal_fallback
        ))
        self.assertTrue(result.plan.degraded)

    def test_missing_rtx_guides_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, "rtx_guides"):
            self.runtime.infer(
                frame(), capabilities(),
                PULSEV6InferenceInputs(current_lr=self.current),
                requested_tracks=(Track.RTX_DENOISE, Track.SPATIAL_SR),
            )

    def test_torch_runner_refuses_a_non_cpu_execution_plan(self):
        module = PULSEV6SpatialNet(channels=8, depth=1, heads=2, window_size=4)
        runtime = PULSEV6TorchRuntime(
            {Track.SPATIAL_SR: module},
            {Track.SPATIAL_SR: manifest(
                Track.SPATIAL_SR, backends=(Backend.VULKAN, Backend.CPU)
            )},
        )
        device_caps = capabilities(
            installed_providers=("vulkan", "cpu"),
            vulkan_compute=True,
        )
        with self.assertRaisesRegex(RuntimeRejected, "CPU only"):
            runtime.infer(
                frame(), device_caps, PULSEV6InferenceInputs(current_lr=self.current),
                requested_tracks=(Track.SPATIAL_SR,),
                preferred_backends=(Backend.VULKAN, Backend.CPU),
            )


if __name__ == "__main__":
    unittest.main()
