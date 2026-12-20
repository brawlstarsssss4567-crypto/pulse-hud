"""Experimental CPU execution runtime for the PULSE V6 multi-track pipeline.

This module executes PyTorch research models on CPU after capability/manifest
planning. It is not the Android ONNX/Vulkan runtime and does not capture frames
from third-party games. Native device dispatch remains a separate integration
milestone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import nn

from contracts import (
    Backend,
    CapabilitySnapshot,
    FrameDescriptor,
    ModelManifest,
    RuntimeRejected,
    Track,
)
from pulse_v6_pipeline import PipelinePlan, build_pipeline_plan


@dataclass(frozen=True, slots=True)
class PULSEV6InferenceInputs:
    current_lr: torch.Tensor
    rtx_guides: torch.Tensor | None = None
    previous_lr: torch.Tensor | None = None
    backward_flow: torch.Tensor | None = None
    motion_confidence: torch.Tensor | None = None
    scene_guides: torch.Tensor | None = None
    frame0_hr: torch.Tensor | None = None
    frame2_hr: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class PULSEV6InferenceResult:
    plan: PipelinePlan
    outputs: Mapping[str, torch.Tensor]


class PULSEV6TorchRuntime:
    """Execute the planned V6 tracks with verified CPU model manifests.

    The planner may describe Vulkan/NNAPI/XNNPACK capabilities, but this
    PyTorch runner deliberately accepts CPU plans only. A non-CPU plan must be
    dispatched by the native Android runtime, never silently run on CPU while
    reporting an accelerator provider.
    """

    def __init__(
        self,
        model_modules: Mapping[Track, nn.Module],
        model_manifests: Mapping[Track, ModelManifest],
    ) -> None:
        self.model_modules = dict(model_modules)
        self.model_manifests = dict(model_manifests)
        for track, manifest in self.model_manifests.items():
            if manifest.track is not track:
                raise ValueError(f"Model manifest key does not match track {track.value}.")
            if track not in self.model_modules:
                raise ValueError(f"No loaded PyTorch module was supplied for {track.value}.")
        for track, module in self.model_modules.items():
            if track not in self.model_manifests:
                raise ValueError(f"Loaded module {track.value} has no verified manifest.")
            if not isinstance(module, nn.Module):
                raise TypeError(f"Loaded implementation for {track.value} is not a torch module.")

    @staticmethod
    def _require_tensor(name: str, tensor: torch.Tensor | None) -> torch.Tensor:
        if tensor is None:
            raise ValueError(f"Missing runtime input tensor: {name}.")
        return tensor

    @staticmethod
    def _ensure_cpu(module: nn.Module, track: Track) -> None:
        devices = {parameter.device.type for parameter in module.parameters()}
        if devices and devices != {"cpu"}:
            raise RuntimeRejected(
                f"{track.value} PyTorch model is not on CPU; native accelerator dispatch is required."
            )

    def infer(
        self,
        frame: FrameDescriptor,
        capabilities: CapabilitySnapshot,
        inputs: PULSEV6InferenceInputs,
        *,
        requested_tracks: Sequence[Track] = (
            Track.RTX_DENOISE,
            Track.SPATIAL_SR,
            Track.TEMPORAL_SR,
            Track.FRAME_GENERATION,
        ),
        preferred_backends: Sequence[Backend] = (
            Backend.CPU,
        ),
        max_working_set_bytes: int | None = None,
    ) -> PULSEV6InferenceResult:
        """Plan and execute available CPU tracks; skipped optional tracks stay skipped."""
        manifests = {
            track: self.model_manifests[track]
            for track in requested_tracks
            if track in self.model_manifests
        }
        plan = build_pipeline_plan(
            frame,
            capabilities,
            manifests,
            requested_tracks=requested_tracks,
            preferred_backends=preferred_backends,
            max_working_set_bytes=max_working_set_bytes,
            allow_cpu=True,
        )
        outputs: dict[str, torch.Tensor] = {}
        current_lr = self._require_tensor("current_lr", inputs.current_lr)

        with torch.inference_mode():
            for track in plan.execution_order:
                decision = next(item for item in plan.decisions if item.track is track)
                if decision.plan is None:
                    continue
                if decision.plan.backend is not Backend.CPU:
                    raise RuntimeRejected(
                        f"{track.value} planned {decision.plan.backend.value}; "
                        "PULSEV6TorchRuntime executes CPU only."
                    )
                module = self.model_modules.get(track)
                if module is None:
                    raise RuntimeRejected(f"No loaded runtime module exists for {track.value}.")
                self._ensure_cpu(module, track)
                module.eval()

                if track is Track.RTX_DENOISE:
                    guides = self._require_tensor("rtx_guides", inputs.rtx_guides)
                    outputs["denoised_radiance"] = module(guides)
                elif track is Track.SPATIAL_SR:
                    outputs["spatial_rgb"] = module(current_lr)
                elif track is Track.TEMPORAL_SR:
                    if decision.plan.temporal_history_enabled:
                        previous = self._require_tensor("previous_lr", inputs.previous_lr)
                        flow = self._require_tensor("backward_flow", inputs.backward_flow)
                        outputs["temporal_rgb"] = module(
                            current_lr,
                            previous,
                            flow,
                            inputs.motion_confidence,
                            inputs.scene_guides,
                        )
                    else:
                        outputs["temporal_rgb"] = module(current_lr)
                elif track is Track.FRAME_GENERATION:
                    if not decision.plan.frame_generation_enabled:
                        continue
                    frame0 = self._require_tensor("frame0_hr", inputs.frame0_hr)
                    frame2 = self._require_tensor("frame2_hr", inputs.frame2_hr)
                    if hasattr(module, "forward_with_motion"):
                        prediction, motion = module.forward_with_motion(frame0, frame2)
                        outputs["intermediate_rgb"] = prediction
                        outputs["intermediate_flow_to_frame0"] = motion["flow_to_frame0"]
                        outputs["intermediate_flow_to_frame2"] = motion["flow_to_frame2"]
                        outputs["intermediate_visibility"] = motion["visibility"]
                    else:
                        outputs["intermediate_rgb"] = module(frame0, frame2)

        return PULSEV6InferenceResult(plan=plan, outputs=outputs)
