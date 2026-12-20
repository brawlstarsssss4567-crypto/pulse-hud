"""Capability-gated V6 track planner; it plans work but does not execute inference."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Sequence

from contracts import (
    Backend, CapabilitySnapshot, ExecutionPlan, FrameDescriptor,
    ModelManifest, RuntimeRejected, RuntimeRequest, Track, build_execution_plan,
)

PIPELINE_ORDER = (
    Track.RTX_DENOISE, Track.SPATIAL_SR, Track.TEMPORAL_SR, Track.FRAME_GENERATION,
)


@dataclass(frozen=True, slots=True)
class TrackDecision:
    track: Track
    status: str
    plan: ExecutionPlan | None
    reason: str


@dataclass(frozen=True, slots=True)
class PipelinePlan:
    decisions: tuple[TrackDecision, ...]
    execution_order: tuple[Track, ...]
    all_requested_ready: bool
    degraded: bool


def build_pipeline_plan(
    frame: FrameDescriptor,
    capabilities: CapabilitySnapshot,
    models: Mapping[Track, ModelManifest],
    *,
    requested_tracks: Sequence[Track] = PIPELINE_ORDER,
    preferred_backends: Sequence[Backend] = (
        Backend.VULKAN, Backend.NNAPI, Backend.XNNPACK, Backend.CPU,
    ),
    max_working_set_bytes: int | None = None,
    allow_cpu: bool = True,
) -> PipelinePlan:
    """Plan a safe multi-track frame path from runtime capabilities and manifests.

    Spatial SR is mandatory. Missing or unsupported optional tracks are reported
    as skipped. Returned ExecutionPlans are control-plane metadata, not proof of
    native inference dispatch or renderer integration.
    """
    requested = tuple(requested_tracks)
    if not requested:
        raise ValueError("At least the spatial track must be requested.")
    if len(set(requested)) != len(requested):
        raise ValueError("requested_tracks cannot contain duplicates.")
    if Track.SPATIAL_SR not in requested:
        raise ValueError("The V6 pipeline requires the spatial fallback track.")
    if any(track not in PIPELINE_ORDER for track in requested):
        raise ValueError("requested_tracks contains an unknown pipeline track.")

    order = tuple(track for track in PIPELINE_ORDER if track in requested)
    memory_budget = max_working_set_bytes or capabilities.available_memory_bytes
    decisions: list[TrackDecision] = []
    execution_order: list[Track] = []
    degraded = False
    all_ready = True

    for track in order:
        model = models.get(track)
        if model is None:
            reason = "No model manifest was supplied for this track."
            decisions.append(TrackDecision(track, "SKIPPED_MODEL_MISSING", None, reason))
            all_ready = False
            if track is Track.SPATIAL_SR:
                raise RuntimeRejected("The mandatory spatial model manifest is missing.")
            continue

        request = RuntimeRequest(
            track=track, frame=frame, model=model,
            preferred_backends=tuple(preferred_backends),
            max_working_set_bytes=memory_budget,
            require_signed_model=True, allow_cpu=allow_cpu,
            allow_degraded=True, enable_optional_ray_query=False,
        )
        try:
            plan = build_execution_plan(request, capabilities)
        except RuntimeRejected as error:
            decisions.append(TrackDecision(track, "SKIPPED_UNAVAILABLE", None, str(error)))
            all_ready = False
            if track is Track.SPATIAL_SR:
                raise
            continue

        status = "READY"
        if plan.mode.value != "full":
            status = "READY_DEGRADED"
            degraded = True
        decisions.append(TrackDecision(track, status, plan, plan.reason))
        execution_order.append(track)

    return PipelinePlan(
        decisions=tuple(decisions), execution_order=tuple(execution_order),
        all_requested_ready=all_ready, degraded=degraded,
    )
