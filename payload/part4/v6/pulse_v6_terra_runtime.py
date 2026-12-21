"""Terra policy adapter over the existing capability-gated V6 Torch runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from contracts import Backend, CapabilitySnapshot, FrameDescriptor, ModelManifest, RuntimeRejected, Track
from pulse_v6_runtime import PULSEV6InferenceInputs, PULSEV6InferenceResult, PULSEV6TorchRuntime
from pulse_v6_terra import (
    TerraFrameFeatures,
    TerraPlan,
    TerraProfile,
    build_terra_plan,
)


@dataclass(frozen=True, slots=True)
class PULSEV6TerraInferenceResult:
    terra_plan: TerraPlan
    runtime_result: PULSEV6InferenceResult


class PULSEV6TerraRuntime(PULSEV6TorchRuntime):
    """Run selected Terra experts through the existing safe V6 runtime.

    Terra makes the product-level expert decision first. The inherited V6
    pipeline then performs its existing signed-manifest, capability, provider,
    memory, thermal and track-input checks. It is not possible for Terra to
    bypass the shared runtime safety policy.
    """

    def __init__(
        self,
        model_modules,
        model_manifests: Mapping[Track, ModelManifest],
        *,
        terra_manifest_path: Path | None = None,
    ) -> None:
        super().__init__(model_modules, model_manifests)
        self.terra_manifest_path = Path(terra_manifest_path) if terra_manifest_path else None

    @staticmethod
    def requested_tracks_for_plan(plan: TerraPlan) -> tuple[Track, ...]:
        """Convert selected Terra experts to the exact V6 runtime track enum."""
        if not plan.selected_tracks or "spatial_sr" not in plan.selected_tracks:
            raise RuntimeRejected("Terra has no usable spatial fallback; inference is rejected.")
        try:
            tracks = tuple(Track(track) for track in plan.selected_tracks)
        except ValueError as error:
            raise RuntimeRejected(f"Terra selected an unsupported runtime track: {error}") from error
        if len(set(tracks)) != len(tracks):
            raise RuntimeRejected("Terra plan contains duplicate runtime tracks.")
        return tracks

    def infer_terra(
        self,
        frame: FrameDescriptor,
        capabilities: CapabilitySnapshot,
        inputs: PULSEV6InferenceInputs,
        features: TerraFrameFeatures,
        *,
        profile: TerraProfile | str = TerraProfile.RESEARCH,
        allow_experimental_temporal: bool = True,
        allow_experimental_motion: bool = True,
        allow_experimental_rtx: bool = False,
        preferred_backends: Sequence[Backend] = (Backend.CPU,),
        max_working_set_bytes: int | None = None,
    ) -> PULSEV6TerraInferenceResult:
        """Plan experts, then execute only those experts through V6 runtime."""
        terra_plan = build_terra_plan(
            features,
            manifest_path=self.terra_manifest_path,
            profile=profile,
            allow_experimental_temporal=allow_experimental_temporal,
            allow_experimental_motion=allow_experimental_motion,
            allow_experimental_rtx=allow_experimental_rtx,
        )
        requested_tracks = self.requested_tracks_for_plan(terra_plan)

        missing_manifests = [
            track.value for track in requested_tracks
            if track not in self.model_manifests or track not in self.model_modules
        ]
        if missing_manifests:
            raise RuntimeRejected(
                "Terra selected experts that are not loaded with verified manifests: "
                + ", ".join(missing_manifests)
            )

        runtime_result = super().infer(
            frame,
            capabilities,
            inputs,
            requested_tracks=requested_tracks,
            preferred_backends=preferred_backends,
            max_working_set_bytes=max_working_set_bytes,
        )
        return PULSEV6TerraInferenceResult(
            terra_plan=terra_plan,
            runtime_result=runtime_result,
        )
