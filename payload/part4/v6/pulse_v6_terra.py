"""PULSE V6 Terra multi-track selection policy.

Terra coordinates independently trained spatial, temporal, neural-denoising and
motion experts. It deliberately does not average incompatible model weights or
claim that a research checkpoint is production-ready.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_TRACKS = ("spatial_sr", "temporal_sr", "rtx_denoise", "frame_generation")
_PIPELINE_ORDER = ("rtx_denoise", "spatial_sr", "temporal_sr", "frame_generation")


class TerraManifestError(ValueError):
    """Raised when a Terra model registry is incomplete or inconsistent."""


class TerraProfile(str, Enum):
    RESEARCH = "research"
    PRODUCTION = "production"


@dataclass(frozen=True, slots=True)
class TerraFrameFeatures:
    """Input facts supplied by the owned renderer or native integration."""

    has_color: bool = True
    has_noisy_radiance: bool = False
    has_depth: bool = False
    has_view_normals: bool = False
    has_albedo: bool = False
    has_history: bool = False
    history_compatible: bool = False
    camera_cut: bool = False
    has_forward_motion: bool = False
    has_backward_motion: bool = False
    has_frame_pair: bool = False


@dataclass(frozen=True, slots=True)
class TerraTrackDecision:
    track: str
    status: str
    selected: bool
    checkpoint_sha256: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class TerraPlan:
    profile: TerraProfile
    selected_tracks: tuple[str, ...]
    decisions: tuple[TerraTrackDecision, ...]
    production_ready: bool

    @property
    def can_execute_spatial_fallback(self) -> bool:
        return "spatial_sr" in self.selected_tracks


def load_terra_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = Path(path) if path is not None else Path(__file__).with_name("terra-manifest.json")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TerraManifestError(f"Cannot read Terra registry: {error}") from error
    validate_terra_manifest(payload)
    return payload


def validate_terra_manifest(payload: Mapping[str, Any]) -> None:
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise TerraManifestError("Unsupported Terra manifest schema.")
    if payload.get("product") != "PULSE V6 Terra":
        raise TerraManifestError("Unexpected Terra product identity.")
    candidates = payload.get("candidates")
    if not isinstance(candidates, Mapping):
        raise TerraManifestError("Terra candidates must be an object.")
    missing = [track for track in _REQUIRED_TRACKS if track not in candidates]
    if missing:
        raise TerraManifestError(f"Terra registry is missing tracks: {', '.join(missing)}")
    for track in _REQUIRED_TRACKS:
        item = candidates[track]
        if not isinstance(item, Mapping):
            raise TerraManifestError(f"{track} candidate must be an object.")
        checkpoint = item.get("checkpoint")
        evidence = item.get("evidence")
        if not isinstance(checkpoint, Mapping) or not isinstance(evidence, Mapping):
            raise TerraManifestError(f"{track} needs checkpoint and evidence records.")
        digest = checkpoint.get("sha256")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise TerraManifestError(f"{track} checkpoint SHA-256 is invalid.")
        if not isinstance(checkpoint.get("source_run_id"), int) or checkpoint["source_run_id"] < 1:
            raise TerraManifestError(f"{track} source_run_id is invalid.")
        if not isinstance(checkpoint.get("artifact_id"), int) or checkpoint["artifact_id"] < 1:
            raise TerraManifestError(f"{track} artifact_id is invalid.")
        if not isinstance(evidence.get("independent_test"), bool):
            raise TerraManifestError(f"{track} independent_test status must be explicit.")
        if not isinstance(evidence.get("independent_test_source_groups"), int):
            raise TerraManifestError(f"{track} independent_test_source_groups must be an integer.")


def _track_decision(
    track: str,
    status: str,
    selected: bool,
    checkpoint_sha256: str | None,
    reason: str,
) -> TerraTrackDecision:
    return TerraTrackDecision(track, status, selected, checkpoint_sha256, reason)


def build_terra_plan(
    features: TerraFrameFeatures,
    *,
    manifest: Mapping[str, Any] | None = None,
    manifest_path: Path | None = None,
    profile: TerraProfile | str = TerraProfile.RESEARCH,
    allow_experimental_temporal: bool = True,
    allow_experimental_motion: bool = True,
    allow_experimental_rtx: bool = False,
) -> TerraPlan:
    """Select experts only when the input ABI and evidence gates are satisfied.

    Research mode allows the promising temporal and motion adapters on compatible
    inputs. Neural RTX remains opt-in because its current test gain is effectively
    zero. Production mode requires a promotion-grade real-world independent test
    for each selected track; none of the current artifacts meets that requirement.
    """
    selected_profile = TerraProfile(profile)
    registry = dict(manifest) if manifest is not None else load_terra_manifest(manifest_path)
    validate_terra_manifest(registry)
    candidates: Mapping[str, Any] = registry["candidates"]

    decisions: dict[str, TerraTrackDecision] = {}
    selected: set[str] = set()

    spatial = candidates["spatial_sr"]
    spatial_sha = spatial["checkpoint"]["sha256"]
    spatial_evidence = spatial["evidence"]
    spatial_production_ok = (
        spatial_evidence.get("production_gate_passed") is True
        and spatial_evidence.get("dataset_kind") == "real_world"
        and spatial_evidence.get("independent_test") is True
        and spatial_evidence.get("independent_test_source_groups", 0) >= 100
    )

    if not features.has_color:
        decisions["spatial_sr"] = _track_decision(
            "spatial_sr", "BLOCKED_INPUT_MISSING", False, spatial_sha,
            "Vision Core requires a current RGB/color frame.",
        )
    elif selected_profile is TerraProfile.PRODUCTION and not spatial_production_ok:
        decisions["spatial_sr"] = _track_decision(
            "spatial_sr", "BLOCKED_PRODUCTION_GATE", False, spatial_sha,
            "The best spatial checkpoint has validation evidence, not a sealed real-world independent test.",
        )
    else:
        selected.add("spatial_sr")
        decisions["spatial_sr"] = _track_decision(
            "spatial_sr",
            "SELECTED_RESEARCH_FALLBACK" if selected_profile is TerraProfile.RESEARCH else "SELECTED_PRODUCTION",
            True,
            spatial_sha,
            "Vision Core is the mandatory single-frame reconstruction fallback.",
        )

    temporal = candidates["temporal_sr"]
    temporal_sha = temporal["checkpoint"]["sha256"]
    temporal_evidence = temporal["evidence"]
    temporal_inputs_ready = (
        features.has_history
        and features.history_compatible
        and not features.camera_cut
        and features.has_depth
        and features.has_forward_motion
    )
    temporal_quality_ok = (
        float(temporal_evidence.get("gain_db", float("-inf"))) >= 0.01
        and float(temporal_evidence.get("regression_fraction", 1.0)) == 0.0
    )
    temporal_production_ok = (
        temporal_evidence.get("production_gate_passed") is True
        and temporal_evidence.get("dataset_kind") == "real_world"
        and temporal_evidence.get("independent_test") is True
        and temporal_evidence.get("independent_test_source_groups", 0) >= 100
    )
    if not temporal_inputs_ready:
        reason = "Temporal Core needs compatible history, depth and forward motion; camera cuts invalidate history."
        decisions["temporal_sr"] = _track_decision("temporal_sr", "SKIPPED_INPUTS", False, temporal_sha, reason)
    elif selected_profile is TerraProfile.PRODUCTION and not temporal_production_ok:
        decisions["temporal_sr"] = _track_decision(
            "temporal_sr", "BLOCKED_PRODUCTION_GATE", False, temporal_sha,
            "Temporal evidence is from only 16 synthetic source groups and is experimental.",
        )
    elif not allow_experimental_temporal:
        decisions["temporal_sr"] = _track_decision(
            "temporal_sr", "DISABLED_BY_POLICY", False, temporal_sha,
            "Temporal expert use was disabled by the caller.",
        )
    elif not temporal_quality_ok:
        decisions["temporal_sr"] = _track_decision(
            "temporal_sr", "HELD_FOR_QUALITY", False, temporal_sha,
            "Temporal independent-test gain or regression gate did not pass.",
        )
    else:
        selected.add("temporal_sr")
        decisions["temporal_sr"] = _track_decision(
            "temporal_sr", "SELECTED_EXPERIMENTAL", True, temporal_sha,
            "Compatible history is available; current synthetic test showed +0.01875 dB over its spatial fallback.",
        )

    rtx = candidates["rtx_denoise"]
    rtx_sha = rtx["checkpoint"]["sha256"]
    rtx_evidence = rtx["evidence"]
    rtx_inputs_ready = (
        features.has_noisy_radiance
        and features.has_depth
        and features.has_view_normals
        and features.has_albedo
    )
    rtx_gain = float(rtx_evidence.get("gain_over_noisy_db", float("-inf")))
    rtx_threshold = float(rtx_evidence.get("research_min_gain_db", 0.05))
    rtx_production_ok = (
        rtx_evidence.get("production_gate_passed") is True
        and rtx_evidence.get("dataset_kind") == "real_world"
        and rtx_evidence.get("independent_test") is True
        and rtx_evidence.get("independent_test_source_groups", 0) >= 100
    )
    if not rtx_inputs_ready:
        decisions["rtx_denoise"] = _track_decision(
            "rtx_denoise", "SKIPPED_INPUTS", False, rtx_sha,
            "Neural RTX needs noisy radiance plus depth, view normals and albedo guides.",
        )
    elif selected_profile is TerraProfile.PRODUCTION and not rtx_production_ok:
        decisions["rtx_denoise"] = _track_decision(
            "rtx_denoise", "BLOCKED_PRODUCTION_GATE", False, rtx_sha,
            "The current denoiser has only 16 synthetic test tiles and no production-grade real-render evidence.",
        )
    elif rtx_gain < rtx_threshold and not allow_experimental_rtx:
        decisions["rtx_denoise"] = _track_decision(
            "rtx_denoise", "HELD_FOR_QUALITY", False, rtx_sha,
            f"Measured gain ({rtx_gain:.6f} dB) is below the {rtx_threshold:.3f} dB research gate.",
        )
    elif not allow_experimental_rtx and rtx_gain >= rtx_threshold:
        decisions["rtx_denoise"] = _track_decision(
            "rtx_denoise", "DISABLED_BY_POLICY", False, rtx_sha,
            "Neural RTX was not explicitly requested for this profile.",
        )
    else:
        selected.add("rtx_denoise")
        status = "SELECTED_EXPERIMENTAL_LOW_GAIN_OPT_IN" if rtx_gain < rtx_threshold else "SELECTED_EXPERIMENTAL"
        decisions["rtx_denoise"] = _track_decision(
            "rtx_denoise", status, True, rtx_sha,
            "Explicit opt-in accepted the experimental denoiser despite its current low measured gain.",
        )

    motion = candidates["frame_generation"]
    motion_sha = motion["checkpoint"]["sha256"]
    motion_evidence = motion["evidence"]
    motion_inputs_ready = (
        features.has_frame_pair
        and features.has_forward_motion
        and features.has_backward_motion
        and features.has_depth
    )
    motion_quality_ok = (
        float(motion_evidence.get("gain_over_blend_db", float("-inf"))) >= 0.05
        and float(motion_evidence.get("p10_triplet_gain_db", float("-inf"))) > 0.0
        and float(motion_evidence.get("regression_fraction", 1.0)) == 0.0
    )
    motion_production_ok = (
        motion_evidence.get("production_gate_passed") is True
        and motion_evidence.get("dataset_kind") == "real_world"
        and motion_evidence.get("independent_test") is True
        and motion_evidence.get("independent_test_source_groups", 0) >= 100
    )
    if not motion_inputs_ready:
        decisions["frame_generation"] = _track_decision(
            "frame_generation", "SKIPPED_INPUTS", False, motion_sha,
            "Motion Engine needs an endpoint frame pair, bidirectional motion and depth.",
        )
    elif selected_profile is TerraProfile.PRODUCTION and not motion_production_ok:
        decisions["frame_generation"] = _track_decision(
            "frame_generation", "BLOCKED_PRODUCTION_GATE", False, motion_sha,
            "Motion evidence covers 16 synthetic source groups, not a diverse real-world video test.",
        )
    elif not allow_experimental_motion:
        decisions["frame_generation"] = _track_decision(
            "frame_generation", "DISABLED_BY_POLICY", False, motion_sha,
            "Motion Engine use was disabled by the caller.",
        )
    elif not motion_quality_ok:
        decisions["frame_generation"] = _track_decision(
            "frame_generation", "HELD_FOR_QUALITY", False, motion_sha,
            "Motion benchmark failed the gain, lower-decile or regression gate.",
        )
    else:
        selected.add("frame_generation")
        decisions["frame_generation"] = _track_decision(
            "frame_generation", "SELECTED_EXPERIMENTAL", True, motion_sha,
            "Motion Engine beat linear blending by +0.2528 dB with positive lower-decile gain on the current synthetic test.",
        )

    ordered_decisions = tuple(decisions[track] for track in _PIPELINE_ORDER if track in decisions)
    ordered_selected = tuple(track for track in _PIPELINE_ORDER if track in selected)
    production_ready = selected_profile is TerraProfile.PRODUCTION and bool(ordered_selected)
    return TerraPlan(
        profile=selected_profile,
        selected_tracks=ordered_selected,
        decisions=ordered_decisions,
        production_ready=production_ready,
    )
