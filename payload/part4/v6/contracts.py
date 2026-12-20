"""PULSE DLSS V6 Astra foundational contracts.

Standard-library-only contracts for safe runtime planning, temporal history,
training resume compatibility and evidence-based candidate promotion.

These contracts do not execute models, allocate GPU resources or verify
cryptographic signatures. Signature verification belongs to the trusted native
model loader; this module accepts only its explicit verification result.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence


CONTRACT_VERSION = "pulse.v6.contracts/1.0"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class ContractError(ValueError):
    """Raised when an input violates a versioned V6 contract."""


class RuntimeRejected(ContractError):
    """Raised when runtime policy rejects an otherwise well-formed request."""


class Track(str, Enum):
    SPATIAL_SR = "spatial_sr"
    TEMPORAL_SR = "temporal_sr"
    RTX_DENOISE = "rtx_denoise"
    FRAME_GENERATION = "frame_generation"


class Backend(str, Enum):
    VULKAN = "vulkan"
    NNAPI = "nnapi"
    XNNPACK = "xnnpack"
    CPU = "cpu"


class ThermalState(str, Enum):
    NORMAL = "normal"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


class PlanMode(str, Enum):
    FULL = "full"
    REDUCED_QUALITY = "reduced_quality"


@dataclass(frozen=True, slots=True)
class CapabilitySnapshot:
    """Runtime-discovered capabilities; values must come from real probing."""

    device_class: str
    android_api_level: int
    installed_providers: tuple[str, ...]
    vulkan_compute: bool
    vulkan_ray_query: bool
    nnapi: bool
    xnnpack: bool
    max_input_pixels: int
    available_memory_bytes: int
    thermal_state: ThermalState = ThermalState.NORMAL

    def __post_init__(self) -> None:
        if not self.device_class.strip():
            raise ContractError("device_class must be non-empty and non-identifying")
        if self.android_api_level < 1:
            raise ContractError("android_api_level must be positive")
        if self.max_input_pixels < 1 or self.available_memory_bytes < 1:
            raise ContractError("runtime resource limits must be positive")
        if len(set(self.installed_providers)) != len(self.installed_providers):
            raise ContractError("installed_providers must not contain duplicates")


@dataclass(frozen=True, slots=True)
class FrameDescriptor:
    """Semantic frame metadata. Native code must separately validate real buffers."""

    width: int
    height: int
    pixel_format: str
    color_space: str
    sequence_id: str
    timestamp_ms: int
    has_depth: bool = False
    has_view_normals: bool = False
    has_albedo: bool = False
    has_noisy_radiance: bool = False
    has_forward_motion: bool = False
    has_backward_motion: bool = False
    has_future_frame: bool = False
    has_history: bool = False
    camera_cut: bool = False
    estimated_input_bytes: int = 0

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ContractError("frame dimensions must be positive")
        if self.width * self.height > 2**31 - 1:
            raise ContractError("frame pixel count exceeds the supported ABI")
        if not self.pixel_format.strip() or not self.color_space.strip():
            raise ContractError("pixel_format and color_space must be explicit")
        if not self.sequence_id.strip():
            raise ContractError("sequence_id must be explicit")
        if self.timestamp_ms < 0 or self.estimated_input_bytes < 0:
            raise ContractError("timestamps and byte estimates cannot be negative")


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Metadata already parsed by the package loader."""

    model_id: str
    version: str
    track: Track
    abi_version: str
    model_format: str
    sha256: str
    signed: bool
    signature_verified: bool
    supported_backends: tuple[Backend, ...]
    minimum_api_level: int
    max_input_pixels: int
    estimated_peak_memory_bytes: int
    supports_spatial_fallback: bool = False

    def __post_init__(self) -> None:
        if not self.model_id.strip() or not self.version.strip():
            raise ContractError("model_id and version must be non-empty")
        if not self.abi_version.strip() or not self.model_format.strip():
            raise ContractError("abi_version and model_format must be explicit")
        if not _SHA256_RE.fullmatch(self.sha256):
            raise ContractError("model sha256 must be 64 lowercase hexadecimal characters")
        if not self.supported_backends:
            raise ContractError("model must declare at least one supported backend")
        if len(set(self.supported_backends)) != len(self.supported_backends):
            raise ContractError("supported_backends must not contain duplicates")
        if self.minimum_api_level < 1:
            raise ContractError("minimum_api_level must be positive")
        if self.max_input_pixels < 1 or self.estimated_peak_memory_bytes < 1:
            raise ContractError("model resource limits must be positive")


@dataclass(frozen=True, slots=True)
class RuntimeRequest:
    track: Track
    frame: FrameDescriptor
    model: ModelManifest
    preferred_backends: tuple[Backend, ...]
    max_working_set_bytes: int
    require_signed_model: bool = True
    allow_cpu: bool = True
    allow_degraded: bool = True
    enable_optional_ray_query: bool = False

    def __post_init__(self) -> None:
        if self.max_working_set_bytes < 1:
            raise ContractError("max_working_set_bytes must be positive")
        if len(set(self.preferred_backends)) != len(self.preferred_backends):
            raise ContractError("preferred_backends must not contain duplicates")


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    track: Track
    backend: Backend
    mode: PlanMode
    fallback_chain: tuple[Backend, ...]
    temporal_history_enabled: bool
    frame_generation_enabled: bool
    ray_query_enabled: bool
    estimated_peak_memory_bytes: int
    reason: str


def _validate_track_inputs(track: Track, frame: FrameDescriptor) -> None:
    requirements: Mapping[Track, tuple[str, ...]] = {
        Track.SPATIAL_SR: (),
        Track.TEMPORAL_SR: ("has_depth", "has_forward_motion"),
        Track.RTX_DENOISE: (
            "has_noisy_radiance",
            "has_depth",
            "has_view_normals",
            "has_albedo",
        ),
        Track.FRAME_GENERATION: (
            "has_future_frame",
            "has_forward_motion",
            "has_backward_motion",
            "has_depth",
        ),
    }
    missing = [field for field in requirements[track] if not getattr(frame, field)]
    if missing:
        raise RuntimeRejected(
            f"{track.value} input contract is incomplete: missing {', '.join(missing)}"
        )


def _backend_available(backend: Backend, capabilities: CapabilitySnapshot) -> bool:
    providers = set(capabilities.installed_providers)
    if backend is Backend.VULKAN:
        return capabilities.vulkan_compute and "vulkan" in providers
    if backend is Backend.NNAPI:
        return capabilities.nnapi and "nnapi" in providers
    if backend is Backend.XNNPACK:
        return capabilities.xnnpack and "xnnpack" in providers
    return "cpu" in providers


def build_execution_plan(
    request: RuntimeRequest, capabilities: CapabilitySnapshot
) -> ExecutionPlan:
    """Select a safe provider using only declared model/device capabilities."""

    if request.track is not request.model.track:
        raise RuntimeRejected("requested track does not match model manifest")
    if request.require_signed_model and not (
        request.model.signed and request.model.signature_verified
    ):
        raise RuntimeRejected("model package is unsigned or signature is unverified")
    if not request.model.signed and request.model.signature_verified:
        raise RuntimeRejected("an unsigned package cannot have a verified signature")
    if capabilities.android_api_level < request.model.minimum_api_level:
        raise RuntimeRejected("device API level is below the model minimum")

    pixels = request.frame.width * request.frame.height
    if pixels > min(request.model.max_input_pixels, capabilities.max_input_pixels):
        raise RuntimeRejected("frame exceeds model or runtime pixel limit")
    _validate_track_inputs(request.track, request.frame)

    memory_limit = min(
        request.max_working_set_bytes, capabilities.available_memory_bytes
    )
    estimated_total_memory = (
        request.model.estimated_peak_memory_bytes + request.frame.estimated_input_bytes
    )
    if estimated_total_memory > memory_limit:
        raise RuntimeRejected("model plus frame working set exceeds the available memory budget")

    temporal_fallback = (
        request.track is Track.TEMPORAL_SR
        and (not request.frame.has_history or request.frame.camera_cut)
    )
    if temporal_fallback and not request.model.supports_spatial_fallback:
        raise RuntimeRejected(
            "temporal history is unavailable and model has no declared spatial fallback"
        )

    if capabilities.thermal_state is ThermalState.CRITICAL:
        raise RuntimeRejected("critical thermal state: graphics inference is suspended")
    if capabilities.thermal_state is ThermalState.SEVERE and not request.allow_degraded:
        raise RuntimeRejected("severe thermal state and degraded mode is disabled")

    declared = set(request.model.supported_backends)
    preference = request.preferred_backends or request.model.supported_backends
    candidates = [
        backend
        for backend in preference
        if backend in declared
        and (backend is not Backend.CPU or request.allow_cpu)
        and _backend_available(backend, capabilities)
    ]
    if not candidates:
        raise RuntimeRejected("no model-supported runtime provider is available")

    ray_query_enabled = False
    if request.enable_optional_ray_query:
        if request.track is not Track.RTX_DENOISE:
            raise RuntimeRejected("optional ray query is only valid for the RTX track")
        if not capabilities.vulkan_ray_query:
            raise RuntimeRejected("Vulkan ray-query capability was not detected")
        if Backend.VULKAN not in candidates:
            raise RuntimeRejected("ray-query request has no runtime-confirmed Vulkan provider")
        candidates.remove(Backend.VULKAN)
        candidates.insert(0, Backend.VULKAN)
        ray_query_enabled = True

    degraded = (
        capabilities.thermal_state is ThermalState.SEVERE or temporal_fallback
    )
    return ExecutionPlan(
        track=request.track,
        backend=candidates[0],
        mode=PlanMode.REDUCED_QUALITY if degraded else PlanMode.FULL,
        fallback_chain=tuple(candidates),
        temporal_history_enabled=(
            request.track is Track.TEMPORAL_SR and not temporal_fallback
        ),
        frame_generation_enabled=request.track is Track.FRAME_GENERATION and not degraded,
        ray_query_enabled=ray_query_enabled and not degraded,
        estimated_peak_memory_bytes=estimated_total_memory,
        reason=(
            "severe thermal state: reduced-quality policy"
            if capabilities.thermal_state is ThermalState.SEVERE
            else "camera cut or missing history: declared spatial-only temporal fallback"
            if temporal_fallback
            else "selected first runtime-confirmed provider from model-supported preference"
        ),
    )


@dataclass(frozen=True, slots=True)
class TemporalHistoryState:
    sequence_id: str
    width: int
    height: int
    color_space: str
    pixel_format: str
    timestamp_ms: int
    camera_cut: bool = False


@dataclass(frozen=True, slots=True)
class HistoryDecision:
    reusable: bool
    reason: str


def check_temporal_history(
    previous: TemporalHistoryState,
    current: TemporalHistoryState,
    max_gap_ms: int = 100,
) -> HistoryDecision:
    if max_gap_ms < 1:
        raise ContractError("max_gap_ms must be positive")
    if current.camera_cut or previous.camera_cut:
        return HistoryDecision(False, "camera cut invalidates history")
    if previous.sequence_id != current.sequence_id:
        return HistoryDecision(False, "sequence changed")
    if (previous.width, previous.height) != (current.width, current.height):
        return HistoryDecision(False, "resolution changed")
    if (previous.color_space, previous.pixel_format) != (
        current.color_space,
        current.pixel_format,
    ):
        return HistoryDecision(False, "color or pixel format changed")
    gap = current.timestamp_ms - previous.timestamp_ms
    if gap <= 0:
        return HistoryDecision(False, "timestamp is not strictly increasing")
    if gap > max_gap_ms:
        return HistoryDecision(False, "history gap exceeds policy")
    return HistoryDecision(True, "history contract is compatible")


def _valid_sha256(value: str) -> bool:
    return bool(_SHA256_RE.fullmatch(value))


@dataclass(frozen=True, slots=True)
class TrainingContract:
    """Resume contract; recipe hash intentionally excludes the epoch budget."""

    track: Track
    recipe_sha256: str
    dataset_content_sha256: str
    train_split_sha256: str
    validation_split_sha256: str
    test_split_sha256: str
    seed: int
    optimizer_id: str
    loss_id: str
    target_epochs: int
    completed_epochs: int

    def __post_init__(self) -> None:
        hashes = (
            self.recipe_sha256,
            self.dataset_content_sha256,
            self.train_split_sha256,
            self.validation_split_sha256,
            self.test_split_sha256,
        )
        if not all(_valid_sha256(value) for value in hashes):
            raise ContractError("all training and split fingerprints must be SHA-256")
        if len({self.train_split_sha256, self.validation_split_sha256, self.test_split_sha256}) != 3:
            raise ContractError("train/validation/test source fingerprints must be disjoint")
        if self.seed < 0 or self.target_epochs < 1 or self.completed_epochs < 0:
            raise ContractError("invalid seed or epoch count")
        if self.completed_epochs > self.target_epochs:
            raise ContractError("completed_epochs cannot exceed target_epochs")
        if not self.optimizer_id.strip() or not self.loss_id.strip():
            raise ContractError("optimizer_id and loss_id must be explicit")


def validate_resume(previous: TrainingContract, requested: TrainingContract) -> None:
    """Permit epoch-budget extension while preserving the checkpoint's recipe."""

    immutable_fields = (
        "track",
        "recipe_sha256",
        "dataset_content_sha256",
        "train_split_sha256",
        "validation_split_sha256",
        "test_split_sha256",
        "seed",
        "optimizer_id",
        "loss_id",
    )
    changed = [
        name for name in immutable_fields if getattr(previous, name) != getattr(requested, name)
    ]
    if changed:
        raise RuntimeRejected(
            "resume contract changed immutable fields: " + ", ".join(changed)
        )
    if requested.target_epochs < previous.target_epochs:
        raise RuntimeRejected("resume cannot reduce the target epoch budget")
    if requested.completed_epochs != previous.completed_epochs:
        raise RuntimeRejected("requested checkpoint epoch does not match saved checkpoint")


@dataclass(frozen=True, slots=True)
class BenchmarkEvidence:
    scene_ids: tuple[str, ...]
    dataset_content_sha256: str
    protocol_id: str
    dataset_split: str
    psnr_db: float
    ssim: float
    latency_ms: float
    peak_memory_bytes: int
    lpips: float | None = None
    leakage_detected: bool = False

    @property
    def scene_count(self) -> int:
        return len(self.scene_ids)


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    minimum_unique_scenes: int = 100
    minimum_psnr_gain_db: float = 0.05
    maximum_latency_regression_ratio: float = 1.05
    maximum_memory_regression_ratio: float = 1.05
    production_target_psnr_db: float = 35.0

    def __post_init__(self) -> None:
        if self.minimum_unique_scenes < 1:
            raise ContractError("minimum_unique_scenes must be positive")
        if not math.isfinite(self.minimum_psnr_gain_db) or self.minimum_psnr_gain_db < 0:
            raise ContractError("minimum_psnr_gain_db must be finite and non-negative")
        if (
            not math.isfinite(self.maximum_latency_regression_ratio)
            or self.maximum_latency_regression_ratio < 1
        ):
            raise ContractError("latency regression ratio must be finite and >= 1")
        if (
            not math.isfinite(self.maximum_memory_regression_ratio)
            or self.maximum_memory_regression_ratio < 1
        ):
            raise ContractError("memory regression ratio must be finite and >= 1")
        if (
            not math.isfinite(self.production_target_psnr_db)
            or self.production_target_psnr_db <= 0
        ):
            raise ContractError("production_target_psnr_db must be finite and positive")


@dataclass(frozen=True, slots=True)
class QualityDecision:
    research_accepted: bool
    production_ready: bool
    psnr_gain_db: float
    reasons: tuple[str, ...]


def evaluate_candidate(
    incumbent: BenchmarkEvidence,
    candidate: BenchmarkEvidence,
    policy: PromotionPolicy = PromotionPolicy(),
) -> QualityDecision:
    """Compare only identical, frozen, independent test evidence."""

    reasons: list[str] = []
    for label, evidence in (("incumbent", incumbent), ("candidate", candidate)):
        if evidence.dataset_split != "test":
            reasons.append(f"{label}: evidence is not from the test split")
        if not _valid_sha256(evidence.dataset_content_sha256):
            reasons.append(f"{label}: invalid dataset content fingerprint")
        if evidence.leakage_detected:
            reasons.append(f"{label}: source leakage was detected")
        if evidence.scene_count < policy.minimum_unique_scenes:
            reasons.append(f"{label}: insufficient independent scene count")
        if len(set(evidence.scene_ids)) != evidence.scene_count or any(
            not scene_id.strip() for scene_id in evidence.scene_ids
        ):
            reasons.append(f"{label}: scene IDs are empty or duplicated")
        if not evidence.protocol_id.strip():
            reasons.append(f"{label}: benchmark protocol is missing")
        numeric_values = (evidence.psnr_db, evidence.ssim, evidence.latency_ms)
        if not all(math.isfinite(value) for value in numeric_values):
            reasons.append(f"{label}: non-finite benchmark metric")
        if not 0.0 <= evidence.ssim <= 1.0:
            reasons.append(f"{label}: SSIM must be in [0, 1]")
        if evidence.lpips is not None and (
            not math.isfinite(evidence.lpips) or evidence.lpips < 0
        ):
            reasons.append(f"{label}: LPIPS must be finite and non-negative")
        if evidence.latency_ms <= 0 or evidence.peak_memory_bytes <= 0:
            reasons.append(f"{label}: invalid latency or memory measurement")

    if incumbent.dataset_content_sha256 != candidate.dataset_content_sha256:
        reasons.append("incumbent and candidate use different test content")
    if incumbent.protocol_id != candidate.protocol_id:
        reasons.append("incumbent and candidate use different benchmark protocols")
    if incumbent.scene_ids != candidate.scene_ids:
        reasons.append("incumbent and candidate scene ordering/coverage differs")

    psnr_gain = candidate.psnr_db - incumbent.psnr_db
    if psnr_gain < policy.minimum_psnr_gain_db:
        reasons.append("PSNR gain is below the research acceptance threshold")
    if candidate.ssim < incumbent.ssim:
        reasons.append("SSIM regressed")
    if incumbent.lpips is not None and candidate.lpips is None:
        reasons.append("candidate LPIPS evidence is missing")
    if incumbent.lpips is not None and candidate.lpips is not None:
        if candidate.lpips > incumbent.lpips:
            reasons.append("LPIPS regressed")
    if candidate.latency_ms > incumbent.latency_ms * policy.maximum_latency_regression_ratio:
        reasons.append("latency regression exceeds policy")
    if candidate.peak_memory_bytes > (
        incumbent.peak_memory_bytes * policy.maximum_memory_regression_ratio
    ):
        reasons.append("peak memory regression exceeds policy")

    accepted = not reasons
    return QualityDecision(
        research_accepted=accepted,
        production_ready=accepted and candidate.psnr_db >= policy.production_target_psnr_db,
        psnr_gain_db=psnr_gain,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    experiment_id: str
    commit_sha: str
    track: Track
    model_sha256: str
    dataset_content_sha256: str
    protocol_id: str
    seed: int
    psnr_db: float
    ssim: float
    latency_ms: float
    peak_memory_bytes: int
    decision: str

    def to_json(self) -> str:
        if not _COMMIT_RE.fullmatch(self.commit_sha):
            raise ContractError("commit_sha must be a full 40-character Git SHA")
        if not _valid_sha256(self.model_sha256) or not _valid_sha256(
            self.dataset_content_sha256
        ):
            raise ContractError("experiment model and dataset hashes must be SHA-256")
        if not self.experiment_id.strip() or not self.protocol_id.strip():
            raise ContractError("experiment_id and protocol_id must be explicit")
        payload: dict[str, Any] = asdict(self)
        payload["track"] = self.track.value
        payload["contract_version"] = CONTRACT_VERSION
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint_json(value: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 for JSON-compatible configuration data."""

    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
