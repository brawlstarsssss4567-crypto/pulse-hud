"""Strict evidence-based release gate for PULSE DLSS V6 Astra.

A class or successful CPU smoke test is not production evidence. This gate
requires trained track checkpoints, independent quality reports, renderer
integration, physical Android tests, and verified release artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_GUIDES = {"noisy_radiance", "depth", "view_normals", "albedo"}
REQUIRED_BUFFERS = {
    "color", "depth", "view_normals", "albedo",
    "forward_motion", "backward_motion",
}
DEVICE_CLASSES = {"entry", "mid", "flagship"}
VALID_PROVIDERS = {"vulkan", "nnapi", "xnnpack", "cpu"}


def _mapping(value: Any, label: str, blockers: list[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        blockers.append(f"{label}: missing object evidence")
        return {}
    return value


def _number(section: dict[str, Any], key: str, label: str, blockers: list[str]) -> float | None:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        blockers.append(f"{label}: missing or non-finite numeric evidence for '{key}'")
        return None
    return float(value)


def _boolean(section: dict[str, Any], key: str, label: str, blockers: list[str]) -> bool:
    if section.get(key) is not True:
        blockers.append(f"{label}: '{key}' must be explicitly true")
        return False
    return True


def _hash(section: dict[str, Any], key: str, label: str, blockers: list[str]) -> str | None:
    value = section.get(key)
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        blockers.append(f"{label}: '{key}' must be a lowercase SHA-256 digest")
        return None
    return value


def _minimum(section: dict[str, Any], key: str, minimum: int, label: str, blockers: list[str]) -> None:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        blockers.append(f"{label}: '{key}' must be at least {minimum}")


def evaluate_release_readiness(evidence: dict[str, Any]) -> dict[str, Any]:
    """Return blockers; never infer readiness from missing or partial evidence."""
    blockers: list[str] = []
    if not isinstance(evidence, dict) or evidence.get("schema_version") != 1:
        blockers.append("evidence: unsupported or missing schema_version")
        evidence = evidence if isinstance(evidence, dict) else {}

    spatial = _mapping(evidence.get("spatial"), "spatial", blockers)
    v5_hash = _hash(spatial, "v5_checkpoint_sha256", "spatial", blockers)
    v6_hash = _hash(spatial, "v6_checkpoint_sha256", "spatial", blockers)
    _boolean(spatial, "same_independent_pairs_verified", "spatial", blockers)
    _minimum(spatial, "independent_scenes", 512, "spatial", blockers)

    psnr = _number(spatial, "v6_psnr_db", "spatial", blockers)
    psnr_delta = _number(spatial, "psnr_delta_db", "spatial", blockers)
    ssim_delta = _number(spatial, "ssim_delta", "spatial", blockers)
    lpips_delta = _number(spatial, "lpips_delta", "spatial", blockers)
    if psnr is not None and psnr < 35.0:
        blockers.append("spatial: production PSNR must reach at least 35 dB")
    if psnr_delta is not None and psnr_delta < 0.05:
        blockers.append("spatial: V6 must improve PSNR over V5 by at least 0.05 dB")
    if ssim_delta is not None and ssim_delta < 0.0:
        blockers.append("spatial: SSIM must not regress against V5")
    if lpips_delta is not None and lpips_delta > 0.0:
        blockers.append("spatial: LPIPS must not regress against V5")
    _hash(spatial, "v5_v6_pair_fingerprint", "spatial", blockers)
    if v5_hash is not None and v6_hash is not None and v5_hash == v6_hash:
        blockers.append("spatial: V5 and V6 checkpoints must be distinct")

    for candidate_key, baseline_key, threshold, metric_label in (
        ("v6_p95_latency_ms", "v5_p95_latency_ms", 1.05, "latency"),
        ("v6_peak_memory_mb", "v5_peak_memory_mb", 1.05, "peak memory"),
    ):
        candidate = _number(spatial, candidate_key, "spatial", blockers)
        baseline = _number(spatial, baseline_key, "spatial", blockers)
        if candidate is not None and baseline is not None:
            if baseline <= 0.0 or candidate / baseline > threshold:
                blockers.append(f"spatial: {metric_label} regression must not exceed 5%")

    temporal = _mapping(evidence.get("temporal"), "temporal", blockers)
    _hash(temporal, "checkpoint_sha256", "temporal", blockers)
    _minimum(temporal, "independent_sequences", 100, "temporal", blockers)
    for key in ("sequence_split_audit_passed", "camera_cut_reset_passed",
                "occlusion_test_passed", "disocclusion_test_passed"):
        _boolean(temporal, key, "temporal", blockers)
    temporal_delta = _number(temporal, "motion_region_psnr_delta_db", "temporal", blockers)
    if temporal_delta is not None and temporal_delta < 0.0:
        blockers.append("temporal: motion-region PSNR must not regress against the baseline")
    ghosting = _number(temporal, "candidate_ghosting_rate", "temporal", blockers)
    baseline_ghosting = _number(temporal, "baseline_ghosting_rate", "temporal", blockers)
    if ghosting is not None and baseline_ghosting is not None and ghosting > baseline_ghosting:
        blockers.append("temporal: ghosting rate must not exceed the baseline")

    rtx = _mapping(evidence.get("rtx"), "rtx", blockers)
    _hash(rtx, "checkpoint_sha256", "rtx", blockers)
    _minimum(rtx, "independent_scenes", 100, "rtx", blockers)
    for key in ("hdr_linear_domain", "noisy_clean_pair_audit_passed", "source_split_audit_passed"):
        _boolean(rtx, key, "rtx", blockers)
    guides = rtx.get("guide_inputs")
    if (not isinstance(guides, list)
            or not all(isinstance(item, str) for item in guides)
            or not REQUIRED_GUIDES.issubset(set(guides))):
        blockers.append("rtx: noisy radiance, depth, view normals and albedo guides are required")
    for key in ("psnr_delta_db", "ssim_delta", "lpips_delta"):
        value = _number(rtx, key, "rtx", blockers)
        if value is not None:
            if key == "lpips_delta" and value > 0.0:
                blockers.append("rtx: LPIPS must not regress against the denoising baseline")
            elif key != "lpips_delta" and value < 0.0:
                blockers.append(f"rtx: {key} must not regress against the denoising baseline")

    motion = _mapping(evidence.get("motion"), "motion", blockers)
    _hash(motion, "checkpoint_sha256", "motion", blockers)
    _minimum(motion, "independent_sequences", 100, "motion", blockers)
    for key in ("sequence_split_audit_passed", "beats_linear_blend",
                "disocclusion_test_passed", "frame_pacing_test_passed"):
        _boolean(motion, key, "motion", blockers)
    motion_delta = _number(motion, "motion_region_psnr_delta_db", "motion", blockers)
    frame_p95 = _number(motion, "p95_latency_ms", "motion", blockers)
    frame_budget = _number(motion, "frame_budget_ms", "motion", blockers)
    if motion_delta is not None and motion_delta < 0.0:
        blockers.append("motion: motion-region quality must not regress against linear blending")
    if frame_p95 is not None and frame_budget is not None and frame_p95 > frame_budget:
        blockers.append("motion: p95 frame-generation latency exceeds its declared frame budget")

    renderer = _mapping(evidence.get("renderer"), "renderer", blockers)
    for key in ("real_buffer_integration_passed", "vulkan_sync_or_cpu_fallback_passed",
                "end_to_end_four_track_test_passed"):
        _boolean(renderer, key, "renderer", blockers)
    buffers = renderer.get("verified_buffers")
    if (not isinstance(buffers, list)
            or not all(isinstance(item, str) for item in buffers)
            or not REQUIRED_BUFFERS.issubset(set(buffers))):
        blockers.append("renderer: color/depth/normals/albedo and bidirectional motion buffers are required")
    adapters = renderer.get("supported_renderers")
    if (not isinstance(adapters, list)
            or not any(isinstance(item, str) and item.lower() in {"unity", "unreal", "custom"} for item in adapters)):
        blockers.append("renderer: at least one tested Unity, Unreal or custom renderer adapter is required")

    android = _mapping(evidence.get("android"), "android", blockers)
    reports = android.get("device_reports")
    if not isinstance(reports, list):
        reports = []
    observed_classes: set[str] = set()
    for index, report in enumerate(reports):
        label = f"android device report #{index + 1}"
        if not isinstance(report, dict):
            blockers.append(f"{label}: report must be an object")
            continue
        category = report.get("device_class")
        if isinstance(category, str) and category in DEVICE_CLASSES:
            observed_classes.add(category)
        else:
            blockers.append(f"{label}: device_class must be entry, mid or flagship")
        for key in ("physical_device", "all_tracks_inference_verified",
                    "thermal_stability_passed", "memory_budget_passed", "crash_free_session_passed"):
            _boolean(report, key, label, blockers)
        provider = report.get("runtime_provider")
        if not isinstance(provider, str) or provider not in VALID_PROVIDERS:
            blockers.append(f"{label}: runtime_provider must be confirmed as Vulkan, NNAPI, XNNPACK or CPU")
        api = report.get("api_level")
        if isinstance(api, bool) or not isinstance(api, int) or api < 26:
            blockers.append(f"{label}: Android API level 26 or newer is required")
    missing_classes = sorted(DEVICE_CLASSES - observed_classes)
    if missing_classes:
        blockers.append("android: physical-device evidence is missing for classes: " + ", ".join(missing_classes))

    security = _mapping(evidence.get("security"), "security", blockers)
    for key in ("all_model_signatures_verified", "model_manifest_hashes_verified",
                "apk_signature_verified", "release_build_not_debug"):
        _boolean(security, key, "security", blockers)

    return {
        "schema_version": 1,
        "status": "production_ready" if not blockers else "beta_blocked",
        "production_ready": not blockers,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "checked_stages": ["spatial", "temporal", "rtx", "motion", "renderer", "android", "security"],
    }



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="JSON file containing benchmark, renderer, Android and signing evidence.")
    parser.add_argument("--output", type=Path, help="Optional path for the machine-readable gate report.")
    args = parser.parse_args()
    try:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"Cannot read release evidence: {error}", file=sys.stderr)
        return 2
    report = evaluate_release_readiness(evidence)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report["production_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
