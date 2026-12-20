#!/usr/bin/env python3
"""Validate PULSE foundation schemas, examples, and rejection behavior."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "schemas" / "foundation"
EXAMPLE_DIR = ROOT / "examples" / "foundation"

BINDINGS = {
    "frame-envelope.temporal-sr.example.json": "frame-envelope.schema.json",
    "model-manifest.research.example.json": "model-manifest.schema.json",
    "dataset-manifest.example.json": "dataset-manifest.schema.json",
    "experiment-record.planned.example.json": "experiment-record.schema.json",
    "quality-report.not-run.example.json": "quality-report.schema.json",
    "runtime-capability-report.example.json": "runtime-capability-report.schema.json",
}


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read valid JSON from {path}: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return value


def validate_instance(validator: Draft202012Validator, instance: dict[str, Any], label: str) -> None:
    errors = sorted(
        validator.iter_errors(instance),
        key=lambda error: (list(error.absolute_path), error.message),
    )
    if errors:
        details = "\n".join(
            f"  - {label} at {'/'.join(map(str, error.absolute_path)) or '$'}: {error.message}"
            for error in errors
        )
        raise RuntimeError(details)


def expect_rejection(validator: Draft202012Validator, instance: dict[str, Any], label: str) -> None:
    if validator.is_valid(instance):
        raise RuntimeError(f"Negative fixture was unexpectedly accepted: {label}")



def validate_runtime_capability_report(report: dict[str, Any]) -> None:
    """Reject capability claims that exceed the evidence captured by the probe."""
    runtime = report["runtime"]
    inference_status = runtime["inferenceRuntime"]["status"]
    providers = report["providers"]
    provider_names = [provider["name"] for provider in providers]
    if len(provider_names) != len(set(provider_names)):
        raise RuntimeError("Runtime capability report contains duplicate provider names")

    smoke_tested = False
    for provider in providers:
        if provider["sessionSmokeTested"]:
            smoke_tested = True
            if not provider["detected"]:
                raise RuntimeError(
                    f"Provider {provider['name']} passed a session test but was not detected"
                )
            if inference_status != "session_smoke_tested":
                raise RuntimeError(
                    "A provider session passed but inferenceRuntime.status is below session_smoke_tested"
                )
        if provider["acceleratorGuarantee"] in {"npu_verified", "gpu_verified"}:
            if not provider.get("acceleratorEvidence"):
                raise RuntimeError(
                    f"Provider {provider['name']} claims verified acceleration without evidence"
                )

    if inference_status == "session_smoke_tested" and not smoke_tested:
        raise RuntimeError(
            "inferenceRuntime.status claims a session smoke test but no provider records one"
        )

    vulkan = report["graphics"]["vulkan"]
    command_submission_verified = vulkan["commandSubmissionVerified"]
    compute_dispatch_completed = vulkan["computeDispatchCompleted"]
    compute_readback_verified = vulkan["computeReadbackVerified"]
    compute_status = vulkan["computeShaderStatus"]
    compute_elements = vulkan["computeElementsValidated"]
    compute_buffer_bytes = vulkan["computeBufferBytes"]
    host_submit_to_fence_ns = vulkan["hostSubmitToFenceDurationNs"]
    cpu_reference_validation_ns = vulkan["cpuReferenceValidationDurationNs"]

    if vulkan["probeStatus"] == "command_submitted" and not command_submission_verified:
        raise RuntimeError("The Vulkan command_submitted state requires a completed compute submission")
    if command_submission_verified and not compute_dispatch_completed:
        raise RuntimeError("A completed command submission requires a completed compute dispatch")
    if compute_dispatch_completed and not command_submission_verified:
        raise RuntimeError("A completed compute dispatch requires a verified command submission and fence")
    if compute_readback_verified:
        if not compute_dispatch_completed or not command_submission_verified:
            raise RuntimeError("Verified compute readback requires a completed dispatch and command submission")
        if compute_status != "readback_verified" or compute_elements != 256:
            raise RuntimeError("Verified compute readback requires the readback_verified state and all 256 elements")
    if compute_status == "readback_verified" and not compute_readback_verified:
        raise RuntimeError("The readback_verified compute state requires a successful CPU parity check")
    if compute_dispatch_completed and compute_buffer_bytes != 3072:
        raise RuntimeError("The current vector-add smoke test requires its 3,072-byte storage buffer")
    if compute_readback_verified and (host_submit_to_fence_ns <= 0
        or cpu_reference_validation_ns <= 0):
        raise RuntimeError("Verified readback requires host submit-to-fence and CPU validation timings")
    if not compute_readback_verified and compute_elements != 0:
        raise RuntimeError("Compute elements cannot be counted as validated without CPU readback parity")
    if compute_status == "not_run" and any((
        compute_dispatch_completed, compute_readback_verified, compute_elements,
        compute_buffer_bytes, host_submit_to_fence_ns, cpu_reference_validation_ns
    )):
        raise RuntimeError("A not_run compute shader cannot report allocated resources or timings")
    if command_submission_verified and vulkan["probeStatus"] != "command_submitted":
        raise RuntimeError("Command submission evidence requires the command_submitted probe state")
    if vulkan["probeStatus"] == "command_submitted" and not command_submission_verified:
        raise RuntimeError("The command_submitted probe state requires a completed fence-backed submission")
    if command_submission_verified and not vulkan["computeQueueVerified"]:
        raise RuntimeError("A command submission cannot be verified without a compute-capable queue")

    vulkan_provider_entries = [
        provider for provider in providers if provider["name"] == "VULKAN_COMPUTE"
    ]
    if vulkan_provider_entries and not vulkan["computeQueueVerified"]:
        raise RuntimeError("Vulkan compute provider cannot be detected without a verified compute queue family")
    for provider in vulkan_provider_entries:
        expected_source = (
            "VULKAN_COMPUTE_SHADER" if compute_readback_verified
            else ("VULKAN_COMMAND_SUBMISSION" if command_submission_verified
                  else "VULKAN_PHYSICAL_DEVICE_QUERY")
        )
        if provider["source"] != expected_source or provider["sessionSmokeTested"]:
            raise RuntimeError("Vulkan capability evidence must match the strongest completed probe and is not an inference session test")
    if vulkan["computeQueueVerified"] and vulkan["probeStatus"] not in {
        "compute_queue_verified", "command_submitted"
    }:
        raise RuntimeError("A compute queue cannot be verified before a Vulkan queue-family probe")
    if vulkan["probeStatus"] == "compute_queue_verified" and not vulkan["computeQueueVerified"]:
        raise RuntimeError("Vulkan probe claims a compute queue but the evidence flag is false")
    if vulkan["probeStatus"] == "not_run" and vulkan.get("deviceCount", 0) != 0:
        raise RuntimeError("An unrun Vulkan probe cannot report physical devices")
    probe_order = {
        "not_run": 0,
        "loader_available": 1,
        "instance_created": 2,
        "physical_device_queried": 3,
        "compute_queue_verified": 4,
        "command_submitted": 5,
        "unsupported": -1,
    }
    probe_stage = vulkan["probeStatus"]
    if probe_order[probe_stage] >= probe_order["physical_device_queried"]:
        if not vulkan.get("apiVersion"):
            raise RuntimeError("A Vulkan physical-device probe requires a recorded API version")
    if probe_stage in {"compute_queue_verified", "command_submitted"} and not vulkan["computeQueueVerified"]:
        raise RuntimeError("Vulkan compute readiness requires a verified compute queue")
    if probe_stage not in {"compute_queue_verified", "command_submitted"} and vulkan["computeQueueVerified"]:
        raise RuntimeError("computeQueueVerified cannot be true before the queue probe succeeds")

    image_format = vulkan["imageComputeFormat"]
    image_flags = (
        image_format["storageImageSupported"],
        image_format["transferSourceSupported"],
        image_format["transferDestinationSupported"],
    )
    image_feature_count = sum(image_flags)
    if image_format["status"] == "supported":
        if not image_format["queried"] or image_feature_count != 3:
            raise RuntimeError("RGBA8 image format may be marked supported only when storage and both transfer features were queried")
    elif image_format["status"] == "partial_support":
        if not image_format["queried"] or image_feature_count not in {1, 2}:
            raise RuntimeError("RGBA8 partial_support requires a query and one or two required format features")
    elif image_format["status"] == "unsupported":
        if image_format["queried"] and image_feature_count != 0:
            raise RuntimeError("RGBA8 unsupported cannot report any required format feature")
        if not image_format["queried"] and not vulkan["computeQueueVerified"]:
            raise RuntimeError("RGBA8 unsupported without a format query requires a discovered physical device")
    elif image_format["status"] == "not_probed":
        if image_format["queried"] or image_feature_count != 0:
            raise RuntimeError("RGBA8 not_probed cannot contain query or feature evidence")
        if vulkan["computeQueueVerified"]:
            raise RuntimeError("A discovered compute device must report the RGBA8 format-query result")

    image_compute = vulkan["imageCompute"]
    image_status = image_compute["status"]
    image_dispatch_completed = image_compute["dispatchCompleted"]
    image_readback_verified = image_compute["readbackVerified"]
    image_pixels_validated = image_compute["pixelsValidated"]
    if image_dispatch_completed and image_format["status"] != "supported":
        raise RuntimeError("RGBA8 image dispatch requires all optimal-tiling storage and transfer features")
    if image_status == "dispatch_completed" and not image_dispatch_completed:
        raise RuntimeError("The image dispatch_completed state requires a fence-completed dispatch")
    if image_status == "readback_verified" and not image_readback_verified:
        raise RuntimeError("The image readback_verified state requires a successful CPU parity check")
    if image_readback_verified:
        if not image_dispatch_completed or image_status != "readback_verified":
            raise RuntimeError("Verified image readback requires a completed dispatch and matching status")
        if image_pixels_validated != 256 or (image_compute["width"], image_compute["height"]) != (16, 16):
            raise RuntimeError("Verified RGBA8 readback requires all 256 pixels of the 16x16 test image")
        if image_format["status"] != "supported":
            raise RuntimeError("Image readback cannot be verified without the RGBA8 format capability gate")
        if not all((
            image_compute["inputImageAllocationBytes"],
            image_compute["outputImageAllocationBytes"],
            image_compute["hostSubmitToFenceDurationNs"],
            image_compute["cpuReferenceValidationDurationNs"],
        )):
            raise RuntimeError("Verified image readback requires image allocations and measured host/CPU validation durations")
    if image_pixels_validated and not image_readback_verified:
        raise RuntimeError("Image pixels cannot be counted as validated without byte-for-byte CPU readback parity")
    if image_status == "not_run" and any((
        image_dispatch_completed, image_readback_verified, image_pixels_validated,
        image_compute["stagingBufferBytes"], image_compute["inputImageAllocationBytes"],
        image_compute["outputImageAllocationBytes"], image_compute["hostSubmitToFenceDurationNs"],
        image_compute["cpuReferenceValidationDurationNs"],
    )):
        raise RuntimeError("A not_run image compute task cannot report allocated resources or timings")

    timestamp_status = image_compute["gpuTimestampStatus"]
    timestamp_duration_ns = image_compute["gpuTimestampDurationNs"]
    timestamp_valid_bits = image_compute["timestampValidBits"]
    timestamp_period_ns = image_compute["timestampPeriodNs"]
    if timestamp_status == "measured":
        if not image_dispatch_completed or timestamp_valid_bits == 0 or timestamp_period_ns <= 0:
            raise RuntimeError("A measured GPU timestamp requires a completed dispatch and verified timestamp capability")
        if timestamp_duration_ns <= 0:
            raise RuntimeError("A measured GPU timestamp must report a positive GPU duration")
    elif timestamp_status == "below_resolution":
        if not image_dispatch_completed or timestamp_valid_bits == 0 or timestamp_period_ns <= 0:
            raise RuntimeError("A below_resolution timestamp requires a completed dispatch and supported timestamp capability")
        if timestamp_duration_ns != 0:
            raise RuntimeError("A below_resolution timestamp cannot report a positive duration")
    else:
        if timestamp_duration_ns != 0:
            raise RuntimeError("GPU timestamp duration is available only for a measured timestamp")
        if timestamp_status == "pending" and image_dispatch_completed:
            raise RuntimeError("A pending timestamp cannot remain pending after a completed image dispatch")
        if timestamp_status == "not_available" and image_dispatch_completed:
            raise RuntimeError("A completed image dispatch must report why GPU timestamp measurement was unavailable")

    ray = report["graphics"]["rayTracing"]
    if ray["status"] in {"features_verified", "build_smoke_tested"}:
        if not all(
            ray[key] for key in ("bufferDeviceAddress", "accelerationStructure", "rayQuery")
        ):
            raise RuntimeError("Verified ray tracing requires all declared prerequisite features")
        api_version = vulkan.get("apiVersion")
        if not api_version or tuple(map(int, api_version.split(".")[:2])) < (1, 2):
            raise RuntimeError("Verified ray tracing requires a recorded Vulkan 1.2+ API version")

    privacy = report["privacy"]
    if privacy["framePixelsUploaded"] and not privacy["uploadConsentRecorded"]:
        raise RuntimeError("Frame pixels cannot be uploaded without recorded user consent")


def main() -> int:
    validators: dict[str, Draft202012Validator] = {}
    for schema_path in sorted(SCHEMA_DIR.glob("*.schema.json")):
        schema = read_json(schema_path)
        Draft202012Validator.check_schema(schema)
        validators[schema_path.name] = Draft202012Validator(
            schema, format_checker=FormatChecker()
        )

    if set(BINDINGS.values()) != set(validators):
        missing = sorted(set(BINDINGS.values()) - set(validators))
        unused = sorted(set(validators) - set(BINDINGS.values()))
        if missing or unused:
            raise RuntimeError(f"Schema/example binding mismatch; missing={missing}, unused={unused}")

    examples: dict[str, dict[str, Any]] = {}
    for example_name, schema_name in sorted(BINDINGS.items()):
        instance = read_json(EXAMPLE_DIR / example_name)
        if instance.get("exampleOnly") is not True:
            raise RuntimeError(f"{example_name} must be explicitly marked exampleOnly=true")
        validate_instance(validators[schema_name], instance, example_name)
        examples[schema_name] = instance

    # Cross-field invariants that JSON Schema cannot conveniently express.
    frame = examples["frame-envelope.schema.json"]
    for plane_name in ("color", "depth", "normals", "motionVectors", "reactiveMask"):
        plane = frame.get(plane_name)
        if plane and (plane["width"], plane["height"]) != (frame["width"], frame["height"]):
            raise RuntimeError(f"Frame plane {plane_name} does not match the frame extent")
    if frame["history"]["valid"]:
        previous_id = frame["history"]["previousFrameId"]
        if previous_id is None or previous_id >= frame["frameId"]:
            raise RuntimeError("Valid temporal history must refer to an earlier frame")

    runtime_report = examples["runtime-capability-report.schema.json"]
    validate_runtime_capability_report(runtime_report)

    # Important rejection tests: malformed semantics and unsigned production models must fail.
    bad_frame = copy.deepcopy(frame)
    bad_frame["motionVectors"]["direction"] = "guess-the-direction"
    expect_rejection(validators["frame-envelope.schema.json"], bad_frame, "unknown motion direction")

    bad_model = copy.deepcopy(examples["model-manifest.schema.json"])
    bad_model["packageStage"] = "production"
    bad_model.pop("signature", None)
    expect_rejection(validators["model-manifest.schema.json"], bad_model, "unsigned production model")

    bad_dataset = copy.deepcopy(examples["dataset-manifest.schema.json"])
    bad_dataset["deduplication"]["reportSha256"] = "not-a-sha256"
    expect_rejection(validators["dataset-manifest.schema.json"], bad_dataset, "invalid audit hash")

    bad_experiment = copy.deepcopy(examples["experiment-record.schema.json"])
    bad_experiment["seed"] = -1
    expect_rejection(validators["experiment-record.schema.json"], bad_experiment, "negative random seed")

    bad_provider_report = copy.deepcopy(runtime_report)
    bad_provider_report["providers"][0]["sessionSmokeTested"] = True
    try:
        validate_runtime_capability_report(bad_provider_report)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: unverified provider session")

    bad_vulkan_report = copy.deepcopy(runtime_report)
    bad_vulkan_report["graphics"]["vulkan"]["probeStatus"] = "compute_queue_verified"
    bad_vulkan_report["graphics"]["vulkan"]["computeQueueVerified"] = False
    try:
        validate_runtime_capability_report(bad_vulkan_report)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: unverified Vulkan queue")

    bad_ray_report = copy.deepcopy(runtime_report)
    bad_ray_report["graphics"]["rayTracing"]["status"] = "features_verified"
    bad_ray_report["graphics"]["rayTracing"]["bufferDeviceAddress"] = True
    bad_ray_report["graphics"]["rayTracing"]["accelerationStructure"] = True
    bad_ray_report["graphics"]["rayTracing"]["rayQuery"] = True
    try:
        validate_runtime_capability_report(bad_ray_report)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: unverified ray tracing")

    bad_privacy_report = copy.deepcopy(runtime_report)
    bad_privacy_report["privacy"]["framePixelsUploaded"] = True
    try:
        validate_instance(
            validators["runtime-capability-report.schema.json"],
            bad_privacy_report,
            "frame upload without consent",
        )
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: upload without consent")

    bad_vulkan_provider = copy.deepcopy(runtime_report)
    bad_vulkan_provider["providers"].append({
        "name": "VULKAN_COMPUTE",
        "detected": True,
        "sessionSmokeTested": False,
        "source": "VULKAN_PHYSICAL_DEVICE_QUERY",
        "acceleratorGuarantee": "not_claimed",
        "limitations": ["Fixture only."]
    })
    try:
        validate_runtime_capability_report(bad_vulkan_provider)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: Vulkan provider without a compute queue")

    bad_submission_claim = copy.deepcopy(runtime_report)
    bad_submission_claim["graphics"]["vulkan"]["probeStatus"] = "command_submitted"
    bad_submission_claim["graphics"]["vulkan"]["computeQueueVerified"] = True
    try:
        validate_runtime_capability_report(bad_submission_claim)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: command_submitted without fence evidence")

    bad_submission_flag = copy.deepcopy(runtime_report)
    bad_submission_flag["graphics"]["vulkan"]["commandSubmissionVerified"] = True
    try:
        validate_runtime_capability_report(bad_submission_flag)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: command submission without command_submitted state")

    bad_compute_readback = copy.deepcopy(runtime_report)
    bad_compute_readback["graphics"]["vulkan"]["computeShaderStatus"] = "readback_verified"
    bad_compute_readback["graphics"]["vulkan"]["computeReadbackVerified"] = True
    bad_compute_readback["graphics"]["vulkan"]["computeElementsValidated"] = 256
    try:
        validate_runtime_capability_report(bad_compute_readback)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: compute readback without completed dispatch")

    bad_compute_provider = copy.deepcopy(runtime_report)
    bad_compute_provider["graphics"]["vulkan"]["probeStatus"] = "compute_queue_verified"
    bad_compute_provider["graphics"]["vulkan"]["computeQueueVerified"] = True
    bad_compute_provider["providers"].append({
        "name": "VULKAN_COMPUTE",
        "detected": True,
        "sessionSmokeTested": False,
        "source": "VULKAN_COMPUTE_SHADER",
        "acceleratorGuarantee": "not_claimed",
        "limitations": ["Fixture only."]
    })
    try:
        validate_runtime_capability_report(bad_compute_provider)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: compute shader provider without CPU readback evidence")

    bad_compute_timing = copy.deepcopy(runtime_report)
    bad_compute_timing["graphics"]["vulkan"]["computeShaderStatus"] = "readback_verified"
    bad_compute_timing["graphics"]["vulkan"]["computeDispatchCompleted"] = True
    bad_compute_timing["graphics"]["vulkan"]["computeReadbackVerified"] = True
    bad_compute_timing["graphics"]["vulkan"]["computeElementsValidated"] = 256
    bad_compute_timing["graphics"]["vulkan"]["computeBufferBytes"] = 3072
    bad_compute_timing["graphics"]["vulkan"]["hostSubmitToFenceDurationNs"] = 0
    bad_compute_timing["graphics"]["vulkan"]["cpuReferenceValidationDurationNs"] = 1234
    bad_compute_timing["graphics"]["vulkan"]["commandSubmissionVerified"] = True
    bad_compute_timing["graphics"]["vulkan"]["probeStatus"] = "command_submitted"
    try:
        validate_runtime_capability_report(bad_compute_timing)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: verified readback without submit-to-fence timing")

    bad_command_claim = copy.deepcopy(runtime_report)
    bad_command_claim["graphics"]["vulkan"]["probeStatus"] = "command_submitted"
    try:
        validate_runtime_capability_report(bad_command_claim)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: command_submitted without compute submission evidence")

    bad_image_format_claim = copy.deepcopy(runtime_report)
    bad_image_format_claim["graphics"]["vulkan"]["imageComputeFormat"] = {
        "format": "VK_FORMAT_R8G8B8A8_UNORM",
        "status": "supported",
        "queried": True,
        "storageImageSupported": True,
        "transferSourceSupported": False,
        "transferDestinationSupported": True
    }
    try:
        validate_runtime_capability_report(bad_image_format_claim)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: RGBA8 supported without all required image/transfer features")


    bad_image_readback = copy.deepcopy(runtime_report)
    bad_image_readback["graphics"]["vulkan"]["imageComputeFormat"] = {
        "format": "VK_FORMAT_R8G8B8A8_UNORM",
        "status": "supported",
        "queried": True,
        "storageImageSupported": True,
        "transferSourceSupported": True,
        "transferDestinationSupported": True,
    }
    bad_image_readback["graphics"]["vulkan"]["imageCompute"].update({
        "status": "readback_verified",
        "dispatchCompleted": True,
        "readbackVerified": True,
        "width": 16,
        "height": 16,
        "pixelsValidated": 255,
        "stagingBufferBytes": 2048,
        "inputImageAllocationBytes": 4096,
        "outputImageAllocationBytes": 4096,
        "hostSubmitToFenceDurationNs": 1000,
        "cpuReferenceValidationDurationNs": 1000,
    })
    try:
        validate_runtime_capability_report(bad_image_readback)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: incomplete RGBA8 image readback")

    bad_image_format_gate = copy.deepcopy(bad_image_readback)
    bad_image_format_gate["graphics"]["vulkan"]["imageComputeFormat"]["status"] = "unsupported"
    bad_image_format_gate["graphics"]["vulkan"]["imageComputeFormat"]["storageImageSupported"] = False
    bad_image_format_gate["graphics"]["vulkan"]["imageComputeFormat"]["transferSourceSupported"] = False
    bad_image_format_gate["graphics"]["vulkan"]["imageComputeFormat"]["transferDestinationSupported"] = False
    try:
        validate_runtime_capability_report(bad_image_format_gate)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: image compute without required format support")

    bad_gpu_timestamp = copy.deepcopy(runtime_report)
    bad_gpu_timestamp["graphics"]["vulkan"]["imageComputeFormat"] = {
        "format": "VK_FORMAT_R8G8B8A8_UNORM",
        "status": "supported",
        "queried": True,
        "storageImageSupported": True,
        "transferSourceSupported": True,
        "transferDestinationSupported": True,
    }
    bad_gpu_timestamp["graphics"]["vulkan"]["imageCompute"].update({
        "status": "dispatch_completed",
        "dispatchCompleted": True,
        "gpuTimestampStatus": "measured",
        "gpuTimestampDurationNs": 2500,
        "timestampValidBits": 0,
        "timestampPeriodNs": 1.0,
    })
    try:
        validate_runtime_capability_report(bad_gpu_timestamp)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: GPU timestamp measured without timestamp support")

    bad_queue_claim = copy.deepcopy(runtime_report)
    bad_queue_claim["graphics"]["vulkan"]["probeStatus"] = "physical_device_queried"
    bad_queue_claim["graphics"]["vulkan"]["computeQueueVerified"] = True
    try:
        validate_runtime_capability_report(bad_queue_claim)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: compute queue without queue-stage status")

    bad_queue_flag = copy.deepcopy(runtime_report)
    bad_queue_flag["graphics"]["vulkan"]["probeStatus"] = "compute_queue_verified"
    bad_queue_flag["graphics"]["vulkan"]["computeQueueVerified"] = False
    try:
        validate_runtime_capability_report(bad_queue_flag)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: compute queue status without evidence")

    bad_android_api = copy.deepcopy(runtime_report)
    bad_android_api["platform"]["apiLevel"] = 21
    try:
        validate_instance(
            validators["runtime-capability-report.schema.json"],
            bad_android_api,
            "unsupported Android API level",
        )
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Negative runtime fixture was unexpectedly accepted: Android API below supported baseline")

    print(
        f"PULSE foundation contract validation passed: "
        f"{len(validators)} schemas, {len(BINDINGS)} examples, 22 rejection tests."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
