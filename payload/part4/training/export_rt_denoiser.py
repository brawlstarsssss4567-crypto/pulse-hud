#!/usr/bin/env python3
"""Export a PULSE RTX Neural Denoiser checkpoint to an ONNX research artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from audit_rt_denoise_dataset import audit_rt_denoise_dataset
from neural_denoiser import (
    INPUT_ABI,
    INPUT_CHANNELS,
    MODEL_ARCHITECTURE_VERSION,
    TILE_SIZE,
    PULSENeuralDenoiser,
)

INPUT_NAME = "noisy_rgb_depth_normal_albedo"
OUTPUT_NAME = "clean_linear_rgb"
ONNX_OPSET = 17


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def assess_package_eligibility(
    *,
    training_tiles_used: int,
    training_epochs: int,
    test_manifest_sha256: str,
    independent_test_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Gate signing/runtime eligibility separately from ONNX export success."""
    reasons: list[str] = []
    metrics = independent_test_metrics or {}
    quality_gate = metrics.get("research_quality_gate", {})
    if training_tiles_used < 1_000_000:
        reasons.append("INSUFFICIENT_TRAINING_TILES")
    if training_epochs < 20:
        reasons.append("INSUFFICIENT_TRAINING_EPOCHS")
    if not isinstance(test_manifest_sha256, str) or len(test_manifest_sha256) != 64:
        reasons.append("MISSING_INDEPENDENT_TEST_MANIFEST")
    if metrics.get("independent_benchmark") is not True or metrics.get("benchmark_split") != "test":
        reasons.append("INDEPENDENT_TEST_NOT_VERIFIED")
    if int(metrics.get("scenes_evaluated", 0)) < 100:
        reasons.append("INSUFFICIENT_INDEPENDENT_TEST_SCENES")
    if not isinstance(quality_gate, dict) or quality_gate.get("status") != "RESEARCH_QUALITY_PASS":
        reasons.append("RESEARCH_QUALITY_GATE_NOT_PASSED")
    for field, minimum in (("psnr_gain_over_noisy_db", 0.05), ("mean_ssim_gain", 0.0)):
        value = metrics.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < minimum:
            reasons.append("INVALID_" + field.upper())
    return {
        "eligible": not reasons,
        "quality_gate": "RESEARCH_QUALITY_PASS" if not reasons else "NOT_PASSED",
        "reasons": reasons,
        "production_eligible": False,
    }


def export_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    radiance_peak: float,
    depth_far: float,
    dataset_audit_sha256: str,
    version: str = "0.1.0",
    training_tiles_used: int = 0,
    training_epochs: int = 0,
    independent_test_metrics: dict[str, Any] | None = None,
    test_manifest_sha256: str = "",
) -> dict[str, Any]:
    """Export, structurally validate, run ONNX Runtime and write a non-release manifest."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"RTX Neural checkpoint does not exist: {checkpoint_path}")
    if not np.isfinite(radiance_peak) or radiance_peak <= 0:
        raise ValueError("radiance_peak must be positive and finite.")
    if not np.isfinite(depth_far) or depth_far <= 0:
        raise ValueError("depth_far must be positive and finite.")
    if len(dataset_audit_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in dataset_audit_sha256.lower()
    ):
        raise ValueError("dataset_audit_sha256 must be a SHA-256.")
    output_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a model state dictionary.")
    model = PULSENeuralDenoiser().cpu().eval()
    model.load_state_dict(state, strict=True)

    torch.manual_seed(20261219)
    example = torch.rand(1, INPUT_CHANNELS, TILE_SIZE, TILE_SIZE, dtype=torch.float32)
    example[:, 3:4].mul_(0.95)
    example[:, 4:7] = torch.nn.functional.normalize(example[:, 4:7] * 2.0 - 1.0, dim=1)
    model_path = output_dir / "model.onnx"
    with torch.no_grad():
        reference = model(example).cpu().numpy()

    torch.onnx.export(
        model,
        example,
        str(model_path),
        opset_version=ONNX_OPSET,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={
            INPUT_NAME: {0: "batch"},
            OUTPUT_NAME: {0: "batch"},
        },
        do_constant_folding=True,
        dynamo=False,
    )

    graph = onnx.load(str(model_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    actual = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: example.numpy()},
    )[0]
    max_abs_error = float(np.max(np.abs(reference - actual)))
    if not np.isfinite(actual).all() or max_abs_error > 1e-4:
        raise RuntimeError(
            f"ONNX Runtime parity failed: max_abs_error={max_abs_error:.8f} (limit 0.0001)."
        )
    if actual.shape != (1, 3, TILE_SIZE, TILE_SIZE):
        raise RuntimeError(f"Unexpected ONNX output shape: {actual.shape}")

    model_hash = sha256_file(model_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    package_gate = assess_package_eligibility(
        training_tiles_used=training_tiles_used,
        training_epochs=training_epochs,
        test_manifest_sha256=test_manifest_sha256,
        independent_test_metrics=independent_test_metrics,
    )
    test_metrics = independent_test_metrics or {}
    manifest = {
        "schemaVersion": 1,
        "status": "RESEARCH_PACKAGE_READY" if package_gate["eligible"] else "EXPERIMENTAL_ONLY",
        "packageEligible": package_gate["eligible"],
        "productionEligible": False,
        "independentTestStatus": package_gate["quality_gate"],
        "qualityGate": package_gate["quality_gate"],
        "packageGateReasons": package_gate["reasons"],
        "androidRuntimeIntegrated": False,
        "modelId": "pulse.rtx.neural_denoiser",
        "version": version,
        "modelArchitecture": "PULSENeuralDenoiser",
        "modelArchitectureVersion": MODEL_ARCHITECTURE_VERSION,
        "inputAbi": INPUT_ABI,
        "inputName": INPUT_NAME,
        "outputName": OUTPUT_NAME,
        "inputChannels": INPUT_CHANNELS,
        "inputChannelOrder": [
            "noisy_color.rgb",
            "linear_depth.r",
            "view_normals.xyz",
            "diffuse_albedo.rgb",
        ],
        "normalCoordinateSpace": "view",
        "depthConvention": "normalized_positive_camera_space_z",
        "tileWidth": TILE_SIZE,
        "tileHeight": TILE_SIZE,
        "outputChannels": 3,
        "radianceEncoding": "linear_rgb_float32_normalized_by_radiance_peak",
        "radiancePeak": float(radiance_peak),
        "depthFar": float(depth_far),
        "checkpointSha256": checkpoint_hash,
        "datasetAuditSha256": dataset_audit_sha256.lower(),
        "testManifestSha256": test_manifest_sha256.lower() if len(test_manifest_sha256) == 64 else "",
        "trainingTilesUsed": int(training_tiles_used),
        "trainingEpochs": int(training_epochs),
        "independentTestScenes": int(test_metrics.get("scenes_evaluated", 0)),
        "psnrGainOverNoisyDb": float(test_metrics.get("psnr_gain_over_noisy_db", 0.0)),
        "meanSsimGain": float(test_metrics.get("mean_ssim_gain", 0.0)),
        "fileName": "model.onnx",
        "modelBytes": model_path.stat().st_size,
        "inputTensorBytesPerTile": INPUT_CHANNELS * TILE_SIZE * TILE_SIZE * 4,
        "outputTensorBytesPerTile": 3 * TILE_SIZE * TILE_SIZE * 4,
        "precision": "fp32",
        "onnxOpset": ONNX_OPSET,
        "onnxSha256": model_hash,
        "sha256": model_hash,
        "onnxRuntimeParityMaxAbsError": max_abs_error,
        "onnxRuntimeProviders": ["CPUExecutionProvider"],
        "promotionGate": "RESEARCH_ONLY_NOT_PRODUCTION",
        "reason": (
            "A passing research package gate permits signed experimental Android inference only. "
            "It does not certify target-device latency, sustained thermal behavior, renderer integration, "
            "hardware ray tracing, or production release eligibility."
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/rtx-neural/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rtx-neural-export"))
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--independent-test", type=Path)
    args = parser.parse_args()
    if not args.training_metrics.is_file():
        parser.error("training-metrics JSON must exist.")
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    if not isinstance(training, dict):
        parser.error("training-metrics must contain a JSON object.")
    if training.get("model_architecture_version") != MODEL_ARCHITECTURE_VERSION:
        parser.error("training metrics architecture version does not match RTX Neural Denoiser v1.")
    if training.get("input_abi") != INPUT_ABI:
        parser.error("training metrics input ABI does not match the RTX Neural Denoiser contract.")
    audit = audit_rt_denoise_dataset(args.data)
    audit_path = args.training_metrics.parent / "dataset_audit.json"
    if not audit_path.is_file():
        parser.error("the training dataset audit JSON is missing.")
    audit_hash = sha256_file(audit_path)
    if audit_hash != training.get("dataset_audit_sha256"):
        parser.error("training metrics dataset audit hash does not match dataset_audit.json.")
    manifest = json.loads((args.data / "rt_denoise_manifest.json").read_text(encoding="utf-8"))
    independent_test = None
    test_manifest_sha256 = ""
    if args.independent_test is not None:
        if not args.independent_test.is_file():
            parser.error("independent-test JSON does not exist.")
        independent_test = json.loads(args.independent_test.read_text(encoding="utf-8"))
        if not isinstance(independent_test, dict):
            parser.error("independent-test JSON must contain an object.")
        test_manifest_sha256 = str(independent_test.get("dataset_manifest_sha256", ""))

    result = export_checkpoint(
        args.checkpoint,
        args.output,
        radiance_peak=float(manifest["radiance_peak"]),
        depth_far=float(manifest["depth_far"]),
        dataset_audit_sha256=audit_hash,
        version=args.version,
        training_tiles_used=int(training.get("train_tiles_used", 0)),
        training_epochs=int(training.get("epochs", 0)),
        independent_test_metrics=independent_test,
        test_manifest_sha256=test_manifest_sha256,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
