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


def export_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    radiance_peak: float,
    depth_far: float,
    dataset_audit_sha256: str,
    version: str = "0.1.0",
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
    model_path = output_dir / "rtx_neural_denoiser.onnx"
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
    manifest = {
        "schemaVersion": 1,
        "status": "EXPERIMENTAL_ONLY",
        "packageEligible": False,
        "independentTestStatus": "NOT_EVALUATED",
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
        "fileName": model_path.name,
        "modelBytes": model_path.stat().st_size,
        "inputTensorBytesPerTile": INPUT_CHANNELS * TILE_SIZE * TILE_SIZE * 4,
        "outputTensorBytesPerTile": 3 * TILE_SIZE * TILE_SIZE * 4,
        "precision": "fp32",
        "onnxOpset": ONNX_OPSET,
        "onnxSha256": model_hash,
        "onnxRuntimeParityMaxAbsError": max_abs_error,
        "onnxRuntimeProviders": ["CPUExecutionProvider"],
        "promotionGate": "NOT_RUN",
        "reason": (
            "ONNX parity is only an export check. Independent held-out test scenes, "
            "mobile latency/memory measurements, and Android runtime integration are still required."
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
    args = parser.parse_args()
    if not args.training_metrics.is_file():
        parser.error("training-metrics JSON must exist.")
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    if not isinstance(training, dict):
        parser.error("training-metrics must contain a JSON object.")
    if training.get("model_architecture_version") != MODEL_ARCHITECTURE_VERSION:
        parser.error("training metrics architecture version does not match the current RTX Neural Denoiser architecture.")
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
    result = export_checkpoint(
        args.checkpoint,
        args.output,
        radiance_peak=float(manifest["radiance_peak"]),
        depth_far=float(manifest["depth_far"]),
        dataset_audit_sha256=audit_hash,
        version=args.version,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
