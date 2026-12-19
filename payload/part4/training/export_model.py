#!/usr/bin/env python3
"""Export a trained PULSE x2 checkpoint to the signed Android ONNX ABI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model import PULSEReconstructionNet


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/training_metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("../models"))
    parser.add_argument("--version", default="1.0.0")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or not args.metrics.is_file():
        parser.error("checkpoint and training metrics must exist before export")
    if not __import__("re").fullmatch(r"\d+\.\d+\.\d+", args.version):
        parser.error("version must use MAJOR.MINOR.PATCH")

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    provenance = str(metrics.get("dataset_provenance", "")).strip()
    if len(provenance) < 12:
        parser.error("training metadata must include a documented dataset provenance")
    args.output.mkdir(parents=True, exist_ok=True)

    model = PULSEReconstructionNet().cpu().eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    example = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    model_path = args.output / "model.onnx"
    torch.onnx.export(
        model, example, str(model_path), opset_version=17,
        input_names=["lr_rgb"], output_names=["sr_rgb"],
        do_constant_folding=True, dynamo=False,
    )
    graph = onnx.load(str(model_path))
    onnx.checker.check_model(graph)

    with torch.no_grad():
        reference = model(example).numpy()
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    actual = session.run(["sr_rgb"], {"lr_rgb": example.numpy()})[0]
    max_error = float(np.max(np.abs(reference - actual)))
    if not np.isfinite(actual).all() or max_error > 1e-4:
        raise RuntimeError(f"ONNX parity check failed (max abs error {max_error:.8f})")

    manifest = {
        "abiVersion": 1,
        "modelId": "pulse.reconstruction.mobile",
        "version": args.version,
        "fileName": "model.onnx",
        "modelBytes": model_path.stat().st_size,
        "maxTensorBytes": 3 * 128 * 128 * 4,
        "inputWidth": 64,
        "inputHeight": 64,
        "inputChannels": 3,
        "outputWidth": 128,
        "outputHeight": 128,
        "precision": "fp32",
        "scaleFactor": 2,
        "sha256": sha256_file(model_path),
        "datasetProvenance": provenance,
        "validationPsnrDb": metrics["best_validation_psnr_db"],
        "onnxOpset": 17,
        "onnxRuntimeParityMaxAbsError": max_error,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"ONNX model: {model_path} ({manifest['modelBytes']} bytes)")
    print(f"SHA-256: {manifest['sha256']} | parity max error: {max_error:.8f}")
    print("Next step: sign manifest.json with sign_model.py before bundling it into Android assets.")


if __name__ == "__main__":
    main()
