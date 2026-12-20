"""Independent test-split evaluation for the PULSE V6 Neural RTX denoiser adapter."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from audit_rt_denoise_dataset import audit_rt_denoise_dataset
from neural_denoiser import MODEL_ARCHITECTURE_VERSION
from train_pulse_neural_denoiser import RTDenoiseTileDataset, choose_device
from pulse_v6_rtx_model import PULSEV6NeuralRTXNet, PULSE_V6_RTX_ADAPTER_VERSION


def _psnr(mse: float) -> float:
    return -10.0 * math.log10(max(float(mse), 1e-12))


def evaluate(
    data_root: Path,
    checkpoint: Path,
    output: Path,
    *,
    device_name: str = "cpu",
    base_channels: int = 24,
    batch_size: int = 1,
    max_test_tiles: int = 0,
) -> dict[str, object]:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RTX denoiser checkpoint is missing: {checkpoint}")
    if batch_size < 1 or max_test_tiles < 0:
        raise ValueError("batch_size must be positive and max_test_tiles cannot be negative.")

    audit = audit_rt_denoise_dataset(data_root)
    manifest = json.loads((data_root / "rt_denoise_manifest.json").read_text(encoding="utf-8"))
    dataset = RTDenoiseTileDataset(
        data_root, "test", float(manifest["radiance_peak"]),
        training=False, max_tiles=max_test_tiles,
    )
    device = choose_device(device_name)
    model = PULSEV6NeuralRTXNet(base_channels=base_channels).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model_squared_error = 0.0
    noisy_squared_error = 0.0
    absolute_error = 0.0
    elements = 0
    with torch.inference_mode():
        for guides, target in loader:
            guides = guides.to(device)
            target = target.to(device)
            prediction = model(guides).float()
            target = target.float()
            noisy = guides[:, :3].float()
            model_squared_error += float((prediction - target).square().sum().item())
            noisy_squared_error += float((noisy - target).square().sum().item())
            absolute_error += float((prediction - target).abs().sum().item())
            elements += target.numel()

    if elements < 1:
        raise RuntimeError("Independent RTX test split contains no samples.")
    model_mse = model_squared_error / elements
    noisy_mse = noisy_squared_error / elements
    report: dict[str, object] = {
        "schema_version": 1,
        "engine": "PULSE DLSS V6 Astra Neural RTX — experimental",
        "spatial_architecture_version": 6,
        "rtx_adapter_version": PULSE_V6_RTX_ADAPTER_VERSION,
        "base_denoiser_architecture_version": MODEL_ARCHITECTURE_VERSION,
        "benchmark_split": "test",
        "independent_benchmark": True,
        "samples_evaluated": len(dataset),
        "test_mse": model_mse,
        "test_mae": absolute_error / elements,
        "test_psnr_db": _psnr(model_mse),
        "noisy_input_psnr_db": _psnr(noisy_mse),
        "psnr_gain_over_noisy_db": _psnr(model_mse) - _psnr(noisy_mse),
        "source_group_split_leakage": audit["source_group_split_leakage"],
        "train_scenes": audit["train_scenes"],
        "validation_scenes": audit["validation_scenes"],
        "test_scenes": audit["test_scenes"],
        "dataset_kind": manifest.get("dataset_kind", "unspecified"),
        "render_engines": audit["render_engines"],
        "deployment_status": "EXPERIMENTAL_TEST_ONLY",
        "limitations": [
            "test scores apply only to this audited dataset and rendering distribution",
            "synthetic smoke data cannot establish production RTX denoising quality",
        ],
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-test-tiles", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(evaluate(
        args.data, args.checkpoint, args.output,
        device_name=args.device, base_channels=args.base_channels,
        batch_size=args.batch_size, max_test_tiles=args.max_test_tiles,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
