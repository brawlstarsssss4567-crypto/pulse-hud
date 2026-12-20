"""Evaluate the frozen PULSE DLSS v5 Astra spatial model on paired x2 scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from astra_spatial_model import ASTRA_SPATIAL_ARCHITECTURE_VERSION, PULSEAstraSpatialReconstructionNet
from evaluate_paired_sr import (
    choose_device,
    image_tensor,
    pair_files,
    paired_content_sha256,
    percentile,
    psnr_from_mse,
    run_x2_tiled,
    sha256_file,
    ssim_score,
)


def load_training_metrics(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read Astra spatial training metrics: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("Astra spatial training metrics must be a JSON object.")
    if value.get("architecture") != "PULSEAstraSpatialReconstructionNet-x2":
        raise ValueError("Training metrics do not describe the Astra spatial model.")
    if value.get("model_architecture_version") != ASTRA_SPATIAL_ARCHITECTURE_VERSION:
        raise ValueError("Training metrics use an incompatible Astra spatial architecture schema.")
    config = value.get("architecture_config")
    if not isinstance(config, dict):
        raise ValueError("Astra spatial metrics are missing architecture_config.")
    return value


def evaluate(
    checkpoint: Path,
    hr_dir: Path,
    lr_dir: Path,
    provenance: str,
    output: Path,
    *,
    training_metrics_path: Path | None = None,
    device_name: str = "auto",
    max_images: int = 0,
    model: PULSEAstraSpatialReconstructionNet | None = None,
) -> dict[str, Any]:
    if len(provenance.strip()) < 12:
        raise ValueError("Benchmark provenance must identify the source dataset and licence.")
    if max_images < 0:
        raise ValueError("max_images cannot be negative.")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Astra spatial checkpoint does not exist: {checkpoint}")
    metrics_path = (
        Path(training_metrics_path)
        if training_metrics_path is not None
        else checkpoint.parent / "training_metrics.json"
    )
    training_metrics = load_training_metrics(metrics_path)
    if training_metrics.get("dataset_provenance") != provenance.strip():
        raise ValueError("Benchmark provenance must match the training provenance exactly.")

    pairs = pair_files(Path(hr_dir), Path(lr_dir))
    if max_images:
        pairs = pairs[:max_images]
    if not pairs:
        raise ValueError("No paired benchmark scenes were found.")
    benchmark_pairs_sha256 = paired_content_sha256(pairs)
    device = choose_device(device_name)
    config = training_metrics["architecture_config"]
    model = (
        model
        or PULSEAstraSpatialReconstructionNet(
            channels=int(config["channels"]),
            groups=int(config["groups"]),
            blocks_per_group=int(config["blocks_per_group"]),
            growth_channels=int(config["growth_channels"]),
        )
    ).to(device).eval()
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)

    per_image: list[dict[str, Any]] = []
    pulse_squared_error = 0.0
    bicubic_squared_error = 0.0
    pixels_total = 0
    for hr_path, lr_path, relative_name in pairs:
        target = image_tensor(hr_path).to(device)
        low = image_tensor(lr_path).to(device)
        expected = (low.shape[-2] * 2, low.shape[-1] * 2)
        if tuple(target.shape[-2:]) != expected:
            raise ValueError(
                f"Pair {relative_name} is not exact x2: LR={tuple(low.shape[-2:])}, HR={tuple(target.shape[-2:])}."
            )
        with torch.inference_mode():
            prediction = run_x2_tiled(model, low).clamp(0, 1)
            bicubic = F.interpolate(
                low, size=expected, mode="bicubic", align_corners=False
            ).clamp(0, 1)
        if prediction.shape != target.shape or bicubic.shape != target.shape:
            raise RuntimeError(f"Output shape mismatch for benchmark scene {relative_name}.")
        image_pixels = target.numel()
        pulse_mse = float(F.mse_loss(prediction, target).item())
        bicubic_mse = float(F.mse_loss(bicubic, target).item())
        pulse_squared_error += pulse_mse * image_pixels
        bicubic_squared_error += bicubic_mse * image_pixels
        pixels_total += image_pixels
        pulse_ssim = ssim_score(prediction, target)
        bicubic_ssim = ssim_score(bicubic, target)
        per_image.append({
            "image": relative_name,
            "pulse_psnr_db": psnr_from_mse(pulse_mse),
            "bicubic_psnr_db": psnr_from_mse(bicubic_mse),
            "gain_db": psnr_from_mse(pulse_mse) - psnr_from_mse(bicubic_mse),
            "pulse_ssim": pulse_ssim,
            "bicubic_ssim": bicubic_ssim,
            "ssim_gain": pulse_ssim - bicubic_ssim,
        })
    if pixels_total < 1:
        raise RuntimeError("Astra spatial benchmark evaluated zero pixels.")

    pulse_psnr = psnr_from_mse(pulse_squared_error / pixels_total)
    bicubic_psnr = psnr_from_mse(bicubic_squared_error / pixels_total)
    history = training_metrics.get("history", [])
    last_epoch = history[-1] if history else {}
    report = {
        "schema_version": 1,
        "model": "PULSEAstraSpatialReconstructionNet-x2",
        "model_architecture_version": ASTRA_SPATIAL_ARCHITECTURE_VERSION,
        "checkpoint_sha256": sha256_file(checkpoint),
        "dataset_provenance": provenance.strip(),
        "benchmark_pairs_sha256": benchmark_pairs_sha256,
        "device": str(device),
        "scale_factor": 2,
        "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
        "tile_size": 64,
        "images_evaluated": len(per_image),
        "pulse_global_psnr_db": pulse_psnr,
        "bicubic_global_psnr_db": bicubic_psnr,
        "gain_db": pulse_psnr - bicubic_psnr,
        "pulse_mean_image_psnr_db": sum(x["pulse_psnr_db"] for x in per_image) / len(per_image),
        "bicubic_mean_image_psnr_db": sum(x["bicubic_psnr_db"] for x in per_image) / len(per_image),
        "mean_image_gain_db": sum(x["gain_db"] for x in per_image) / len(per_image),
        "pulse_mean_ssim": sum(x["pulse_ssim"] for x in per_image) / len(per_image),
        "bicubic_mean_ssim": sum(x["bicubic_ssim"] for x in per_image) / len(per_image),
        "mean_ssim_gain": sum(x["ssim_gain"] for x in per_image) / len(per_image),
        "p10_image_gain_db": percentile([x["gain_db"] for x in per_image], 0.10),
        "p10_image_ssim_gain": percentile([x["ssim_gain"] for x in per_image], 0.10),
        "psnr_regression_fraction": sum(x["gain_db"] < -0.25 for x in per_image) / len(per_image),
        "per_image": per_image,
        "training_metrics_sha256": sha256_file(metrics_path),
        "training_dataset_audit_sha256": training_metrics["dataset_audit_sha256"],
        "training_device": training_metrics.get("device"),
        "training_torch_version": training_metrics.get("torch_version"),
        "training_amp_enabled": training_metrics.get("amp_enabled"),
        "training_amp_dtype": training_metrics.get("amp_dtype"),
        "training_effective_batch_size": training_metrics.get("effective_batch_size"),
        "training_num_workers": training_metrics.get("num_workers"),
        "training_prefetch_factor": training_metrics.get("prefetch_factor"),
        "training_gradient_checkpointing": training_metrics.get("gradient_checkpointing"),
        "training_samples_per_second": last_epoch.get("training_samples_per_second"),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path)
    parser.add_argument("--hr-dir", type=Path, required=True)
    parser.add_argument("--lr-dir", type=Path, required=True)
    parser.add_argument("--dataset-provenance", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/astra-spatial/benchmark.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint,
        args.hr_dir,
        args.lr_dir,
        args.dataset_provenance,
        args.output,
        training_metrics_path=args.training_metrics,
        device_name=args.device,
        max_images=args.max_images,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
