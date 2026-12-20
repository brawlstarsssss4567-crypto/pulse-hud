#!/usr/bin/env python3
"""Evaluate a trained PULSE x2 checkpoint on a paired, held-out HR/LR dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from db_metrics import analyze_psnr_gain

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paired_content_sha256(pairs: list[tuple[Path, Path, str]]) -> str:
    """Hash the exact ordered HR/LR file contents used by a paired benchmark."""
    records = [
        {
            "image": relative_name,
            "hr_sha256": sha256_file(hr_path),
            "lr_sha256": sha256_file(lr_path),
        }
        for hr_path, lr_path, relative_name in pairs
    ]
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def image_tensor(path: Path):
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()


def choose_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def psnr_from_mse(mse: float) -> float:
    return -10.0 * math.log10(max(float(mse), 1e-12))


def percentile(values: list[float], fraction: float) -> float:
    """Return a linearly interpolated percentile in [0, 1]."""
    if not values:
        raise ValueError("Cannot calculate a percentile from an empty sequence.")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("Percentile fraction must be between zero and one.")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def ssim_score(prediction, target) -> float:
    import torch
    from torch.nn import functional as F
    channels = prediction.shape[1]
    coordinates = torch.arange(11, dtype=prediction.dtype, device=prediction.device) - 5
    gaussian = torch.exp(-(coordinates ** 2) / (2 * 1.5 ** 2))
    gaussian = gaussian / gaussian.sum()
    window = (gaussian[:, None] * gaussian[None, :]).view(1, 1, 11, 11)
    window = window.expand(channels, 1, 11, 11).contiguous()
    x = F.pad(prediction.clamp(0, 1), (5, 5, 5, 5), mode="reflect")
    y = F.pad(target.clamp(0, 1), (5, 5, 5, 5), mode="reflect")
    mu_x = F.conv2d(x, window, groups=channels)
    mu_y = F.conv2d(y, window, groups=channels)
    # Floating-point cancellation can make the variance of a flat patch slightly
    # negative. Clamp each variance before forming the SSIM denominator; finally
    # constrain the metric to its mathematical range to prevent scores > 1.
    sigma_x = (F.conv2d(x * x, window, groups=channels) - mu_x.square()).clamp_min(0.0)
    sigma_y = (F.conv2d(y * y, window, groups=channels) - mu_y.square()).clamp_min(0.0)
    sigma_xy = F.conv2d(x * y, window, groups=channels) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    )
    return float(score.clamp(-1.0, 1.0).mean().item())


def psnr(prediction, target) -> float:
    from torch.nn import functional as F

    return psnr_from_mse(F.mse_loss(prediction.clamp(0, 1), target).item())


def run_x2_tiled(model, low, tile_size: int = 64):
    """Run the exact Android ABI: NCHW RGB 64x64 tiles to 128x128 outputs.

    Images whose dimensions are not multiples of 64 are replicate-padded at the
    right/bottom and cropped after reconstruction. Every model invocation is
    a single 64x64 tile, matching PulseGraphicsInferenceRuntime.runX2TileInto.
    """
    import torch
    from torch.nn import functional as F

    if low.ndim != 4 or low.shape[0] != 1 or low.shape[1] != 3:
        raise ValueError("Expected one normalized NCHW RGB image.")
    if tile_size != 64:
        raise ValueError("The Android PULSE x2 runtime ABI is fixed at 64x64 tiles.")
    height, width = low.shape[-2:]
    if height < 1 or width < 1:
        raise ValueError("Input image dimensions must be positive.")
    padded_height = ((height + tile_size - 1) // tile_size) * tile_size
    padded_width = ((width + tile_size - 1) // tile_size) * tile_size
    pad_bottom = padded_height - height
    pad_right = padded_width - width
    padded = F.pad(low, (0, pad_right, 0, pad_bottom), mode="replicate") if pad_right or pad_bottom else low
    output = torch.empty(
        (1, 3, padded_height * 2, padded_width * 2),
        dtype=low.dtype,
        device=low.device,
    )
    for top in range(0, padded_height, tile_size):
        for left in range(0, padded_width, tile_size):
            tile = padded[:, :, top:top + tile_size, left:left + tile_size]
            prediction = model(tile)
            expected_shape = (1, 3, tile_size * 2, tile_size * 2)
            if tuple(prediction.shape) != expected_shape:
                raise RuntimeError(
                    f"PULSE x2 tile output must be {expected_shape}, got {tuple(prediction.shape)}."
                )
            output[:, :, top * 2:(top + tile_size) * 2, left * 2:(left + tile_size) * 2] = prediction
    return output[:, :, :height * 2, :width * 2]


def pair_files(hr_dir: Path, lr_dir: Path) -> list[tuple[Path, Path, str]]:
    if not hr_dir.is_dir() or not lr_dir.is_dir():
        raise RuntimeError("Both HR and LR directories must exist.")
    hr_files = {p.relative_to(hr_dir).as_posix(): p for p in hr_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    lr_files = {p.relative_to(lr_dir).as_posix(): p for p in lr_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    if not hr_files or not lr_files:
        raise RuntimeError("No supported paired images found.")
    if hr_files.keys() != lr_files.keys():
        missing_lr = sorted(hr_files.keys() - lr_files.keys())
        missing_hr = sorted(lr_files.keys() - hr_files.keys())
        raise RuntimeError(f"HR/LR file sets do not match; missing LR={missing_lr[:5]}, missing HR={missing_hr[:5]}.")
    return [(hr_files[name], lr_files[name], name) for name in sorted(hr_files)]


def evaluate(
    checkpoint: Path,
    hr_dir: Path,
    lr_dir: Path,
    provenance: str,
    output: Path,
    device_name: str = "auto",
    max_images: int = 0,
) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    from model import MODEL_ARCHITECTURE_VERSION, PULSEReconstructionNet

    if len(provenance.strip()) < 12:
        raise RuntimeError("Evaluation provenance must identify the benchmark and its licence.")
    if max_images < 0:
        raise RuntimeError("max_images cannot be negative.")
    if not checkpoint.is_file():
        raise RuntimeError(f"Checkpoint does not exist: {checkpoint}")

    pairs = pair_files(hr_dir, lr_dir)
    if max_images:
        pairs = pairs[:max_images]
    if not pairs:
        raise RuntimeError("No paired benchmark scenes were found.")
    benchmark_pairs_sha256 = paired_content_sha256(pairs)
    device = choose_device(device_name)
    model = PULSEReconstructionNet().to(device).eval()
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)

    per_image: list[dict[str, Any]] = []
    pulse_total_mse = 0.0
    bicubic_total_mse = 0.0
    total_pixels = 0
    with torch.inference_mode():
        for hr_path, lr_path, relative_name in pairs:
            target = image_tensor(hr_path).to(device)
            low = image_tensor(lr_path).to(device)
            expected = (low.shape[-2] * 2, low.shape[-1] * 2)
            if tuple(target.shape[-2:]) != expected:
                raise RuntimeError(
                    f"Pair '{relative_name}' is not x2: LR={tuple(low.shape[-2:])}, HR={tuple(target.shape[-2:])}."
                )
            prediction = run_x2_tiled(model, low).clamp(0, 1)
            bicubic = F.interpolate(
                low, size=expected, mode="bicubic", align_corners=False
            ).clamp(0, 1)
            if prediction.shape != target.shape or bicubic.shape != target.shape:
                raise RuntimeError(f"Output shape mismatch for '{relative_name}'.")
            pulse_mse = F.mse_loss(prediction, target).item()
            bicubic_mse = F.mse_loss(bicubic, target).item()
            image_pixels = target.numel()
            pulse_total_mse += pulse_mse * image_pixels
            bicubic_total_mse += bicubic_mse * image_pixels
            total_pixels += image_pixels
            pulse_psnr = psnr_from_mse(pulse_mse)
            bicubic_psnr = psnr_from_mse(bicubic_mse)
            pulse_ssim = ssim_score(prediction, target)
            bicubic_ssim = ssim_score(bicubic, target)
            per_image.append({
                "image": relative_name,
                "pulse_psnr_db": pulse_psnr,
                "bicubic_psnr_db": bicubic_psnr,
                "gain_db": pulse_psnr - bicubic_psnr,
                "pulse_ssim": pulse_ssim,
                "bicubic_ssim": bicubic_ssim,
                "ssim_gain": pulse_ssim - bicubic_ssim,
            })

    if total_pixels == 0:
        raise RuntimeError("No images were evaluated.")
    pulse_global_psnr_db = psnr_from_mse(pulse_total_mse / total_pixels)
    bicubic_global_psnr_db = psnr_from_mse(bicubic_total_mse / total_pixels)
    db_gain_analysis = analyze_psnr_gain(pulse_global_psnr_db, bicubic_global_psnr_db)
    report = {
        "schema_version": 1,
        "model": "PULSEReconstructionNet-x2",
        "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
        "checkpoint_sha256": sha256_file(checkpoint),
        "dataset_provenance": provenance.strip(),
        "benchmark_pairs_sha256": benchmark_pairs_sha256,
        "device": str(device),
        "scale_factor": 2,
        "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
        "tile_size": 64,
        "images_evaluated": len(per_image),
        "pulse_global_psnr_db": pulse_global_psnr_db,
        "bicubic_global_psnr_db": bicubic_global_psnr_db,
        "db_gain_analysis": db_gain_analysis,
        "pulse_mean_image_psnr_db": sum(x["pulse_psnr_db"] for x in per_image) / len(per_image),
        "bicubic_mean_image_psnr_db": sum(x["bicubic_psnr_db"] for x in per_image) / len(per_image),
        "mean_image_gain_db": sum(x["gain_db"] for x in per_image) / len(per_image),
        "pulse_mean_ssim": sum(x["pulse_ssim"] for x in per_image) / len(per_image),
        "bicubic_mean_ssim": sum(x["bicubic_ssim"] for x in per_image) / len(per_image),
        "mean_ssim_gain": sum(x["ssim_gain"] for x in per_image) / len(per_image),
        # Lower-tail scene metrics prevent a strong average from hiding
        # substantial regressions on a minority of held-out scenes.
        "p10_image_gain_db": percentile([x["gain_db"] for x in per_image], 0.10),
        "p10_image_ssim_gain": percentile([x["ssim_gain"] for x in per_image], 0.10),
        "psnr_regression_fraction": (
            sum(x["gain_db"] < -0.25 for x in per_image) / len(per_image)
        ),
        "per_image": per_image,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--hr-dir", type=Path, required=True, help="Ground-truth HR image folder.")
    parser.add_argument("--lr-dir", type=Path, required=True, help="Paired x2 LR image folder.")
    parser.add_argument("--dataset-provenance", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark_metrics.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-images", type=int, default=0, help="Optional limit; 0 evaluates all images.")
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint, args.hr_dir, args.lr_dir, args.dataset_provenance,
        args.output, args.device, args.max_images,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "per_image"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
