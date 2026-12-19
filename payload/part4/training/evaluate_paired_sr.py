#!/usr/bin/env python3
"""Evaluate a trained PULSE x2 checkpoint on a paired, held-out HR/LR dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def psnr(prediction, target) -> float:
    from torch.nn import functional as F

    return psnr_from_mse(F.mse_loss(prediction.clamp(0, 1), target).item())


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

    from model import PULSEReconstructionNet

    if len(provenance.strip()) < 12:
        raise RuntimeError("Evaluation provenance must identify the benchmark and its licence.")
    if max_images < 0:
        raise RuntimeError("max_images cannot be negative.")
    if not checkpoint.is_file():
        raise RuntimeError(f"Checkpoint does not exist: {checkpoint}")

    pairs = pair_files(hr_dir, lr_dir)
    if max_images:
        pairs = pairs[:max_images]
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
            prediction = model(low).clamp(0, 1)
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
            per_image.append({
                "image": relative_name,
                "pulse_psnr_db": pulse_psnr,
                "bicubic_psnr_db": bicubic_psnr,
                "gain_db": pulse_psnr - bicubic_psnr,
            })

    if total_pixels == 0:
        raise RuntimeError("No images were evaluated.")
    report = {
        "schema_version": 1,
        "model": "PULSEReconstructionNet-x2",
        "checkpoint_sha256": sha256_file(checkpoint),
        "dataset_provenance": provenance.strip(),
        "device": str(device),
        "scale_factor": 2,
        "images_evaluated": len(per_image),
        "pulse_global_psnr_db": psnr_from_mse(pulse_total_mse / total_pixels),
        "bicubic_global_psnr_db": psnr_from_mse(bicubic_total_mse / total_pixels),
        "pulse_mean_image_psnr_db": sum(x["pulse_psnr_db"] for x in per_image) / len(per_image),
        "bicubic_mean_image_psnr_db": sum(x["bicubic_psnr_db"] for x in per_image) / len(per_image),
        "mean_image_gain_db": sum(x["gain_db"] for x in per_image) / len(per_image),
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
