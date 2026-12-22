"""Evaluate the frozen PULSE DLSS V6 spatial model on paired x2 scenes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

_TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from evaluate_paired_sr import (
    choose_device, image_tensor, pair_files, paired_content_sha256,
    percentile, psnr_from_mse, run_x2_tiled, sha256_file, ssim_score,
)
from pulse_v6_spatial_model import PULSEV6SpatialNet
from quality_diagnostics import (
    assign_detail_buckets,
    compute_detail_metrics,
    summarize_detail_buckets,
)


def predict_dihedral_ensemble(model: torch.nn.Module, low: torch.Tensor, tta_views: int = 1) -> torch.Tensor:
    """Run deterministic rotation/flip self-ensemble through the Android x2 tiler.

    The inverse transforms are applied to each prediction before averaging.
    This does not change the checkpoint and is intentionally reported as a
    separate inference mode because it multiplies inference work by 4 or 8.
    """
    if tta_views not in {1, 4, 8}:
        raise ValueError("tta_views must be one of {1, 4, 8}.")
    if tta_views == 1:
        return run_x2_tiled(model, low)

    predictions: list[torch.Tensor] = []
    flip_states = (False, True) if tta_views == 8 else (False,)
    for rotations in range(4):
        rotated = torch.rot90(low, rotations, dims=(-2, -1))
        for flip in flip_states:
            augmented = torch.flip(rotated, dims=(-1,)) if flip else rotated
            prediction = run_x2_tiled(model, augmented)
            if flip:
                prediction = torch.flip(prediction, dims=(-1,))
            prediction = torch.rot90(prediction, -rotations, dims=(-2, -1))
            predictions.append(prediction)
    return torch.stack(predictions, dim=0).mean(dim=0)


def evaluate(
    checkpoint: Path,
    training_metrics_path: Path,
    hr_dir: Path,
    lr_dir: Path,
    provenance: str,
    output: Path,
    *,
    device_name: str = "cpu",
    max_images: int = 0,
    tta_views: int = 1,
) -> dict[str, Any]:
    metrics_path, checkpoint = Path(training_metrics_path), Path(checkpoint)
    if not checkpoint.is_file() or not metrics_path.is_file():
        raise FileNotFoundError("V6 checkpoint or training metrics file is missing.")
    training = json.loads(metrics_path.read_text(encoding="utf-8"))
    if training.get("architecture") != "PULSEV6SpatialNet-x2":
        raise ValueError("Training metrics do not describe the V6 spatial model.")
    if training.get("dataset_provenance") != provenance.strip():
        raise ValueError("Evaluation provenance must exactly match training provenance.")
    if max_images < 0:
        raise ValueError("max_images cannot be negative.")
    if tta_views not in {1, 4, 8}:
        raise ValueError("tta_views must be one of {1, 4, 8}.")

    pairs = pair_files(Path(hr_dir), Path(lr_dir))
    if max_images:
        pairs = pairs[:max_images]
    if not pairs:
        raise ValueError("No paired x2 benchmark scenes were found.")
    pairs_hash = paired_content_sha256(pairs)
    device = choose_device(device_name)
    config = training.get("architecture_config")
    if not isinstance(config, dict):
        raise ValueError("V6 training metrics are missing architecture_config.")
    model = PULSEV6SpatialNet(**config).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)

    pulse_squared_error = 0.0
    bicubic_squared_error = 0.0
    pixels_total = 0
    inference_seconds = 0.0
    per_image: list[dict[str, Any]] = []
    for hr_path, lr_path, relative_name in pairs:
        target = image_tensor(hr_path).to(device)
        low = image_tensor(lr_path).to(device)
        expected = (low.shape[-2] * 2, low.shape[-1] * 2)
        if tuple(target.shape[-2:]) != expected:
            raise ValueError(f"Benchmark pair {relative_name} is not exact x2.")
        started = time.perf_counter()
        with torch.inference_mode():
            prediction = predict_dihedral_ensemble(model, low, tta_views=tta_views).clamp(0.0, 1.0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - started
        bicubic = F.interpolate(low, size=expected, mode="bicubic", align_corners=False).clamp(0, 1)
        if prediction.shape != target.shape or bicubic.shape != target.shape:
            raise RuntimeError(f"V6 output shape mismatch for {relative_name}.")
        pixel_count = target.numel()
        pulse_mse = float(F.mse_loss(prediction, target).item())
        bicubic_mse = float(F.mse_loss(bicubic, target).item())
        pulse_squared_error += pulse_mse * pixel_count
        bicubic_squared_error += bicubic_mse * pixel_count
        pixels_total += pixel_count
        pulse_ssim, bicubic_ssim = ssim_score(prediction, target), ssim_score(bicubic, target)
        detail_metrics = compute_detail_metrics(prediction, target)
        per_image.append({
            "image": relative_name,
            "pulse_psnr_db": psnr_from_mse(pulse_mse),
            "bicubic_psnr_db": psnr_from_mse(bicubic_mse),
            "gain_db": psnr_from_mse(pulse_mse) - psnr_from_mse(bicubic_mse),
            "pulse_ssim": pulse_ssim,
            "bicubic_ssim": bicubic_ssim,
            "ssim_gain": pulse_ssim - bicubic_ssim,
            **detail_metrics,
        })
    if pixels_total < 1:
        raise RuntimeError("V6 benchmark processed zero pixels.")
    per_image = assign_detail_buckets(per_image)
    detail_summary = summarize_detail_buckets(per_image)
    pulse_psnr = psnr_from_mse(pulse_squared_error / pixels_total)
    bicubic_psnr = psnr_from_mse(bicubic_squared_error / pixels_total)
    report = {
        "schema_version": 1,
        "model": "PULSEV6SpatialNet-x2",
        "model_architecture_version": 6,
        "architecture_config": config,
        "checkpoint_sha256": sha256_file(checkpoint),
        "training_metrics_sha256": sha256_file(metrics_path),
        "dataset_provenance": provenance.strip(),
        "benchmark_pairs_sha256": pairs_hash,
        "device": str(device),
        "tta_views": tta_views,
        "inference_mode": "single" if tta_views == 1 else f"dihedral_{tta_views}view_self_ensemble",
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
        "average_inference_ms_per_scene": inference_seconds * 1000.0 / len(per_image),
        "detail_diagnostics": {
            "method": "rank-based target Sobel-gradient tertiles; diagnostic-only, not a perceptual-quality claim",
            "buckets": detail_summary,
        },
        "per_image": per_image,
        "training_epochs": training.get("epochs"),
        "training_samples": training.get("train_images_used"),
        "training_device": training.get("device"),
        "training_torch_version": training.get("torch_version"),
        "training_samples_per_second": (training.get("history") or [{}])[-1].get("samples_per_second"),
        "training_dataset_audit_sha256": training.get("dataset_audit_sha256"),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    parser.add_argument("--hr-dir", type=Path, required=True)
    parser.add_argument("--lr-dir", type=Path, required=True)
    parser.add_argument("--dataset-provenance", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--tta-views", type=int, choices=(1, 4, 8), default=1, help="Optional dihedral self-ensemble views; 1 is standard inference.")
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint, args.training_metrics, args.hr_dir, args.lr_dir,
        args.dataset_provenance, args.output, device_name=args.device, max_images=args.max_images,
        tta_views=args.tta_views,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
