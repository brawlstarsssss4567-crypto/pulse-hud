#!/usr/bin/env python3
"""Evaluate a frozen PULSE RTX Neural checkpoint on independent test render scenes."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from audit_rt_denoise_dataset import audit_rt_denoise_dataset
from neural_denoiser import INPUT_ABI, MODEL_ARCHITECTURE_VERSION, PULSENeuralDenoiser
from train_pulse_neural_denoiser import RTDenoiseTileDataset
from recursive_learning import append_experiment, read_experiment_ledger


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def choose_device(name: str) -> torch.device:
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def assess_research_quality_gate(metrics: dict[str, Any]) -> dict[str, Any]:
    """Preliminary image-quality gate; deliberately not an Android/production release gate."""
    requirements = {
        "minimum_independent_scenes": 100,
        "minimum_psnr_gain_db": 0.05,
        "minimum_mean_ssim_gain": 0.0,
        "minimum_p10_scene_psnr_gain_db": -0.50,
        "minimum_p10_scene_ssim_gain": -0.02,
        "maximum_tile_regression_fraction": 0.25,
    }
    scenes = metrics.get("scenes_evaluated")
    if isinstance(scenes, bool) or not isinstance(scenes, int) or scenes < 0:
        raise ValueError("scenes_evaluated must be a non-negative integer.")
    values = {
        "psnr_gain_over_noisy_db": metrics.get("psnr_gain_over_noisy_db"),
        "mean_ssim_gain": metrics.get("mean_ssim_gain"),
        "p10_scene_psnr_gain_db": metrics.get("p10_scene_psnr_gain_db"),
        "p10_scene_ssim_gain": metrics.get("p10_scene_ssim_gain"),
        "tile_psnr_regression_fraction": metrics.get("tile_psnr_regression_fraction"),
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite measured value.")
    if not 0.0 <= float(values["tile_psnr_regression_fraction"]) <= 1.0:
        raise ValueError("tile_psnr_regression_fraction must be in [0,1].")

    reasons = []
    if scenes < requirements["minimum_independent_scenes"]:
        reasons.append("INSUFFICIENT_INDEPENDENT_SCENES")
    if values["psnr_gain_over_noisy_db"] < requirements["minimum_psnr_gain_db"]:
        reasons.append("PSNR_GAIN_BELOW_THRESHOLD")
    if values["mean_ssim_gain"] < requirements["minimum_mean_ssim_gain"]:
        reasons.append("MEAN_SSIM_REGRESSION")
    if values["p10_scene_psnr_gain_db"] < requirements["minimum_p10_scene_psnr_gain_db"]:
        reasons.append("LOWER_TAIL_SCENE_PSNR_REGRESSION")
    if values["p10_scene_ssim_gain"] < requirements["minimum_p10_scene_ssim_gain"]:
        reasons.append("LOWER_TAIL_SCENE_SSIM_REGRESSION")
    if values["tile_psnr_regression_fraction"] > requirements["maximum_tile_regression_fraction"]:
        reasons.append("TOO_MANY_TILE_REGRESSIONS")
    return {
        "status": "RESEARCH_QUALITY_PASS" if not reasons else "REJECTED",
        "requirements": requirements,
        "reasons": reasons,
        "is_release_gate": False,
    }


def ssim_per_image(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return one channel-averaged SSIM value per NCHW image in [0,1] range."""
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("SSIM inputs must be matching NCHW RGB tensors.")
    mean_x = F.avg_pool2d(prediction, kernel_size=11, stride=1, padding=5)
    mean_y = F.avg_pool2d(target, kernel_size=11, stride=1, padding=5)
    mean_x2 = mean_x.square()
    mean_y2 = mean_y.square()
    mean_xy = mean_x * mean_y
    variance_x = F.avg_pool2d(prediction.square(), 11, 1, 5) - mean_x2
    variance_y = F.avg_pool2d(target.square(), 11, 1, 5) - mean_y2
    covariance = F.avg_pool2d(prediction * target, 11, 1, 5) - mean_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    numerator = (2.0 * mean_xy + c1) * (2.0 * covariance + c2)
    denominator = (mean_x2 + mean_y2 + c1) * (variance_x + variance_y + c2)
    score = numerator / denominator.clamp_min(1e-12)
    return score.mean(dim=(1, 2, 3)).clamp(-1.0, 1.0)


@torch.no_grad()
def evaluate_checkpoint(
    data_root: Path,
    checkpoint_path: Path,
    *,
    batch_size: int = 8,
    device_name: str = "auto",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate only the independent test split; never changes or selects weights."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    audit = audit_rt_denoise_dataset(data_root)
    audit_fingerprint = hashlib.sha256(
        json.dumps(audit, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    manifest_path = data_root / "rt_denoise_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_scenes = [scene for scene in manifest["scenes"] if scene["split"] == "test"]
    scene_ids = [scene["scene_id"] for scene in test_scenes]
    tile_to_scene = [
        scene["scene_id"]
        for scene in test_scenes
        for _tile in scene["tiles"]
    ]
    dataset = RTDenoiseTileDataset(
        data_root,
        "test",
        float(manifest["radiance_peak"]),
        training=False,
        return_index=True,
    )
    if len(tile_to_scene) != len(dataset):
        raise RuntimeError("Test scene-to-tile mapping does not match the test dataset.")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = PULSENeuralDenoiser().to(choose_device(device_name)).eval()
    model.load_state_dict(state, strict=True)
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Warm up the exact model/device before measuring host inference latency.
    first_batch = next(iter(loader))
    warm_guides = first_batch[0].to(device)
    for _ in range(2):
        _ = model(warm_guides)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    model_mse_by_tile: list[float] = []
    baseline_mse_by_tile: list[float] = []
    model_ssim_by_tile: list[float] = []
    baseline_ssim_by_tile: list[float] = []
    inference_seconds = 0.0
    inferred_tiles = 0

    for guides, target, indices in loader:
        guides = guides.to(device, non_blocking=device.type == "cuda")
        target = target.to(device, non_blocking=device.type == "cuda")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        prediction = model(guides).float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - started

        target = target.float()
        noisy_baseline = guides[:, :3].float()
        tile_mse = (prediction - target).square().mean(dim=(1, 2, 3))
        base_mse = (noisy_baseline - target).square().mean(dim=(1, 2, 3))
        tile_ssim = ssim_per_image(prediction.clamp(0, 1), target)
        base_ssim = ssim_per_image(noisy_baseline.clamp(0, 1), target)
        model_mse_by_tile.extend(tile_mse.detach().cpu().tolist())
        baseline_mse_by_tile.extend(base_mse.detach().cpu().tolist())
        model_ssim_by_tile.extend(tile_ssim.detach().cpu().tolist())
        baseline_ssim_by_tile.extend(base_ssim.detach().cpu().tolist())
        inferred_tiles += int(indices.numel())

    if not inferred_tiles:
        raise RuntimeError("Independent test split produced no evaluated tiles.")

    model_mse = max(float(np.mean(model_mse_by_tile)), 1e-12)
    baseline_mse = max(float(np.mean(baseline_mse_by_tile)), 1e-12)
    model_psnr = -10.0 * float(np.log10(model_mse))
    baseline_psnr = -10.0 * float(np.log10(baseline_mse))
    tile_gains = -10.0 * np.log10(
        np.maximum(np.asarray(model_mse_by_tile), 1e-12)
        / np.maximum(np.asarray(baseline_mse_by_tile), 1e-12)
    )
    tile_ssim_gains = (
        np.asarray(model_ssim_by_tile) - np.asarray(baseline_ssim_by_tile)
    )

    scene_rows = []
    cursor = 0
    for scene in test_scenes:
        count = len(scene["tiles"])
        if count < 1:
            continue
        model_mse_scene = max(float(np.mean(model_mse_by_tile[cursor:cursor + count])), 1e-12)
        base_mse_scene = max(float(np.mean(baseline_mse_by_tile[cursor:cursor + count])), 1e-12)
        gain_scene = -10.0 * float(np.log10(model_mse_scene / base_mse_scene))
        ssim_gain_scene = float(
            np.mean(model_ssim_by_tile[cursor:cursor + count])
            - np.mean(baseline_ssim_by_tile[cursor:cursor + count])
        )
        scene_rows.append({
            "scene_id": scene["scene_id"],
            "tiles": count,
            "model_psnr_db": -10.0 * float(np.log10(model_mse_scene)),
            "noisy_input_psnr_db": -10.0 * float(np.log10(base_mse_scene)),
            "psnr_gain_over_noisy_db": gain_scene,
            "ssim_gain_over_noisy": ssim_gain_scene,
        })
        cursor += count

    gains = np.asarray([row["psnr_gain_over_noisy_db"] for row in scene_rows], dtype=np.float64)
    scene_ssim_gains = np.asarray([row["ssim_gain_over_noisy"] for row in scene_rows], dtype=np.float64)
    checkpoint_hash = sha256_file(checkpoint_path)
    metrics = {
        "schema_version": 1,
        "model": "PULSENeuralDenoiser",
        "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
        "input_abi": INPUT_ABI,
        "dataset_provenance": "PULSE RTX paired path-traced render manifest",
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "dataset_audit_fingerprint_sha256": audit_fingerprint,
        "checkpoint_sha256": checkpoint_hash,
        "benchmark_split": "test",
        "independent_benchmark": True,
        "scenes_evaluated": len(scene_rows),
        "scene_ids": scene_ids,
        "tiles_evaluated": inferred_tiles,
        "radiance_peak": float(manifest["radiance_peak"]),
        "depth_far": float(manifest["depth_far"]),
        "model_global_mse": model_mse,
        "noisy_input_global_mse": baseline_mse,
        "model_global_psnr_db": model_psnr,
        "noisy_input_global_psnr_db": baseline_psnr,
        "psnr_gain_over_noisy_db": model_psnr - baseline_psnr,
        "mean_ssim": float(np.mean(model_ssim_by_tile)),
        "noisy_input_mean_ssim": float(np.mean(baseline_ssim_by_tile)),
        "mean_ssim_gain": float(np.mean(tile_ssim_gains)),
        "p10_tile_psnr_gain_db": float(np.percentile(tile_gains, 10)),
        "p10_tile_ssim_gain": float(np.percentile(tile_ssim_gains, 10)),
        "tile_psnr_regression_fraction": float(np.mean(tile_gains < 0.0)),
        "p10_scene_psnr_gain_db": float(np.percentile(gains, 10)) if len(gains) else None,
        "p10_scene_ssim_gain": float(np.percentile(scene_ssim_gains, 10)) if len(scene_ssim_gains) else None,
        "host_device": str(device),
        "host_inference_latency_ms_per_tile": 1000.0 * inference_seconds / inferred_tiles,
        "host_peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda" else None
        ),
        "lpips_status": "NOT_MEASURED",
        "android_latency_status": "NOT_MEASURED",
        "promotion_status": "NOT_PROMOTABLE_MISSING_LPIPS_AND_ANDROID_BENCHMARK",
        "scenes": scene_rows,
    }
    research_gate = assess_research_quality_gate({
        "scenes_evaluated": len(scene_rows),
        "psnr_gain_over_noisy_db": model_psnr - baseline_psnr,
        "mean_ssim_gain": metrics["mean_ssim_gain"],
        "p10_scene_psnr_gain_db": metrics["p10_scene_psnr_gain_db"],
        "p10_scene_ssim_gain": metrics["p10_scene_ssim_gain"],
        "tile_psnr_regression_fraction": metrics["tile_psnr_regression_fraction"],
    })
    metrics["research_quality_gate"] = research_gate
    metrics["release_gate_status"] = "NOT_PROMOTABLE_MISSING_LPIPS_AND_ANDROID_BENCHMARK"
        source_commit = __import__("os").environ.get("GITHUB_SHA", "LOCAL_UNPINNED")
    experiment_id = (
        f"pulse-rtx-neural-test-v{MODEL_ARCHITECTURE_VERSION}-"
        f"{checkpoint_hash[:12]}-{metrics['dataset_manifest_sha256'][:12]}-{source_commit[:7]}"
    )
    ledger_path = checkpoint_path.parent / "experiment_ledger.jsonl"
    ledger_metrics = {
        "checkpoint_sha256": checkpoint_hash,
        "test_manifest_sha256": metrics["dataset_manifest_sha256"],
        "test_scenes": len(scene_rows),
        "test_tiles": inferred_tiles,
        "model_global_psnr_db": model_psnr,
        "noisy_input_global_psnr_db": baseline_psnr,
        "psnr_gain_over_noisy_db": model_psnr - baseline_psnr,
        "mean_ssim": metrics["mean_ssim"],
        "mean_ssim_gain": metrics["mean_ssim_gain"],
        "p10_scene_psnr_gain_db": metrics["p10_scene_psnr_gain_db"],
        "host_device": str(device),
        "lpips_status": "NOT_MEASURED",
        "android_latency_status": "NOT_MEASURED",
    }
    ledger_config = {
        "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
        "input_abi": INPUT_ABI,
        "batch_size": batch_size,
        "device": str(device),
    }
    ledger_gate = {
        "status": "NOT_PROMOTABLE_MISSING_LPIPS_AND_ANDROID_BENCHMARK",
        "research_quality_gate": research_gate,
        "reason": (
            "Independent image-quality scores were measured, but LPIPS and real Android "
            "latency/memory evidence are not present."
        ),
    }
    prior_records = [
        item for item in read_experiment_ledger(ledger_path)
        if item.get("experiment_id") == experiment_id
    ]
    if prior_records:
        prior = prior_records[-1]
        if (
            prior.get("metrics") != ledger_metrics
            or prior.get("config") != ledger_config
            or prior.get("gate") != ledger_gate
            or prior.get("git_commit") != source_commit
        ):
            raise RuntimeError("Existing RTX independent-test record conflicts with current evidence.")
    else:
        append_experiment(
            ledger_path,
            experiment_id=experiment_id,
            track="rtx_neural_denoise",
            git_commit=source_commit,
            dataset_fingerprint=metrics["dataset_manifest_sha256"],
            config=ledger_config,
            metrics=ledger_metrics,
            gate=ledger_gate,
        )
    metrics["experiment_id"] = experiment_id
    metrics["experiment_ledger"] = str(ledger_path)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/rtx-neural/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rtx-neural-test.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    result = evaluate_checkpoint(
        args.data,
        args.checkpoint,
        batch_size=args.batch_size,
        device_name=args.device,
        output_path=args.output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
