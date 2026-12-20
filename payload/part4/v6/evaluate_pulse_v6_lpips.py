"""Paired V5/V6 LPIPS evaluation on the exact frozen Android x2 scene set.

Uses one deterministic central 128x128 LR crop (and its exact 256x256 HR
counterpart) per 512x512 validation source photo. Both models see precisely the
same crop. The report fingerprints the full original HR/LR pairs and both
checkpoints; the crop policy is recorded so the score cannot be misrepresented
as a full-frame LPIPS evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable

import torch

_TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from evaluate_paired_sr import (  # noqa: E402
    image_tensor,
    pair_files,
    paired_content_sha256,
    run_x2_tiled,
    sha256_file,
)
from export_model_support import build_export_model  # noqa: E402
from pulse_v6_spatial_model import PULSEV6SpatialNet  # noqa: E402

DEFAULT_CROP_LR = 128
MINIMUM_SCENES = 512


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a SHA-256 digest.")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{label} must be a SHA-256 digest.") from error
    return value.lower()


def validate_reference_reports(
    v5_training: dict[str, Any],
    v6_training: dict[str, Any],
    v5_report: dict[str, Any],
    v6_report: dict[str, Any],
    v5_v6_comparison: dict[str, Any],
    v5_checkpoint_sha256: str,
    v6_checkpoint_sha256: str,
    pairs_sha256: str,
    pair_count: int,
) -> None:
    if v5_training.get("model_architecture_version") != 5:
        raise ValueError("V5 training metrics do not identify architecture version 5.")
    if v6_training.get("model_architecture_version") != 6:
        raise ValueError("V6 training metrics do not identify architecture version 6.")
    if v6_training.get("architecture") != "PULSEV6SpatialNet-x2":
        raise ValueError("V6 training metrics do not identify PULSEV6SpatialNet-x2.")

    if _sha(v5_checkpoint_sha256, "V5 checkpoint hash") != _sha(v5_report.get("checkpoint_sha256"), "V5 benchmark checkpoint hash"):
        raise ValueError("V5 report does not match the selected V5 checkpoint.")
    if _sha(v6_checkpoint_sha256, "V6 checkpoint hash") != _sha(v6_report.get("checkpoint_sha256"), "V6 benchmark checkpoint hash"):
        raise ValueError("V6 report does not match the selected V6 checkpoint.")

    for label, report in (("V5", v5_report), ("V6", v6_report)):
        if report.get("images_evaluated") != pair_count:
            raise ValueError(f"{label} benchmark scene count differs from the paired LPIPS input.")
        if _sha(report.get("benchmark_pairs_sha256"), f"{label} pair fingerprint") != pairs_sha256:
            raise ValueError(f"{label} benchmark was not run on the exact LPIPS HR/LR pairs.")
    if v5_report.get("dataset_provenance") != v6_report.get("dataset_provenance"):
        raise ValueError("V5/V6 spatial benchmark provenance differs.")

    if v5_v6_comparison.get("images_evaluated") != pair_count:
        raise ValueError("V5/V6 comparison scene count differs from the LPIPS input.")
    if _sha(v5_v6_comparison.get("benchmark_pairs_sha256"), "V5/V6 comparison pair fingerprint") != pairs_sha256:
        raise ValueError("V5/V6 comparison does not use the exact LPIPS HR/LR pairs.")
    v5_row = v5_v6_comparison.get("v5")
    v6_row = v5_v6_comparison.get("v6")
    if not isinstance(v5_row, dict) or not isinstance(v6_row, dict):
        raise ValueError("V5/V6 comparison is missing checkpoint records.")
    if _sha(v5_row.get("checkpoint_sha256"), "comparison V5 checkpoint hash") != v5_checkpoint_sha256:
        raise ValueError("V5/V6 comparison identifies a different V5 checkpoint.")
    if _sha(v6_row.get("checkpoint_sha256"), "comparison V6 checkpoint hash") != v6_checkpoint_sha256:
        raise ValueError("V5/V6 comparison identifies a different V6 checkpoint.")


def center_crop_x2(low: torch.Tensor, high: torch.Tensor, crop_lr_size: int = DEFAULT_CROP_LR) -> tuple[torch.Tensor, torch.Tensor]:
    """Take a deterministic centered LR crop and the exact x2 HR counterpart."""
    if low.ndim != 4 or high.ndim != 4 or low.shape[0] != 1 or high.shape[0] != 1:
        raise ValueError("LPIPS evaluation expects one NCHW image pair at a time.")
    if low.shape[1] != 3 or high.shape[1] != 3:
        raise ValueError("LPIPS evaluation requires RGB images.")
    if crop_lr_size < 64 or crop_lr_size % 64 != 0:
        raise ValueError("LR crop size must be a positive multiple of 64 and at least 64.")
    if high.shape[-2] != low.shape[-2] * 2 or high.shape[-1] != low.shape[-1] * 2:
        raise ValueError("HR/LR images must be an exact x2 pair.")
    if low.shape[-2] < crop_lr_size or low.shape[-1] < crop_lr_size:
        raise ValueError("LR scene is smaller than the requested LPIPS crop.")
    top = (low.shape[-2] - crop_lr_size) // 2
    left = (low.shape[-1] - crop_lr_size) // 2
    low_crop = low[:, :, top:top + crop_lr_size, left:left + crop_lr_size]
    high_top, high_left = top * 2, left * 2
    high_crop = high[:, :, high_top:high_top + crop_lr_size * 2, high_left:high_left + crop_lr_size * 2]
    return low_crop.contiguous(), high_crop.contiguous()


def assemble_lpips_report(
    *,
    v5_scores: list[float],
    v6_scores: list[float],
    scene_names: list[str],
    pairs_sha256: str,
    v5_checkpoint_sha256: str,
    v6_checkpoint_sha256: str,
    network: str,
    crop_lr_size: int,
    package_version: str,
) -> dict[str, Any]:
    if len(scene_names) < MINIMUM_SCENES:
        raise ValueError(f"Production LPIPS evidence requires at least {MINIMUM_SCENES} independent scenes.")
    if len(v5_scores) != len(scene_names) or len(v6_scores) != len(scene_names):
        raise ValueError("LPIPS score arrays must align one-to-one with the ordered scene list.")
    if len(set(scene_names)) != len(scene_names):
        raise ValueError("LPIPS scene names must be unique.")
    if not network or not package_version:
        raise ValueError("LPIPS network and package version must be recorded.")
    v5_values = [float(value) for value in v5_scores]
    v6_values = [float(value) for value in v6_scores]
    if not all(math.isfinite(value) and value >= 0.0 for value in v5_values + v6_values):
        raise ValueError("LPIPS scores must be finite non-negative numbers.")
    v5_mean = sum(v5_values) / len(v5_values)
    v6_mean = sum(v6_values) / len(v6_values)
    return {
        "schema_version": 1,
        "metric": "LPIPS",
        "network": network,
        "package": "lpips",
        "package_version": package_version,
        "benchmark_pairs_sha256": _sha(pairs_sha256, "paired HR/LR fingerprint"),
        "images_evaluated": len(scene_names),
        "crop_policy": {
            "method": "deterministic_center_crop",
            "lr_crop_pixels": crop_lr_size,
            "hr_crop_pixels": crop_lr_size * 2,
            "one_crop_per_original_source_photo": True,
        },
        "v5_checkpoint_sha256": _sha(v5_checkpoint_sha256, "V5 checkpoint hash"),
        "v6_checkpoint_sha256": _sha(v6_checkpoint_sha256, "V6 checkpoint hash"),
        "v5_mean_lpips": v5_mean,
        "v6_mean_lpips": v6_mean,
        "delta": v6_mean - v5_mean,
        "v6_no_lpips_regression": v6_mean <= v5_mean,
        "per_image": [
            {
                "image": name,
                "v5_lpips": old,
                "v6_lpips": new,
                "delta": new - old,
            }
            for name, old, new in zip(scene_names, v5_values, v6_values)
        ],
    }


def _package_version() -> str:
    try:
        return version("lpips")
    except PackageNotFoundError as error:
        raise RuntimeError("Optional dependency 'lpips' is missing; install payload/part4/v6/requirements-lpips.txt.") from error


def evaluate_lpips(
    *,
    v5_checkpoint: Path,
    v5_training_metrics: Path,
    v6_checkpoint: Path,
    v6_training_metrics: Path,
    v5_benchmark: Path,
    v6_benchmark: Path,
    v5_v6_comparison: Path,
    hr_dir: Path,
    lr_dir: Path,
    output: Path,
    device_name: str = "cpu",
    crop_lr_size: int = DEFAULT_CROP_LR,
    max_images: int = 0,
    lpips_model: Any | None = None,
) -> dict[str, Any]:
    """Evaluate V5/V6 LPIPS on exactly the same ordered held-out source photos."""
    import torch

    paths = [
        v5_checkpoint, v5_training_metrics, v6_checkpoint, v6_training_metrics,
        v5_benchmark, v6_benchmark, v5_v6_comparison,
    ]
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Required LPIPS model/evidence files are missing: " + ", ".join(missing))

    v5_metrics = json.loads(Path(v5_training_metrics).read_text(encoding="utf-8"))
    v6_metrics = json.loads(Path(v6_training_metrics).read_text(encoding="utf-8"))
    v5_report = json.loads(Path(v5_benchmark).read_text(encoding="utf-8"))
    v6_report = json.loads(Path(v6_benchmark).read_text(encoding="utf-8"))
    comparison = json.loads(Path(v5_v6_comparison).read_text(encoding="utf-8"))
    pairs = pair_files(Path(hr_dir), Path(lr_dir))
    if max_images:
        if max_images < MINIMUM_SCENES:
            raise ValueError("LPIPS production evaluation cannot use fewer than 512 scenes.")
        pairs = pairs[:max_images]
    if len(pairs) < MINIMUM_SCENES:
        raise ValueError(f"LPIPS requires at least {MINIMUM_SCENES} paired scenes.")
    pair_hash = paired_content_sha256(pairs)
    v5_checkpoint_hash = sha256_file(Path(v5_checkpoint))
    v6_checkpoint_hash = sha256_file(Path(v6_checkpoint))
    validate_reference_reports(
        v5_metrics, v6_metrics, v5_report, v6_report, comparison,
        v5_checkpoint_hash, v6_checkpoint_hash, pair_hash, len(pairs),
    )

    device = torch.device(device_name)
    if lpips_model is None:
        try:
            import lpips
        except ImportError as error:
            raise RuntimeError("Optional dependency 'lpips' is missing; install requirements-lpips.txt.") from error
        metric = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        lpips_network = "alex"
        lpips_version = _package_version()
    else:
        metric = lpips_model.to(device).eval()
        lpips_network = getattr(metric, "net", "injected-test-metric")
        lpips_version = _package_version() if "lpips" in sys.modules else "injected-test-metric"

    v5_model, _, _ = build_export_model(v5_metrics)
    v5_model = v5_model.to(device).eval()
    v6_config = v6_metrics.get("architecture_config")
    if not isinstance(v6_config, dict):
        raise ValueError("V6 training metrics are missing architecture_config.")
    v6_model = PULSEV6SpatialNet(**v6_config).to(device).eval()
    v5_model.load_state_dict(torch.load(v5_checkpoint, map_location=device, weights_only=True), strict=True)
    v6_model.load_state_dict(torch.load(v6_checkpoint, map_location=device, weights_only=True), strict=True)

    v5_scores: list[float] = []
    v6_scores: list[float] = []
    scene_names: list[str] = []
    with torch.inference_mode():
        for hr_path, lr_path, relative_name in pairs:
            target = image_tensor(hr_path).to(device)
            low = image_tensor(lr_path).to(device)
            low_crop, target_crop = center_crop_x2(low, target, crop_lr_size)
            v5_prediction = run_x2_tiled(v5_model, low_crop).clamp(0.0, 1.0)
            v6_prediction = run_x2_tiled(v6_model, low_crop).clamp(0.0, 1.0)
            if v5_prediction.shape != target_crop.shape or v6_prediction.shape != target_crop.shape:
                raise RuntimeError(f"LPIPS output does not match the HR crop for scene {relative_name}.")
            predicted = torch.cat((v5_prediction, v6_prediction), dim=0) * 2.0 - 1.0
            reference = torch.cat((target_crop, target_crop), dim=0) * 2.0 - 1.0
            score_tensor = metric(predicted, reference).reshape(2, -1).mean(dim=1)
            scores = [float(value) for value in score_tensor.detach().cpu().tolist()]
            if not all(math.isfinite(value) and value >= 0.0 for value in scores):
                raise RuntimeError(f"Non-finite LPIPS score for scene {relative_name}.")
            v5_scores.append(scores[0])
            v6_scores.append(scores[1])
            scene_names.append(relative_name)

    result = assemble_lpips_report(
        v5_scores=v5_scores,
        v6_scores=v6_scores,
        scene_names=scene_names,
        pairs_sha256=pair_hash,
        v5_checkpoint_sha256=v5_checkpoint_hash,
        v6_checkpoint_sha256=v6_checkpoint_hash,
        network=str(lpips_network),
        crop_lr_size=crop_lr_size,
        package_version=lpips_version,
    )
    result.update({
        "dataset_provenance": v6_report.get("dataset_provenance"),
        "v5_benchmark_report_sha256": sha256_file(Path(v5_benchmark)),
        "v6_benchmark_report_sha256": sha256_file(Path(v6_benchmark)),
        "v5_v6_comparison_report_sha256": sha256_file(Path(v5_v6_comparison)),
        "evaluation_device": str(device),
        "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
        "notes": "LPIPS is computed on one deterministic centered 128x128 LR crop per original source photo and its aligned 256x256 HR crop; the full paired-file fingerprint covers the complete 512-scene dataset.",
    })
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-checkpoint", type=Path, required=True)
    parser.add_argument("--v5-training-metrics", type=Path, required=True)
    parser.add_argument("--v6-checkpoint", type=Path, required=True)
    parser.add_argument("--v6-training-metrics", type=Path, required=True)
    parser.add_argument("--v5-benchmark", type=Path, required=True)
    parser.add_argument("--v6-benchmark", type=Path, required=True)
    parser.add_argument("--v5-v6-comparison", type=Path, required=True)
    parser.add_argument("--hr-dir", type=Path, required=True)
    parser.add_argument("--lr-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--crop-lr-size", type=int, default=DEFAULT_CROP_LR)
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()
    result = evaluate_lpips(
        v5_checkpoint=args.v5_checkpoint,
        v5_training_metrics=args.v5_training_metrics,
        v6_checkpoint=args.v6_checkpoint,
        v6_training_metrics=args.v6_training_metrics,
        v5_benchmark=args.v5_benchmark,
        v6_benchmark=args.v6_benchmark,
        v5_v6_comparison=args.v5_v6_comparison,
        hr_dir=args.hr_dir,
        lr_dir=args.lr_dir,
        output=args.output,
        device_name=args.device,
        crop_lr_size=args.crop_lr_size,
        max_images=args.max_images,
    )
    print(json.dumps({
        key: value for key, value in result.items() if key != "per_image"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
