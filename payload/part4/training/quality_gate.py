"""Independent benchmark and audited-sample gate for PULSE x2 model packaging."""
from __future__ import annotations

import math
import re
from typing import Any

MIN_BENCHMARK_IMAGES = 100
MIN_GAIN_DB = 0.05
MIN_ABSOLUTE_PSNR_DB = 35.0
MIN_SSIM_GAIN = 0.0
MIN_TRAIN_IMAGES = 1_000_000
MIN_P10_IMAGE_GAIN_DB = -0.50
MIN_P10_IMAGE_SSIM_GAIN = -0.02
MAX_SIGNIFICANT_PSNR_REGRESSION_FRACTION = 0.25


def assess_quality_gate(
    metrics: dict[str, Any],
    checkpoint_sha256: str,
    training: dict[str, Any] | None = None,
    min_images: int = MIN_BENCHMARK_IMAGES,
    min_gain_db: float = MIN_GAIN_DB,
    min_ssim_gain: float = MIN_SSIM_GAIN,
) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        raise ValueError("Benchmark report must be a JSON object.")
    if not isinstance(training, dict):
        raise ValueError("Training metrics must be a JSON object.")
    if metrics.get("model") != "PULSEReconstructionNet-x2" or metrics.get("scale_factor") != 2:
        raise ValueError("Benchmark report is not for the PULSE x2 model.")
    if metrics.get("inference_abi") != "PULSE_ANDROID_X2_TILE_64X64" or metrics.get("tile_size") != 64:
        raise ValueError("Benchmark must use the exact Android 64x64 tile inference ABI.")
    if metrics.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Benchmark report checkpoint hash does not match the exported checkpoint.")

    benchmark_provenance = metrics.get("dataset_provenance")
    if (
        not isinstance(benchmark_provenance, str)
        or "Phips/lucid-val-512" not in benchmark_provenance
        or "CC0-1.0" not in benchmark_provenance
    ):
        raise ValueError("Benchmark provenance must identify the CC0 LUCID held-out dataset.")

    train_provenance = training.get("dataset_provenance")
    if (
        not isinstance(train_provenance, str)
        or "Phips/lucid-cc0-v2" not in train_provenance
        or "CC0-1.0" not in train_provenance
    ):
        raise ValueError("Training provenance must identify the CC0 LUCID training dataset.")

    if training.get("train_sample_unit") != "LUCID_TILE":
        raise ValueError("Training sample unit must be LUCID_TILE; arbitrary files are not eligible.")

    audit_hash = training.get("dataset_audit_sha256")
    if not isinstance(audit_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", audit_hash):
        raise ValueError("A valid dataset audit SHA-256 is required.")

    train_unique = training.get("train_images_audited")
    train_files = training.get("train_images_used")
    epochs = training.get("epochs")
    validation_unique = training.get("validation_images_audited")
    if (
        not isinstance(train_unique, int)
        or not isinstance(train_files, int)
        or not isinstance(epochs, int)
        or not isinstance(validation_unique, int)
        or train_unique < 0
        or train_files < 0
        or epochs < 0
        or validation_unique < 0
    ):
        raise ValueError("Audited sample counts or epoch count are invalid.")
    if train_unique > train_files:
        raise ValueError("Unique audited training tiles cannot exceed the number of files used.")

    # Preserve real measured image-quality deltas even when another gate (such
    # as training scale or validation coverage) prevents model signing.
    images = metrics.get("images_evaluated")
    if not isinstance(images, int) or images < 0:
        raise ValueError("Benchmark image count is invalid.")

    pulse = float(metrics.get("pulse_global_psnr_db", float("nan")))
    baseline = float(metrics.get("bicubic_global_psnr_db", float("nan")))
    pulse_ssim = float(metrics.get("pulse_mean_ssim", float("nan")))
    baseline_ssim = float(metrics.get("bicubic_mean_ssim", float("nan")))
    if not all(math.isfinite(value) for value in (pulse, baseline, pulse_ssim, baseline_ssim)):
        raise ValueError("Benchmark PSNR and SSIM values must be finite.")
    if not all(-1.0 <= value <= 1.0 for value in (pulse_ssim, baseline_ssim)):
        raise ValueError("Benchmark SSIM values are outside the valid range.")

    p10_image_gain = float(metrics.get("p10_image_gain_db", float("nan")))
    p10_image_ssim_gain = float(metrics.get("p10_image_ssim_gain", float("nan")))
    regression_fraction = float(metrics.get("psnr_regression_fraction", float("nan")))
    if not all(math.isfinite(value) for value in (p10_image_gain, p10_image_ssim_gain, regression_fraction)):
        raise ValueError("Per-scene benchmark distribution metrics must be finite.")
    if not -2.0 <= p10_image_ssim_gain <= 2.0 or not 0.0 <= regression_fraction <= 1.0:
        raise ValueError("Per-scene benchmark distribution metrics are outside the valid range.")

    gain = pulse - baseline
    ssim_gain = pulse_ssim - baseline_ssim

    result = {
        "images": images,
        "gain_db": gain,
        "absolute_psnr_db": pulse,
        "minimum_absolute_psnr_db": MIN_ABSOLUTE_PSNR_DB,
        "ssim_gain": ssim_gain,
        "p10_image_gain_db": p10_image_gain,
        "p10_image_ssim_gain": p10_image_ssim_gain,
        "psnr_regression_fraction": regression_fraction,
        "minimum_p10_image_gain_db": MIN_P10_IMAGE_GAIN_DB,
        "minimum_p10_image_ssim_gain": MIN_P10_IMAGE_SSIM_GAIN,
        "maximum_significant_psnr_regression_fraction": MAX_SIGNIFICANT_PSNR_REGRESSION_FRACTION,
        "train_images": train_unique,
        "train_files": train_files,
        "epochs": epochs,
        "minimum_train_images": MIN_TRAIN_IMAGES,
        "minimum_train_epochs": 20,
        "minimum_gain_db": min_gain_db,
        "minimum_ssim_gain": min_ssim_gain,
        "dataset_audit_sha256": audit_hash,
        "inference_abi": metrics.get("inference_abi"),
        "tile_size": metrics.get("tile_size"),
    }

    if train_unique < MIN_TRAIN_IMAGES or epochs < 20:
        return {"status": "INSUFFICIENT_TRAINING_SCALE", **result}
    if images < min_images or validation_unique < min_images or images != validation_unique:
        return {"status": "INSUFFICIENT_VALIDATION_COVERAGE", **result}
    if pulse < MIN_ABSOLUTE_PSNR_DB:
        return {"status": "BELOW_TARGET_PSNR", **result}

    scene_quality_ok = (
        p10_image_gain >= MIN_P10_IMAGE_GAIN_DB
        and p10_image_ssim_gain >= MIN_P10_IMAGE_SSIM_GAIN
        and regression_fraction <= MAX_SIGNIFICANT_PSNR_REGRESSION_FRACTION
    )
    if not scene_quality_ok:
        status = "SCENE_QUALITY_REGRESSION"
    else:
        status = "PASS" if gain >= min_gain_db and ssim_gain >= min_ssim_gain else "BELOW_BICUBIC"
    return {"status": status, **result}
