"""Independent benchmark and audited-sample gate for PULSE x2 model packaging."""
from __future__ import annotations

import math
import re
from typing import Any

from db_metrics import analyze_psnr_gain

MIN_BENCHMARK_IMAGES = 100
MIN_GAIN_DB = 0.05
MIN_ABSOLUTE_PSNR_DB = 35.0
MIN_SSIM_GAIN = 0.0
MIN_TRAIN_IMAGES = 1_000_000
MIN_TRAIN_TILES = 1_000_000
MIN_P10_IMAGE_GAIN_DB = -0.50
MIN_P10_IMAGE_SSIM_GAIN = -0.02
MAX_SIGNIFICANT_PSNR_REGRESSION_FRACTION = 0.25
ALLOWED_STREAMING_LICENSES = {
    "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PUBLIC-DOMAIN", "OWNED"
}


def validate_training_source_contract(training: dict[str, Any]) -> str:
    """Accept legacy LUCID tiles or the audited SQLite corpus, never arbitrary untracked files."""
    sample_unit = training.get("train_sample_unit")
    provenance = training.get("dataset_provenance")
    if not isinstance(provenance, str) or len(provenance.strip()) < 12:
        raise ValueError("Training provenance must identify the source and rights.")
    if sample_unit == "LUCID_TILE":
        if "Phips/lucid-cc0-v2" not in provenance or "CC0-1.0" not in provenance:
            raise ValueError("Training provenance must identify the CC0 LUCID training dataset.")
        return "lucid"
    if sample_unit == "LUCID_SOURCE_PHOTO":
        if "Phips/lucid-cc0-v2" not in provenance or "CC0-1.0" not in provenance:
            raise ValueError("V6 source-photo training provenance must identify the CC0 LUCID photo corpus.")
        if training.get("source_group_split_verified") is not True:
            raise ValueError("V6 source-photo training requires a verified source-disjoint split.")
        manifest_hash = training.get("source_group_split_manifest_sha256")
        if not isinstance(manifest_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", manifest_hash):
            raise ValueError("V6 source-photo training requires the audited source-split manifest SHA-256.")
        for label in ("train_license_counts", "validation_license_counts"):
            counts = training.get(label)
            if not isinstance(counts, dict) or set(counts) != {"CC0-1.0"}:
                raise ValueError(f"V6 {label} must contain only audited CC0-1.0 images.")
            count = counts.get("CC0-1.0")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(f"V6 {label} must contain a positive CC0-1.0 source count.")
        return "lucid_source_photo"
    if sample_unit != "SOURCE_IMAGE_RANDOM_PATCH":
        raise ValueError("Training sample unit must be LUCID_TILE, LUCID_SOURCE_PHOTO or audited SOURCE_IMAGE_RANDOM_PATCH.")
    if training.get("streaming_index_schema") != 2:
        raise ValueError("Streaming training requires a supported SQLite index schema.")
    fingerprint = training.get("index_fingerprint")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
        raise ValueError("Streaming training requires a valid SQLite corpus fingerprint.")
    if training.get("source_group_split_verified") is not True:
        raise ValueError("Streaming source IDs must be verified as split-exclusive.")
    license_counts = training.get("train_license_counts")
    if not isinstance(license_counts, dict) or not license_counts:
        raise ValueError("Streaming training requires an audited training license summary.")
    for license_name, count in license_counts.items():
        if license_name not in ALLOWED_STREAMING_LICENSES:
            raise ValueError(f"Unapproved streaming training license: {license_name!r}.")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Streaming license counts must be positive integers.")
    return "streaming"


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
    expected_versions = {
        "PULSEReconstructionNet-x2": 4,
        "PULSEAstraSpatialReconstructionNet-x2": 5,
        "PULSEV6SpatialNet-x2": 6,
    }
    model_name = metrics.get("model")
    if model_name not in expected_versions or metrics.get("scale_factor") != 2:
        raise ValueError("Benchmark report is not for a supported PULSE x2 reconstruction model.")
    declared_version = metrics.get("model_architecture_version")
    if declared_version is not None and declared_version != expected_versions[model_name]:
        raise ValueError("Benchmark model name and architecture version do not match.")
    training_architecture = training.get("architecture")
    if training_architecture is not None and training_architecture != model_name:
        raise ValueError("Training metrics and benchmark model architectures do not match.")
    if model_name == "PULSEAstraSpatialReconstructionNet-x2" and declared_version != 5:
        raise ValueError("Astra v5 benchmark must declare model_architecture_version=5.")
    if model_name == "PULSEV6SpatialNet-x2":
        if declared_version != 6 or training.get("model_architecture_version") != 6:
            raise ValueError("PULSE V6 benchmark and training metrics must declare architecture version 6.")
        if training.get("train_sample_unit") != "LUCID_SOURCE_PHOTO":
            raise ValueError("PULSE V6 packaging requires audited LUCID_SOURCE_PHOTO training.")
    if metrics.get("inference_abi") != "PULSE_ANDROID_X2_TILE_64X64" or metrics.get("tile_size") != 64:
        raise ValueError("Benchmark must use the exact Android 64x64 tile inference ABI.")
    if metrics.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Benchmark report checkpoint hash does not match the exported checkpoint.")

    benchmark_provenance = metrics.get("dataset_provenance")
    if model_name == "PULSEV6SpatialNet-x2":
        allowed_benchmark_source = isinstance(benchmark_provenance, str) and "Phips/lucid" in benchmark_provenance
    else:
        allowed_benchmark_source = isinstance(benchmark_provenance, str) and "Phips/lucid-val-512" in benchmark_provenance
    if not allowed_benchmark_source or "CC0-1.0" not in benchmark_provenance:
        raise ValueError("Benchmark provenance must identify the CC0 LUCID held-out dataset.")

    training_source_type = validate_training_source_contract(training)

    audit_hash = training.get("dataset_audit_sha256")
    if not isinstance(audit_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", audit_hash):
        raise ValueError("A valid dataset audit SHA-256 is required.")

    train_unique = (
        training.get("train_source_images_used")
        if training.get("train_sample_unit") in ("SOURCE_IMAGE_RANDOM_PATCH", "LUCID_SOURCE_PHOTO")
        else training.get("train_images_audited")
    )
    train_corpus_images = training.get("train_images_audited")
    train_files = training.get("train_images_used")
    train_tiles = training.get(
        "train_index_tiles_used",
        train_unique if training.get("train_sample_unit") == "LUCID_SOURCE_PHOTO" else train_files,
    )
    epochs = training.get("epochs")
    validation_unique = training.get("validation_images_audited")
    if (
        not isinstance(train_unique, int)
        or not isinstance(train_corpus_images, int)
        or not isinstance(train_files, int)
        or not isinstance(train_tiles, int)
        or not isinstance(epochs, int)
        or not isinstance(validation_unique, int)
        or train_unique < 0
        or train_corpus_images < train_unique
        or train_files < 0
        or train_tiles < 0
        or train_tiles > train_files
        or train_unique > train_tiles
        or epochs < 0
        or validation_unique < 0
    ):
        raise ValueError("Audited sample counts or epoch count are invalid.")
    if train_unique > train_files:
        raise ValueError("Unique source photos and indexed tiles must fit within the recorded training draws.")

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
    db_gain_analysis = analyze_psnr_gain(pulse, baseline)

    result = {
        "images": images,
        "gain_db": gain,
        "db_gain_analysis": db_gain_analysis,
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
        "train_source_images": train_unique if training_source_type in ("streaming", "lucid_source_photo") else None,
        "train_corpus_images_audited": train_corpus_images,
        "train_files": train_files,
        "training_tiles": train_tiles,
        "minimum_train_tiles": MIN_TRAIN_TILES,
        "training_sample_unit": training.get("train_sample_unit"),
        "training_source_type": training_source_type,
        "epochs": epochs,
        "minimum_train_images": MIN_TRAIN_IMAGES,
        "minimum_train_epochs": 20,
        "minimum_gain_db": min_gain_db,
        "minimum_ssim_gain": min_ssim_gain,
        "dataset_audit_sha256": audit_hash,
        "inference_abi": metrics.get("inference_abi"),
        "tile_size": metrics.get("tile_size"),
    }

    if train_unique < MIN_TRAIN_IMAGES or train_tiles < MIN_TRAIN_TILES or epochs < 20:
        return {"status": "INSUFFICIENT_TRAINING_SCALE", **result}
    if images < min_images or validation_unique < min_images or images != validation_unique:
        return {"status": "INSUFFICIENT_VALIDATION_COVERAGE", **result}
    scene_quality_ok = (
        p10_image_gain >= MIN_P10_IMAGE_GAIN_DB
        and p10_image_ssim_gain >= MIN_P10_IMAGE_SSIM_GAIN
        and regression_fraction <= MAX_SIGNIFICANT_PSNR_REGRESSION_FRACTION
    )
    if not scene_quality_ok:
        status = "SCENE_QUALITY_REGRESSION"
    elif gain < min_gain_db or ssim_gain < min_ssim_gain:
        status = "BELOW_BICUBIC"
    elif pulse < MIN_ABSOLUTE_PSNR_DB:
        status = "BELOW_TARGET_PSNR"
    else:
        status = "PASS"
    return {"status": status, **result}
