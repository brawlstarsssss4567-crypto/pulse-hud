#!/usr/bin/env python3
"""Export a quality-gated PULSE v4/v5/v6 spatial x2 checkpoint to Android ONNX."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from export_model_support import build_export_model
from quality_gate import ALLOWED_STREAMING_LICENSES, assess_quality_gate


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_audited_training(training: dict[str, Any], audit: dict[str, Any], parser: argparse.ArgumentParser) -> bool:
    lucid = audit.get("lucid_ingestion", {})
    streaming_contract = audit.get("streaming_index_schema") == 2

    if training.get("train_sample_unit") == "LUCID_SOURCE_PHOTO":
        split = audit.get("lucid_source_split", {})
        train_count = split.get("train_source_photos")
        validation_count = split.get("validation_source_photos")
        manifest_hash = split.get("manifest_sha256")
        if (
            split.get("license") != "cc0-1.0"
            or split.get("train_source_overlap") != 0
            or not isinstance(train_count, int)
            or not isinstance(validation_count, int)
            or not isinstance(manifest_hash, str)
            or training.get("source_group_split_verified") is not True
            or training.get("source_group_split_manifest_sha256") != manifest_hash
        ):
            parser.error("V6 source-photo audit is not CC0 and source-disjoint.")
        if (
            training.get("train_source_images_used") != train_count
            or training.get("train_index_tiles_used") != train_count
            or training.get("train_images_used") != train_count
            or training.get("train_images_audited") != audit.get("train_images")
            or audit.get("train_images") != train_count
            or training.get("validation_images_audited") != audit.get("validation_images")
            or audit.get("validation_images") != validation_count
            or training.get("validation_images_used") != validation_count
        ):
            parser.error("V6 source-photo training counts do not match the audited source-split manifest.")
        expected_train_licenses = {"CC0-1.0": train_count}
        expected_validation_licenses = {"CC0-1.0": validation_count}
        if (
            training.get("train_license_counts") != expected_train_licenses
            or training.get("validation_license_counts") != expected_validation_licenses
        ):
            parser.error("V6 source-photo license counts do not match the audited CC0 corpus.")
        return False

    if streaming_contract:
        if training.get("train_sample_unit") != "SOURCE_IMAGE_RANDOM_PATCH":
            parser.error("SQLite corpus training requires SOURCE_IMAGE_RANDOM_PATCH sample metadata.")
        if (
            training.get("streaming_index_schema") != 2
            or training.get("index_fingerprint") != audit.get("index_fingerprint")
        ):
            parser.error("Streaming index fingerprint/schema does not match the dataset audit.")
        if audit.get("source_group_split_verified") is not True or audit.get("source_group_overlap") != 0:
            parser.error("Streaming source groups are not verified as split-exclusive.")
        for label in ("train_license_counts", "validation_license_counts"):
            counts = audit.get(label)
            if (
                not isinstance(counts, dict)
                or not counts
                or not set(counts).issubset(ALLOWED_STREAMING_LICENSES)
            ):
                parser.error(f"Streaming {label} is missing or contains an unapproved license.")
            recorded_counts = training.get(label)
            if label == "train_license_counts" and recorded_counts != counts:
                parser.error("Training license summary does not match the audited SQLite corpus.")
            if recorded_counts is not None and recorded_counts != counts:
                parser.error(f"Training {label} does not match the audited SQLite corpus.")
        if training.get("source_group_split_verified") is not True:
            parser.error("Training metrics do not confirm source-group split verification.")

        source_images_used = training.get("train_source_images_used")
        indexed_tiles_used = training.get("train_index_tiles_used")
        training_draws = training.get("train_images_used")
        patches_per_image = training.get("patches_per_image")
        audited_source_groups = audit.get("train_source_groups")
        if (
            not isinstance(source_images_used, int)
            or source_images_used < 1
            or not isinstance(indexed_tiles_used, int)
            or indexed_tiles_used < 1
            or not isinstance(training_draws, int)
            or training_draws < 1
            or not isinstance(patches_per_image, int)
            or patches_per_image < 1
            or not isinstance(audited_source_groups, int)
            or audited_source_groups < source_images_used
            or training_draws != indexed_tiles_used * patches_per_image
            or source_images_used > indexed_tiles_used
        ):
            parser.error("Streaming original-source, indexed-tile and virtual-crop counts are inconsistent.")
        if indexed_tiles_used > audit.get("train_images", 0):
            parser.error("Training used more indexed tiles than the audited SQLite corpus contains.")
        if indexed_tiles_used < 1_000_000:
            parser.error("Streaming package requires at least one million indexed training tiles.")
        if audit.get("validation_images") != training.get("validation_images_audited"):
            parser.error("Unique audited validation count does not match training metrics.")
        if training.get("validation_images_used", 0) > audit.get("validation_images", 0):
            parser.error("Validation loader used more images than the audited SQLite corpus contains.")
    else:
        if training.get("train_sample_unit") != "LUCID_TILE":
            parser.error("PULSE Android package requires audited LUCID_TILE or verified SQLite source-image training.")
        if lucid.get("train_sample_unit") != "LUCID_TILE" or lucid.get("train_license") != "cc0-1.0":
            parser.error("Audited training samples are not licensed LUCID tiles.")
        if (
            lucid.get("validation_license") != "cc0-1.0"
            or lucid.get("upstream_source_disjoint_status") != "UPSTREAM_DATASET_CARD_ASSERTION"
            or lucid.get("source_disjoint_independently_verified") is not False
        ):
            parser.error("LUCID validation provenance does not match the reviewed audit contract.")
        if audit.get("lucid_ingestion", {}).get("train_samples") != training.get("train_images_used"):
            parser.error("Training file count does not match the LUCID ingestion manifest.")
        if audit.get("validation_images") != training.get("validation_images_audited"):
            parser.error("Unique audited validation count does not match training metrics.")
        if audit.get("lucid_ingestion", {}).get("validation_samples") != training.get("validation_images_used"):
            parser.error("Validation file count does not match the LUCID ingestion manifest.")

    if audit.get("train_images") != training.get("train_images_audited"):
        parser.error("Unique audited train source count does not match training metrics.")
    return streaming_contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/training_metrics.json"))
    parser.add_argument("--benchmark-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("../models"))
    parser.add_argument("--version", default="1.0.0")
    args = parser.parse_args()

    if not args.checkpoint.is_file() or not args.metrics.is_file() or not args.benchmark_metrics.is_file():
        parser.error("Checkpoint, training metrics and independent benchmark metrics must exist.")
    if not re.fullmatch(r"\d+\.\d+\.\d+", args.version):
        parser.error("version must use MAJOR.MINOR.PATCH.")

    training = json.loads(args.metrics.read_text(encoding="utf-8"))
    benchmark = json.loads(args.benchmark_metrics.read_text(encoding="utf-8"))
    if not isinstance(training, dict) or not isinstance(benchmark, dict):
        parser.error("Training and benchmark reports must be JSON objects.")

    try:
        model, architecture_name, architecture_version = build_export_model(training)
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    provenance = str(training.get("dataset_provenance", "")).strip()
    if len(provenance) < 12:
        parser.error("Training metadata must include documented dataset provenance.")
    audit_name = training.get("dataset_audit")
    if audit_name != "dataset_audit.json":
        parser.error("Training metadata references an unexpected dataset audit path.")
    audit_path = args.metrics.parent / audit_name
    if not audit_path.is_file():
        parser.error("The dataset audit report is missing.")
    audit_hash = sha256_file(audit_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if architecture_name == "PULSEV6SpatialNet-x2":
        canonical_audit_hash = hashlib.sha256(
            json.dumps(audit, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if (
            audit_hash != training.get("dataset_audit_file_sha256")
            or canonical_audit_hash != training.get("dataset_audit_sha256")
        ):
            parser.error("V6 canonical dataset audit or raw audit file SHA-256 mismatch.")
    elif audit_hash != training.get("dataset_audit_sha256"):
        parser.error("Dataset audit report hash mismatch.")
    if not isinstance(audit, dict):
        parser.error("Dataset audit report must be a JSON object.")
    streaming_contract = validate_audited_training(training, audit, parser)

    checkpoint_hash = sha256_file(args.checkpoint)
    try:
        gate = assess_quality_gate(benchmark, checkpoint_hash, training)
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    example = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    model_path = args.output / "model.onnx"
    torch.onnx.export(
        model,
        example,
        str(model_path),
        opset_version=17,
        input_names=["lr_rgb"],
        output_names=["sr_rgb"],
        do_constant_folding=True,
    )
    graph = onnx.load(str(model_path))
    onnx.checker.check_model(graph)
    with torch.inference_mode():
        reference = model(example).cpu().numpy()
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    actual = session.run(["sr_rgb"], {"lr_rgb": example.numpy()})[0]
    max_error = float(np.max(np.abs(reference - actual)))
    if not np.isfinite(actual).all() or max_error > 1e-4:
        raise RuntimeError(f"ONNX parity check failed (max abs error {max_error:.8f}).")

    manifest = {
        "abiVersion": 1,
        "modelId": "pulse.reconstruction.mobile",
        "version": args.version,
        "modelArchitecture": architecture_name,
        "modelArchitectureVersion": architecture_version,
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
        "trainingImagesUsed": gate["train_images"],
        "trainingFilesUsed": training["train_images_used"],
        "trainingSampleUnit": training["train_sample_unit"],
        "trainingDataLicenseAudit": training.get("train_license_counts", {}),
        "validationDataLicenseAudit": audit.get("validation_license_counts", training.get("validation_license_counts", {})),
        "trainingSourceSplitVerified": training.get("source_group_split_verified", False),
        "trainingCorpusFingerprint": training.get(
            "source_group_split_manifest_sha256", training.get("index_fingerprint", "")
        ),
        "trainingIndexedTilesUsed": training.get("train_index_tiles_used", training.get("train_images_used", 0)),
        "trainingOriginalSourceGroupsUsed": training.get("train_source_images_used"),
        "sourceGroupSplitManifestSha256": training.get("source_group_split_manifest_sha256", ""),
        "datasetAuditFileSha256": training.get("dataset_audit_file_sha256", ""),
        "corpusOriginalSourceImages": training.get("corpus_original_source_images"),
        "targetOriginalSourceImages": training.get("target_original_source_images") if streaming_contract else None,
        "trainingVirtualCropsPerTile": training.get("patches_per_image", 1),
        "datasetAuditSha256": training["dataset_audit_sha256"],
        "trainingEpochs": training["epochs"],
        "validationPsnrDb": training["best_validation_psnr_db"],
        "validationMetricType": "SYNTHETIC_BICUBIC_PATCH_VALIDATION",
        "benchmarkDataset": benchmark.get("dataset_provenance", ""),
        "benchmarkInferenceAbi": benchmark.get("inference_abi", ""),
        "benchmarkTileSize": benchmark.get("tile_size", 0),
        "benchmarkImages": gate["images"],
        "benchmarkPulsePsnrDb": benchmark.get("pulse_global_psnr_db"),
        "benchmarkBicubicPsnrDb": benchmark.get("bicubic_global_psnr_db"),
        "benchmarkGainDb": gate["gain_db"],
        "benchmarkPulseSsim": benchmark.get("pulse_mean_ssim"),
        "benchmarkBicubicSsim": benchmark.get("bicubic_mean_ssim"),
        "benchmarkSsimGain": gate["ssim_gain"],
        "benchmarkP10ImageGainDb": gate["p10_image_gain_db"],
        "benchmarkP10ImageSsimGain": gate["p10_image_ssim_gain"],
        "benchmarkPsnrRegressionFraction": gate["psnr_regression_fraction"],
        "qualityGate": gate["status"],
        "qualityGateMinimumGainDb": gate["minimum_gain_db"],
        "qualityGateMinimumSsimGain": gate["minimum_ssim_gain"],
        "qualityGateMinimumP10ImageGainDb": gate["minimum_p10_image_gain_db"],
        "qualityGateMinimumP10ImageSsimGain": gate["minimum_p10_image_ssim_gain"],
        "qualityGateMaximumSignificantPsnrRegressionFraction": gate["maximum_significant_psnr_regression_fraction"],
        "qualityGateMinimumTrainImages": gate["minimum_train_images"],
        "qualityGateMinimumTrainEpochs": gate["minimum_train_epochs"],
        "onnxOpset": 17,
        "onnxRuntimeParityMaxAbsError": max_error,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"ONNX model: {model_path} ({manifest['modelBytes']} bytes)")
    print(f"Architecture: {architecture_name} v{architecture_version}")
    print(f"SHA-256: {manifest['sha256']} | parity max error: {max_error:.8f}")
    print(
        f"Independent benchmark: {gate['status']} | "
        f"images={gate['images']} | gain={gate['gain_db']:.4f} dB"
    )
    if gate["status"] != "PASS":
        print("Model is not eligible for signing or Android packaging.")
    else:
        print("Benchmark gate passed; sign manifest.json before Android packaging.")


if __name__ == "__main__":
    main()
