"""Evidence-gated PULSE DLSS V6 Astra ONNX exporter for the Android x2 ABI.

This exporter never signs a model. It writes model.onnx and manifest.json only
after the checkpoint, source-photo audit, same-scene V5 comparison and LPIPS
comparison pass. A separate owner-controlled signing step is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from pulse_v6_spatial_model import PULSEV6SpatialNet

ARCHITECTURE = "PULSEV6SpatialNet-x2"
ARCHITECTURE_VERSION = 6
INFERENCE_ABI = "PULSE_ANDROID_X2_TILE_64X64"
INPUT_NAME = "lr_rgb"
OUTPUT_NAME = "sr_rgb"
ALLOWED_LICENSES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PUBLIC-DOMAIN", "OWNED"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_int(value: Any, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}.")
    return value


def _require_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest.")
    return value


def _approved_license_counts(value: Any, expected_count: int, label: str) -> dict[str, int]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{label} must contain an audited licence summary.")
    counts: dict[str, int] = {}
    for key, raw_count in value.items():
        if key not in ALLOWED_LICENSES:
            raise ValueError(f"{label} contains an unapproved licence: {key!r}.")
        counts[key] = _require_int(raw_count, f"{label}[{key}]", 1)
    if sum(counts.values()) != expected_count:
        raise ValueError(f"{label} counts do not match the audited source-photo count.")
    return counts


def validate_v6_export_evidence(
    training: dict[str, Any],
    audit: dict[str, Any],
    source_manifest: dict[str, Any],
    v6_benchmark: dict[str, Any],
    v5_v6_comparison: dict[str, Any],
    lpips_comparison: dict[str, Any],
    checkpoint_sha256: str,
    source_manifest_sha256: str,
    training_metrics_file_sha256: str,
) -> dict[str, Any]:
    """Validate all evidence needed to write a production-eligible V6 manifest.

    Synthetic unit-test fixtures exercise this contract only. Real packaging
    must use the completed training and paired benchmark artifacts.
    """
    if training.get("architecture") != ARCHITECTURE or training.get("model_architecture_version") != 6:
        raise ValueError("Training metrics do not describe PULSE V6 spatial architecture version 6.")
    if training.get("warm_started") is not True:
        raise ValueError("V6 package requires an explicitly recorded warm-started training checkpoint.")
    if not isinstance(training.get("dataset_provenance"), str) or len(training["dataset_provenance"].strip()) < 12:
        raise ValueError("Training dataset provenance is missing.")

    checkpoint_sha256 = _require_sha(checkpoint_sha256, "checkpoint SHA-256")
    training_metrics_file_sha256 = _require_sha(training_metrics_file_sha256, "training metrics file SHA-256")
    if training.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Training metrics checkpoint hash does not match the selected checkpoint.")

    audit_sha = _require_sha(training.get("dataset_audit_sha256"), "training dataset audit SHA-256")
    if canonical_json_sha256(audit) != audit_sha:
        raise ValueError("Dataset audit fingerprint does not match training metrics.")
    source_audit = audit.get("lucid_source_split")
    if not isinstance(source_audit, dict):
        raise ValueError("Dataset audit is missing the LUCID historical-union source-photo evidence.")
    if source_audit.get("dataset_id") != "PULSE-HISTORICAL-LUCID-PLUS-HC512":
        raise ValueError("Dataset audit identifies an unexpected V6 training corpus.")
    if source_audit.get("train_source_overlap") != 0:
        raise ValueError("Dataset audit reports train/validation source-photo leakage.")
    if audit.get("exact_content_overlap") != 0:
        raise ValueError("Dataset audit reports exact decoded-image overlap.")
    if source_audit.get("validation_source_overlap") != 0:
        raise ValueError("Dataset audit reports validation source-photo overlap.")

    train_images = _require_int(audit.get("train_images"), "audited training image count", 1_000)
    validation_images = _require_int(audit.get("validation_images"), "audited validation image count", 512)
    train_source_photos = _require_int(source_audit.get("train_source_photos"), "audited train source photos", 1_000)
    validation_source_photos = _require_int(source_audit.get("validation_source_photos"), "audited validation source photos", 512)
    if train_images != train_source_photos or validation_images != validation_source_photos:
        raise ValueError("Audited unique decoded image count differs from source-photo count.")
    if training.get("train_images_audited") != train_images or training.get("train_images_used") != train_images:
        raise ValueError("Training metrics do not match the audited source-photo training count.")
    if training.get("validation_images_audited") != validation_images or training.get("validation_images_used") != validation_images:
        raise ValueError("Training metrics do not match the audited independent validation count.")
    epochs = _require_int(training.get("epochs"), "completed training epochs", 20)
    if training.get("epochs_planned") != epochs:
        raise ValueError("Training must finish its full epoch budget before export.")

    manifest_sha = _require_sha(source_audit.get("manifest_sha256"), "source split manifest SHA-256")
    if _require_sha(source_manifest_sha256, "source manifest file SHA-256") != manifest_sha:
        raise ValueError("Source manifest file bytes do not match the dataset audit fingerprint.")
    if source_manifest.get("format") != "pulse.v6.historical-photo-union.v2":
        raise ValueError("Source manifest has an unsupported V6 format.")
    if source_manifest.get("dataset_id") != "PULSE-HISTORICAL-LUCID-PLUS-HC512":
        raise ValueError("Source manifest identifies an unexpected V6 dataset.")
    if source_manifest.get("train_source_overlap") != 0 or source_manifest.get("validation_source_overlap") != 0:
        raise ValueError("Source manifest does not prove split isolation.")
    if source_manifest.get("train_images") != train_images or source_manifest.get("validation_scenes") != validation_images:
        raise ValueError("Source manifest counts do not match the dataset audit.")

    historical = source_manifest.get("historical_training")
    new_training = source_manifest.get("new_training")
    if not isinstance(historical, dict) or not isinstance(new_training, dict):
        raise ValueError("Source manifest is missing historical or new HC512 licence records.")
    if str(historical.get("license", "")).lower() != "cc0-1.0":
        raise ValueError("Historical source-photo corpus is not declared CC0-1.0.")
    if str(new_training.get("license", "")).lower() != "cc0-1.0":
        raise ValueError("New HC512 source-photo corpus is not declared CC0-1.0.")
    if str(source_manifest.get("license", "")).lower() != "cc0-1.0":
        raise ValueError("The unified V6 source-photo dataset is not declared CC0-1.0.")
    if historical.get("unique_source_photos_after_deduplication") != source_audit.get("historical_source_photos"):
        raise ValueError("Historical unique source-photo counts do not match the source audit.")
    if new_training.get("source_photos") != source_audit.get("new_source_photos"):
        raise ValueError("New HC512 source-photo count does not match the source audit.")
    previous = source_manifest.get("previous_v6_training")
    if not isinstance(previous, dict) or previous.get("all_previous_v6_sources_restored") is not True:
        raise ValueError("The previous V6 training sources were not fully restored.")

    train_licenses = {"CC0-1.0": train_images}
    validation_licenses = {"CC0-1.0": validation_images}

    # The V6 benchmark is a frozen independent held-out set and must use the
    # exact Android tile ABI; no training validation metric is accepted here.
    if v6_benchmark.get("model") != ARCHITECTURE or v6_benchmark.get("model_architecture_version") != 6:
        raise ValueError("V6 benchmark report identifies the wrong architecture.")
    if v6_benchmark.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("V6 benchmark checkpoint hash does not match the exported checkpoint.")
    if v6_benchmark.get("training_metrics_sha256") != training_metrics_file_sha256:
        raise ValueError("V6 benchmark training-metrics file hash does not match the supplied training metrics.")
    if v6_benchmark.get("training_dataset_audit_sha256") != audit_sha:
        raise ValueError("V6 benchmark dataset audit fingerprint does not match training.")
    if v6_benchmark.get("inference_abi") != INFERENCE_ABI or v6_benchmark.get("tile_size") != 64:
        raise ValueError("V6 benchmark did not use the Android 64x64 tile ABI.")
    benchmark_pairs_sha = _require_sha(v6_benchmark.get("benchmark_pairs_sha256"), "benchmark pair fingerprint")
    benchmark_images = _require_int(v6_benchmark.get("images_evaluated"), "independent benchmark scenes", 512)
    if benchmark_images != validation_images:
        raise ValueError("V6 benchmark scene count must match the independent held-out source-photo count.")
    if v6_benchmark.get("dataset_provenance") != training.get("dataset_provenance"):
        raise ValueError("V6 benchmark provenance does not match training provenance.")
    psnr = float(v6_benchmark.get("pulse_global_psnr_db", float("nan")))
    bicubic_psnr = float(v6_benchmark.get("bicubic_global_psnr_db", float("nan")))
    ssim = float(v6_benchmark.get("pulse_mean_ssim", float("nan")))
    bicubic_ssim = float(v6_benchmark.get("bicubic_mean_ssim", float("nan")))
    if not all(math.isfinite(x) for x in (psnr, bicubic_psnr, ssim, bicubic_ssim)):
        raise ValueError("V6 benchmark contains non-finite PSNR/SSIM values.")
    if psnr < 35.0 or psnr - bicubic_psnr < 0.05 or ssim < bicubic_ssim:
        raise ValueError("V6 failed the absolute or bicubic-relative spatial quality gate.")

    if v5_v6_comparison.get("benchmark_pairs_sha256") != benchmark_pairs_sha:
        raise ValueError("V5 and V6 paired comparison does not use the V6 benchmark scenes.")
    if v5_v6_comparison.get("images_evaluated") != 512:
        raise ValueError("V5/V6 comparison must cover exactly 512 independent scenes.")
    v5 = v5_v6_comparison.get("v5")
    v6 = v5_v6_comparison.get("v6")
    delta = v5_v6_comparison.get("delta")
    if not isinstance(v5, dict) or not isinstance(v6, dict) or not isinstance(delta, dict):
        raise ValueError("V5/V6 comparison is missing checkpoint or delta evidence.")
    if v5_v6_comparison.get("v6_beats_v5_on_both_global_metrics") is not True:
        raise ValueError("V5/V6 paired comparison did not pass its global PSNR/SSIM quality check.")
    v5_checkpoint_sha = _require_sha(v5.get("checkpoint_sha256"), "V5 checkpoint SHA-256")
    if v5_checkpoint_sha == checkpoint_sha256:
        raise ValueError("V5 and V6 checkpoint hashes must be distinct.")
    if v6.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("V5/V6 report does not identify this exported V6 checkpoint.")
    psnr_delta_vs_v5 = float(delta.get("psnr_db", float("nan")))
    ssim_delta_vs_v5 = float(delta.get("ssim", float("nan")))
    v5_psnr = float(v5.get("psnr_db", float("nan")))
    v6_psnr = float(v6.get("psnr_db", float("nan")))
    v5_ssim = float(v5.get("mean_ssim", float("nan")))
    v6_ssim = float(v6.get("mean_ssim", float("nan")))
    if not all(math.isfinite(x) for x in (psnr_delta_vs_v5, ssim_delta_vs_v5, v5_psnr, v6_psnr, v5_ssim, v6_ssim)):
        raise ValueError("V5/V6 comparison contains non-finite quality metrics.")
    if abs((v6_psnr - v5_psnr) - psnr_delta_vs_v5) > 1e-5 or abs((v6_ssim - v5_ssim) - ssim_delta_vs_v5) > 1e-5:
        raise ValueError("V5/V6 comparison deltas do not match its reported model metrics.")
    if psnr_delta_vs_v5 < 0.05:
        raise ValueError("V6 did not beat V5 by at least 0.05 dB PSNR on the same scenes.")
    if ssim_delta_vs_v5 < 0.0:
        raise ValueError("V6 regressed in SSIM versus V5.")

    # LPIPS is separate because a missing perceptual report must not be silently
    # treated as zero regression. It must carry exact model and dataset hashes.
    if lpips_comparison.get("benchmark_pairs_sha256") != benchmark_pairs_sha:
        raise ValueError("LPIPS comparison does not use the same independent scene pairs.")
    if lpips_comparison.get("images_evaluated") != 512:
        raise ValueError("LPIPS comparison must cover exactly 512 independent scenes.")
    if lpips_comparison.get("v5_checkpoint_sha256") != v5_checkpoint_sha:
        raise ValueError("LPIPS report V5 checkpoint hash does not match the paired PSNR/SSIM report.")
    if lpips_comparison.get("v6_checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("LPIPS report V6 checkpoint hash does not match the exported checkpoint.")
    try:
        v5_lpips = float(lpips_comparison.get("v5_mean_lpips", float("nan")))
        v6_lpips = float(lpips_comparison.get("v6_mean_lpips", float("nan")))
        lpips_delta = float(lpips_comparison.get("delta", float("nan")))
    except (TypeError, ValueError) as error:
        raise ValueError("LPIPS comparison contains missing or non-numeric values.") from error
    if not all(math.isfinite(x) for x in (v5_lpips, v6_lpips, lpips_delta)):
        raise ValueError("LPIPS comparison contains missing or non-finite values.")
    if abs((v6_lpips - v5_lpips) - lpips_delta) > 1e-6 or lpips_delta > 0.0:
        raise ValueError("V6 LPIPS regressed or the reported delta is inconsistent.")

    return {
        "train_images": train_images,
        "validation_images": validation_images,
        "training_epochs": epochs,
        "training_audit_sha256": audit_sha,
        "source_manifest_sha256": manifest_sha,
        "benchmark_images": benchmark_images,
        "benchmark_pairs_sha256": benchmark_pairs_sha,
        "v5_checkpoint_sha256": v5_checkpoint_sha,
        "v6_checkpoint_sha256": checkpoint_sha256,
        "v6_psnr_db": psnr,
        "v6_bicubic_psnr_db": bicubic_psnr,
        "v6_bicubic_gain_db": psnr - bicubic_psnr,
        "v6_ssim": ssim,
        "v6_bicubic_ssim": bicubic_ssim,
        "v6_bicubic_ssim_gain": ssim - bicubic_ssim,
        "v5_psnr_delta_db": float(delta["psnr_db"]),
        "v5_ssim_delta": float(delta["ssim"]),
        "v5_lpips_delta": lpips_delta,
        "v5_mean_lpips": v5_lpips,
        "benchmark_dataset_provenance": str(v6_benchmark["dataset_provenance"]),
        "v6_mean_lpips": v6_lpips,
        "training_licenses": train_licenses,
        "validation_licenses": validation_licenses,
    }


def export_onnx(
    checkpoint_path: Path,
    architecture_config: dict[str, int],
    output_dir: Path,
) -> tuple[Path, float]:
    """Export a fixed 64x64 tile and verify PyTorch/ONNX Runtime CPU parity."""
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    model = PULSEV6SpatialNet(**architecture_config).cpu().eval()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    example = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.onnx"
    torch.onnx.export(
        model,
        example,
        str(model_path),
        opset_version=17,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        do_constant_folding=True,
        export_params=True,
    )
    graph = onnx.load(str(model_path))
    onnx.checker.check_model(graph)
    inputs = [item.name for item in graph.graph.input]
    outputs = [item.name for item in graph.graph.output]
    if inputs != [INPUT_NAME] or outputs != [OUTPUT_NAME]:
        raise RuntimeError(f"Unexpected ONNX ABI names: inputs={inputs}, outputs={outputs}")
    with torch.inference_mode():
        reference = model(example).cpu().numpy()
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    actual = session.run([OUTPUT_NAME], {INPUT_NAME: example.numpy()})[0]
    max_error = float(np.max(np.abs(reference - actual)))
    if not np.isfinite(actual).all() or actual.shape != (1, 3, 128, 128) or max_error > 1e-4:
        raise RuntimeError(
            f"V6 ONNX parity failed: output_shape={actual.shape}, max_abs_error={max_error:.8f}."
        )
    return model_path, max_error


def build_manifest(
    version: str,
    model_path: Path,
    training: dict[str, Any],
    quality: dict[str, Any],
    onnx_parity_error: float,
) -> dict[str, Any]:
    model_config = training.get("architecture_config")
    if not isinstance(model_config, dict):
        raise ValueError("V6 training metrics are missing architecture_config.")
    return {
        "abiVersion": 1,
        "modelId": "pulse.reconstruction.mobile",
        "version": version,
        "modelArchitecture": ARCHITECTURE,
        "modelArchitectureVersion": ARCHITECTURE_VERSION,
        "fileName": "model.onnx",
        "modelBytes": Path(model_path).stat().st_size,
        "maxTensorBytes": 3 * 128 * 128 * 4,
        "inputWidth": 64,
        "inputHeight": 64,
        "inputChannels": 3,
        "outputWidth": 128,
        "outputHeight": 128,
        "precision": "fp32",
        "scaleFactor": 2,
        "sha256": sha256_file(Path(model_path)),
        "datasetProvenance": training["dataset_provenance"],
        "trainingImagesUsed": quality["train_images"],
        "trainingFilesUsed": training["train_images_used"],
        "trainingSampleUnit": "SOURCE_PHOTO",
        "trainingDataLicenseAudit": quality["training_licenses"],
        "validationDataLicenseAudit": quality["validation_licenses"],
        "trainingSourceSplitVerified": True,
        "trainingCorpusFingerprint": quality["source_manifest_sha256"],
        "trainingIndexedTilesUsed": quality["train_images"],
        "trainingOriginalSourceGroupsUsed": quality["train_images"],
        "validationImagesUsed": quality["validation_images"],
        "datasetAuditSha256": quality["training_audit_sha256"],
        "trainingEpochs": quality["training_epochs"],
        "validationPsnrDb": training["best_validation_psnr_db"],
        "validationMetricType": "INDEPENDENT_512_SCENE_HELDOUT",
        "benchmarkDataset": quality["benchmark_dataset_provenance"],
        "benchmarkInferenceAbi": INFERENCE_ABI,
        "benchmarkTileSize": 64,
        "benchmarkImages": quality["benchmark_images"],
        "benchmarkPulsePsnrDb": quality["v6_psnr_db"],
        "benchmarkBicubicPsnrDb": quality["v6_bicubic_psnr_db"],
        "benchmarkGainDb": quality["v6_bicubic_gain_db"],
        "benchmarkPulseSsim": quality["v6_ssim"],
        "benchmarkBicubicSsim": quality["v6_bicubic_ssim"],
        "benchmarkSsimGain": quality["v6_bicubic_ssim_gain"],
        "benchmarkLpipsDelta": quality["v6_mean_lpips"] - quality["v5_mean_lpips"],
        "benchmarkV5PsnrDeltaDb": quality["v5_psnr_delta_db"],
        "benchmarkV5SsimDelta": quality["v5_ssim_delta"],
        "benchmarkV5LpipsDelta": quality["v5_lpips_delta"],
        "qualityGate": "PASS",
        "onnxOpset": 17,
        "onnxRuntimeParityMaxAbsError": float(onnx_parity_error),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--v6-benchmark", type=Path, required=True)
    parser.add_argument("--v5-v6-comparison", type=Path, required=True)
    parser.add_argument("--lpips-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", default="6.0.0")
    args = parser.parse_args()
    if not SEMVER_RE.fullmatch(args.version):
        parser.error("--version must use MAJOR.MINOR.PATCH.")
    required_files = (
        args.checkpoint, args.training_metrics, args.dataset_audit, args.source_manifest,
        args.v6_benchmark, args.v5_v6_comparison, args.lpips_comparison,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        parser.error("Required V6 export evidence files are missing: " + ", ".join(missing))

    checkpoint_hash = sha256_file(args.checkpoint)
    training = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    audit = json.loads(args.dataset_audit.read_text(encoding="utf-8"))
    source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    v6_benchmark = json.loads(args.v6_benchmark.read_text(encoding="utf-8"))
    comparison = json.loads(args.v5_v6_comparison.read_text(encoding="utf-8"))
    lpips = json.loads(args.lpips_comparison.read_text(encoding="utf-8"))
    values = (training, audit, source_manifest, v6_benchmark, comparison, lpips)
    if not all(isinstance(item, dict) for item in values):
        parser.error("All V6 export evidence inputs must be JSON objects.")

    quality = validate_v6_export_evidence(
        training, audit, source_manifest, v6_benchmark, comparison, lpips,
        checkpoint_hash, sha256_file(args.source_manifest), sha256_file(args.training_metrics),
    )
    config = training.get("architecture_config")
    if not isinstance(config, dict):
        parser.error("Missing V6 architecture_config.")
    model_path, parity_error = export_onnx(args.checkpoint, config, args.output)
    manifest = build_manifest(args.version, model_path, training, quality, parity_error)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "model_path": str(model_path),
        "manifest_path": str(args.output / "manifest.json"),
        "architecture": ARCHITECTURE,
        "version": args.version,
        "model_sha256": manifest["sha256"],
        "onnx_runtime_parity_max_abs_error": parity_error,
        "quality_gate": manifest["qualityGate"],
        "independent_scenes": quality["benchmark_images"],
        "psnr_db": quality["v6_psnr_db"],
        "delta_vs_v5_db": quality["v5_psnr_delta_db"],
        "ssim_delta_vs_v5": quality["v5_ssim_delta"],
        "lpips_delta_vs_v5": quality["v5_lpips_delta"],
        "signing": "NOT SIGNED: requires owner-controlled signing key and pinned public-key digest",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
