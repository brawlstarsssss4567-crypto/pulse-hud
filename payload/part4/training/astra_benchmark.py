"""Controlled v4-v5 comparison for PULSE DLSS v5 Astra.

Quality and training throughput are deliberately reported as separate axes.
The 20x quality target means a 20-fold reduction in MSE (13.0103 dB PSNR
improvement on the same paired benchmark), not a 20x PSNR number.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from astra_spatial_model import ASTRA_SPATIAL_ARCHITECTURE_VERSION

TWENTY_X_MSE_REDUCTION = 20.0
TWENTY_X_PSNR_GAIN_DB = 10.0 * math.log10(TWENTY_X_MSE_REDUCTION)
RUNTIME_CONTROL_FIELDS = (
    "device",
    "torch_version",
    "amp_enabled",
    "amp_dtype",
    "effective_batch_size",
    "num_workers",
    "prefetch_factor",
    "gradient_checkpointing",
)


def _finite(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a finite number.") from error
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number.")
    return result


def _scene_names(report: dict[str, Any], label: str) -> list[str]:
    rows = report.get("per_image")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} benchmark must contain non-empty per_image results.")
    names: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} per_image rows must be objects.")
        name = row.get("image")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} benchmark has an invalid image name.")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError(f"{label} benchmark contains duplicate scene names.")
    return names


def _validate_quality_pair(v4: dict[str, Any], v5: dict[str, Any]) -> None:
    for label, report in (("v4", v4), ("v5", v5)):
        if not isinstance(report, dict):
            raise ValueError(f"{label} quality report must be a JSON object.")
        expected_model = (
            "PULSEReconstructionNet-x2"
            if label == "v4" else "PULSEAstraSpatialReconstructionNet-x2"
        )
        expected_version = 4 if label == "v4" else ASTRA_SPATIAL_ARCHITECTURE_VERSION
        if report.get("model") != expected_model or report.get("scale_factor") != 2:
            raise ValueError(f"{label} report is not for the expected PULSE x2 reconstruction model.")
        if report.get("model_architecture_version") != expected_version:
            raise ValueError(f"{label} report has an unexpected model architecture version.")
        if report.get("inference_abi") != "PULSE_ANDROID_X2_TILE_64X64" or report.get("tile_size") != 64:
            raise ValueError(f"{label} report does not use the fixed Android x2 inference ABI.")
        if not isinstance(report.get("checkpoint_sha256"), str) or len(report["checkpoint_sha256"]) != 64:
            raise ValueError(f"{label} report is missing a checkpoint SHA-256.")
        provenance = report.get("dataset_provenance")
        if not isinstance(provenance, str) or len(provenance.strip()) < 12:
            raise ValueError(f"{label} report is missing dataset provenance.")
        pair_hash = report.get("benchmark_pairs_sha256")
        if not isinstance(pair_hash, str) or len(pair_hash) != 64:
            raise ValueError(f"{label} report is missing the paired benchmark content SHA-256.")
        _finite(report.get("pulse_global_psnr_db"), f"{label}.pulse_global_psnr_db")
        _finite(report.get("pulse_mean_ssim"), f"{label}.pulse_mean_ssim")
        scenes = _scene_names(report, label)
        if report.get("images_evaluated") != len(scenes):
            raise ValueError(f"{label} image count does not match its per_image results.")

    if v4["dataset_provenance"] != v5["dataset_provenance"]:
        raise ValueError("v4 and v5 quality reports must use the exact same benchmark provenance.")
    if v4["benchmark_pairs_sha256"] != v5["benchmark_pairs_sha256"]:
        raise ValueError("v4 and v5 quality reports must use byte-identical ordered HR/LR benchmark pairs.")
    if v4["scale_factor"] != v5["scale_factor"] or v4["inference_abi"] != v5["inference_abi"]:
        raise ValueError("v4 and v5 quality reports must use the same scale factor and inference ABI.")
    if v4["images_evaluated"] != v5["images_evaluated"]:
        raise ValueError("v4 and v5 reports must evaluate the same number of scenes.")
    if _scene_names(v4, "v4") != _scene_names(v5, "v5"):
        raise ValueError("v4 and v5 reports must contain the same scenes in the same order.")


def _runtime_signature(metrics: dict[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        raise ValueError(f"{label} training metrics must be a JSON object.")
    signature: dict[str, Any] = {}
    for field in RUNTIME_CONTROL_FIELDS:
        if field not in metrics:
            raise ValueError(f"{label} training metrics are missing {field}.")
        signature[field] = metrics[field]
    audit = metrics.get("dataset_audit_sha256")
    if not isinstance(audit, str) or len(audit) != 64:
        raise ValueError(f"{label} training metrics are missing the dataset audit SHA-256.")
    signature["dataset_audit_sha256"] = audit
    for field in ("train_content_sha256", "validation_content_sha256"):
        content_hash = metrics.get(field)
        if not isinstance(content_hash, str) or len(content_hash) != 64:
            raise ValueError(f"{label} training metrics are missing {field}.")
        signature[field] = content_hash
    history = metrics.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"{label} training metrics need at least one completed epoch.")
    last = history[-1]
    if not isinstance(last, dict):
        raise ValueError(f"{label} last epoch metrics must be an object.")
    signature["training_samples_per_second"] = _finite(
        last.get("training_samples_per_second"), f"{label}.training_samples_per_second"
    )
    if signature["training_samples_per_second"] <= 0:
        raise ValueError(f"{label} training throughput must be positive.")
    return signature


def compare_v4_v5(
    v4_quality: dict[str, Any],
    v5_quality: dict[str, Any],
    v4_training: dict[str, Any],
    v5_training: dict[str, Any],
) -> dict[str, Any]:
    """Compare quality and speed under matched benchmark/runtime conditions."""
    _validate_quality_pair(v4_quality, v5_quality)
    v4_runtime = _runtime_signature(v4_training, "v4")
    v5_runtime = _runtime_signature(v5_training, "v5")

    v4_psnr = _finite(v4_quality["pulse_global_psnr_db"], "v4 PSNR")
    v5_psnr = _finite(v5_quality["pulse_global_psnr_db"], "v5 PSNR")
    v4_ssim = _finite(v4_quality["pulse_mean_ssim"], "v4 SSIM")
    v5_ssim = _finite(v5_quality["pulse_mean_ssim"], "v5 SSIM")
    if not (0.0 <= v4_ssim <= 1.0 and 0.0 <= v5_ssim <= 1.0):
        raise ValueError("Mean SSIM values must be in [0, 1].")

    psnr_gain_db = v5_psnr - v4_psnr
    mse_reduction_factor = math.pow(10.0, psnr_gain_db / 10.0)
    if not math.isfinite(mse_reduction_factor):
        raise ValueError("PSNR delta is too large for a stable MSE ratio.")
    quality_20x = mse_reduction_factor >= TWENTY_X_MSE_REDUCTION

    runtime_differences = [
        field for field in RUNTIME_CONTROL_FIELDS
        if v4_runtime[field] != v5_runtime[field]
    ]
    dataset_content_differences = [
        field for field in ("train_content_sha256", "validation_content_sha256")
        if v4_runtime[field] != v5_runtime[field]
    ]
    dataset_content_match = not dataset_content_differences
    runtime_comparable = not runtime_differences and dataset_content_match
    throughput_speedup = (
        v5_runtime["training_samples_per_second"]
        / v4_runtime["training_samples_per_second"]
    )
    speed_20x = runtime_comparable and throughput_speedup >= 20.0

    return {
        "schema_version": 1,
        "comparison": "PULSE_DLSS_V4_VS_V5_ASTRA",
        "quality": {
            "benchmark_provenance": v4_quality["dataset_provenance"],
            "inference_abi": v4_quality["inference_abi"],
            "images_evaluated": v4_quality["images_evaluated"],
            "v4_psnr_db": v4_psnr,
            "v5_psnr_db": v5_psnr,
            "psnr_gain_db": psnr_gain_db,
            "mse_reduction_factor": mse_reduction_factor,
            "v4_mean_ssim": v4_ssim,
            "v5_mean_ssim": v5_ssim,
            "ssim_gain": v5_ssim - v4_ssim,
            "twenty_x_mse_reduction_target": TWENTY_X_MSE_REDUCTION,
            "twenty_x_psnr_gain_equivalent_db": TWENTY_X_PSNR_GAIN_DB,
            "twenty_x_quality_target_reached": quality_20x,
        },
        "training_performance": {
            "v4_samples_per_second": v4_runtime["training_samples_per_second"],
            "v5_samples_per_second": v5_runtime["training_samples_per_second"],
            "throughput_speedup": throughput_speedup,
            "runtime_comparable": runtime_comparable,
            "runtime_control_differences": runtime_differences,
            "dataset_content_match": dataset_content_match,
            "dataset_content_differences": dataset_content_differences,
            "v4_dataset_audit_sha256": v4_runtime["dataset_audit_sha256"],
            "v5_dataset_audit_sha256": v5_runtime["dataset_audit_sha256"],
            "twenty_x_throughput_target_reached": speed_20x,
        },
        "overall_twenty_x_claim_verified": quality_20x or speed_20x,
        "claim_note": (
            "Quality and throughput are separate axes. A 20x claim is verified "
            "only for the corresponding axis under the stated matching conditions."
        ),
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON report {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON report {path} must contain an object.")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-quality", type=Path, required=True)
    parser.add_argument("--v5-quality", type=Path, required=True)
    parser.add_argument("--v4-training", type=Path, required=True)
    parser.add_argument("--v5-training", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("astra_v4_v5_comparison.json"))
    args = parser.parse_args()
    result = compare_v4_v5(
        _read_json(args.v4_quality),
        _read_json(args.v5_quality),
        _read_json(args.v4_training),
        _read_json(args.v5_training),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
