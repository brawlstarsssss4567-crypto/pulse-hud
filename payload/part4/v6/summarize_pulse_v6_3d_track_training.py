"""Create a compact evidence summary for V6 3D multi-track CPU experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def summarize(run_root: Path, reference_root: Path, output: Path, source_run_id: int) -> dict[str, Any]:
    run_root = Path(run_root)
    temporal_train = load(run_root / "temporal" / "training_metrics.json")
    temporal_test = load(run_root / "temporal" / "independent_test.json")
    rtx_train = load(run_root / "rtx" / "training_metrics.json")
    rtx_test = load(run_root / "rtx" / "independent_test.json")
    motion_train = load(run_root / "motion" / "training_metrics.json")
    motion_test = load(run_root / "motion" / "independent_test.json")
    reference = load(Path(reference_root) / "reference_3d_cross_track_audit.json")

    summary = {
        "schema_version": 1,
        "source_reference_run_id": source_run_id,
        "reference_renderer": reference.get("renderer"),
        "reference_license": reference.get("license"),
        "reference_source_groups": reference.get("source_groups_by_split"),
        "source_split_verified": reference.get("source_group_split_verified"),
        "cross_track_source_ids_match": reference.get("cross_track_source_ids_match"),
        "temporal": {
            "completed_epochs": temporal_train.get("epochs"),
            "train_samples": temporal_train.get("train_samples_audited"),
            "validation_samples": temporal_train.get("validation_samples_audited"),
            "test_samples": temporal_test.get("samples_evaluated"),
            "temporal_psnr_db": temporal_test.get("temporal_global_psnr_db"),
            "spatial_fallback_psnr_db": temporal_test.get("spatial_global_psnr_db"),
            "temporal_gain_db": temporal_test.get("temporal_gain_db"),
            "regression_fraction": temporal_test.get("regression_fraction"),
            "spatial_warm_start": temporal_train.get("spatial_warm_start"),
        },
        "neural_rtx": {
            "completed_epochs": rtx_train.get("epochs"),
            "training_tiles": rtx_train.get("train_tiles_used"),
            "validation_tiles": rtx_train.get("validation_tiles"),
            "test_tiles": rtx_test.get("samples_evaluated"),
            "denoised_psnr_db": rtx_test.get("test_psnr_db"),
            "noisy_input_psnr_db": rtx_test.get("noisy_input_psnr_db"),
            "gain_over_noisy_db": rtx_test.get("psnr_gain_over_noisy_db"),
        },
        "motion": {
            "completed_epochs": motion_train.get("epochs"),
            "training_triplets": motion_train.get("train_triplets"),
            "validation_triplets": motion_train.get("validation_triplets"),
            "test_triplets": motion_test.get("test_triplets_evaluated"),
            "model_psnr_db": motion_test.get("pulse_psnr_db"),
            "linear_blend_psnr_db": motion_test.get("linear_blend_psnr_db"),
            "gain_over_blend_db": motion_test.get("psnr_gain_db"),
            "motion_region_gain_db": motion_test.get("motion_region_psnr_gain_db"),
            "mean_ssim_gain": motion_test.get("mean_ssim_gain"),
            "regression_fraction": motion_test.get("triplet_regression_fraction"),
        },
        "interpretation": {
            "training_scale": "small CPU research run (two epochs on 8 source groups per split; Temporal Spatial backbone warm-started from frozen 40-epoch V6 Spatial checkpoint)",
            "deployment_status": "EXPERIMENTAL_ONLY",
            "production_quality_established": False,
            "android_device_performance_established": False,
            "note": (
                "All test metrics are limited to the small synthetic single-bounce direct-light reference corpus. "
                "Temporal was warm-started from a frozen pretrained V6 Spatial checkpoint. RTX and Motion remain small research runs. "
                "These runs validate the train/validation/test data paths and provide early research signals only."
            ),
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-run-id", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.runs, args.reference, args.output, args.source_run_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
