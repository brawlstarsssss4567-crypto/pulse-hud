"""Run detail-aware V5/V6 diagnostics on a frozen GitHub Actions artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from compare_pulse_v5_v6 import compare
from evaluate_pulse_v6 import evaluate


def diagnose(
    artifact_dir: Path,
    validation_dir: Path,
    output_dir: Path,
    *,
    source_run_id: int,
) -> dict[str, Any]:
    artifact = Path(artifact_dir)
    validation = Path(validation_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    checkpoint = artifact / "v6-spatial" / "best.pt"
    training_metrics_path = artifact / "v6-spatial" / "training_metrics.json"
    split_manifest = artifact / "lucid_source_split.json"
    v5_report_path = artifact / "v5-reference-on-uhdiqa-512.json"
    reconstruction_report = validation / "validation_reconstruction_audit.json"
    for required in (checkpoint, training_metrics_path, split_manifest, v5_report_path, reconstruction_report):
        if not required.is_file():
            raise FileNotFoundError(f"Required source artifact file is missing: {required}")

    training = json.loads(training_metrics_path.read_text(encoding="utf-8"))
    split = json.loads(split_manifest.read_text(encoding="utf-8"))
    reconstruction = json.loads(reconstruction_report.read_text(encoding="utf-8"))
    if training.get("model_architecture_version") != 6:
        raise ValueError("Source artifact does not contain a V6 model.")
    if training.get("epochs") != 40:
        raise ValueError("This diagnostic target expects a completed 40-epoch V6 spatial checkpoint.")
    if split.get("validation_scenes") != 512 or len(split.get("validation_samples", [])) != 512:
        raise ValueError("Source split manifest does not describe exactly 512 held-out scenes.")
    manifest_sha = hashlib.sha256(split_manifest.read_bytes()).hexdigest()
    if reconstruction.get("source_split_verified") is not True:
        raise ValueError("The reconstructed validation set did not pass source-split checks.")
    if reconstruction.get("split_manifest_sha256") != manifest_sha:
        raise ValueError("Reconstructed validation set does not match the model artifact's split manifest.")
    if reconstruction.get("validation_scenes") != 512 or reconstruction.get("train_validation_source_id_overlap") != 0:
        raise ValueError("Reconstructed validation set is not 512 source-disjoint scenes.")

    v6_report_path = output / "v6-detail-benchmark-512.json"
    v6 = evaluate(
        checkpoint,
        training_metrics_path,
        validation / "val",
        validation / "benchmark" / "x2",
        str(training["dataset_provenance"]),
        v6_report_path,
        device_name="cpu",
    )
    v5 = json.loads(v5_report_path.read_text(encoding="utf-8"))
    comparison = compare(v5, v6)
    if comparison.get("benchmark_pairs_sha256") != v6.get("benchmark_pairs_sha256"):
        raise RuntimeError("The V5/V6 comparison did not retain the exact paired test corpus.")
    comparison_path = output / "v6-vs-v5-detail-comparison-512.json"
    comparison_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    v5_by_image = {row["image"]: row for row in v5["per_image"]}
    regressions: list[dict[str, Any]] = []
    ssim_regressions = 0
    for row in v6["per_image"]:
        previous = v5_by_image[row["image"]]
        psnr_delta = float(row["pulse_psnr_db"]) - float(previous["pulse_psnr_db"])
        ssim_delta = float(row["pulse_ssim"]) - float(previous["pulse_ssim"])
        if psnr_delta < 0:
            regressions.append({
                "image": row["image"],
                "detail_bucket": row["detail_bucket"],
                "psnr_delta_db": psnr_delta,
                "ssim_delta": ssim_delta,
                "v5_psnr_db": float(previous["pulse_psnr_db"]),
                "v6_psnr_db": float(row["pulse_psnr_db"]),
                "target_detail_score": float(row["target_detail_score"]),
                "edge_l1": float(row["edge_l1"]),
                "high_frequency_l1": float(row["high_frequency_l1"]),
            })
        if ssim_delta < 0:
            ssim_regressions += 1
    regressions.sort(key=lambda row: row["psnr_delta_db"])

    summary = {
        "schema_version": 1,
        "source_run_id": source_run_id,
        "checkpoint_sha256": v6["checkpoint_sha256"],
        "split_manifest_sha256": manifest_sha,
        "benchmark_pairs_sha256": v6["benchmark_pairs_sha256"],
        "images_evaluated": v6["images_evaluated"],
        "v5_psnr_db": v5["pulse_global_psnr_db"],
        "v6_psnr_db": v6["pulse_global_psnr_db"],
        "global_psnr_delta_db": v6["pulse_global_psnr_db"] - v5["pulse_global_psnr_db"],
        "v5_mean_ssim": v5["pulse_mean_ssim"],
        "v6_mean_ssim": v6["pulse_mean_ssim"],
        "global_ssim_delta": v6["pulse_mean_ssim"] - v5["pulse_mean_ssim"],
        "v6_lower_psnr_scene_count": len(regressions),
        "v6_lower_ssim_scene_count": ssim_regressions,
        "worst_psnr_regressions": regressions[:20],
        "detail_buckets_v6": v6["detail_diagnostics"]["buckets"],
        "detail_stratified_v5_vs_v6": comparison["detail_stratified_comparison"],
        "interpretation": (
            "Detail buckets are rank-based Sobel-gradient tertiles. They diagnose reconstruction "
            "error distribution and are not a perceptual-quality claim."
        ),
    }
    (output / "v6-detail-diagnostics-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-run-id", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(
        diagnose(
            args.artifact, args.validation, args.output,
            source_run_id=args.source_run_id,
        ),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
