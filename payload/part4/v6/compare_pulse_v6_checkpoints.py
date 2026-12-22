"""Compare two frozen PULSE V6 checkpoints on byte-identical paired x2 scenes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def compare(old: dict[str, Any], new: dict[str, Any], *, split_name: str) -> dict[str, Any]:
    required = ("benchmark_pairs_sha256", "images_evaluated", "per_image", "checkpoint_sha256")
    for label, report in (("old", old), ("new", new)):
        missing = [key for key in required if key not in report]
        if missing:
            raise ValueError(f"{label} V6 report is missing fields: {missing}")
    if old["benchmark_pairs_sha256"] != new["benchmark_pairs_sha256"]:
        raise ValueError("The two V6 checkpoints were not evaluated on byte-identical HR/LR pairs.")
    if int(old["images_evaluated"]) != int(new["images_evaluated"]):
        raise ValueError("The two V6 scene counts differ.")
    old_rows, new_rows = old["per_image"], new["per_image"]
    old_names = [row["image"] for row in old_rows]
    new_names = [row["image"] for row in new_rows]
    if old_names != new_names or not old_names:
        raise ValueError("The two V6 ordered scene lists differ or are empty.")

    old_psnr = float(old["pulse_global_psnr_db"])
    new_psnr = float(new["pulse_global_psnr_db"])
    old_ssim = float(old["pulse_mean_ssim"])
    new_ssim = float(new["pulse_mean_ssim"])
    if not all(math.isfinite(x) for x in (old_psnr, new_psnr, old_ssim, new_ssim)):
        raise ValueError("The paired benchmark contains a non-finite global metric.")

    scene_psnr = [
        float(new_row["pulse_psnr_db"]) - float(old_row["pulse_psnr_db"])
        for old_row, new_row in zip(old_rows, new_rows)
    ]
    scene_ssim = [
        float(new_row["pulse_ssim"]) - float(old_row["pulse_ssim"])
        for old_row, new_row in zip(old_rows, new_rows)
    ]
    positive = sum(value > 0 for value in scene_psnr)
    negative = sum(value < 0 for value in scene_psnr)
    return {
        "schema_version": 1,
        "comparison": "PULSE_V6_CHECKPOINT_VS_CHECKPOINT",
        "split": split_name,
        "benchmark_pairs_sha256": old["benchmark_pairs_sha256"],
        "images_evaluated": len(old_rows),
        "old_checkpoint": {
            "sha256": old["checkpoint_sha256"],
            "psnr_db": old_psnr,
            "mean_ssim": old_ssim,
        },
        "new_checkpoint": {
            "sha256": new["checkpoint_sha256"],
            "psnr_db": new_psnr,
            "mean_ssim": new_ssim,
        },
        "delta_new_minus_old": {
            "psnr_db": new_psnr - old_psnr,
            "ssim": new_ssim - old_ssim,
            "mse_reduction_factor_old_over_new": math.pow(10.0, (new_psnr - old_psnr) / 10.0),
            "scenes_new_better_psnr": positive,
            "scenes_new_worse_psnr": negative,
            "scenes_tied_psnr": len(scene_psnr) - positive - negative,
            "mean_scene_psnr_delta_db": sum(scene_psnr) / len(scene_psnr),
            "mean_scene_ssim_delta": sum(scene_ssim) / len(scene_ssim),
            "psnr_regressions_over_0_25_db": sum(value < -0.25 for value in scene_psnr),
        },
        "interpretation": (
            "Positive PSNR and SSIM deltas indicate the new checkpoint improved on the same scenes. "
            "For the independent_test split, the images are source-ID-disjoint from all frozen training "
            "and checkpoint-selection validation sources."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-report", type=Path, required=True)
    parser.add_argument("--new-report", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=("validation_512", "independent_test_512"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        json.loads(args.old_report.read_text(encoding="utf-8")),
        json.loads(args.new_report.read_text(encoding="utf-8")),
        split_name=args.split,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
