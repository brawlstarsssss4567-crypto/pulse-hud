"""Compare V5 and V6 on byte-identical paired x2 benchmark scenes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def compare(v5: dict[str, Any], v6: dict[str, Any]) -> dict[str, Any]:
    required = ("benchmark_pairs_sha256", "dataset_provenance", "images_evaluated", "per_image")
    for label, report in (("v5", v5), ("v6", v6)):
        missing = [key for key in required if key not in report]
        if missing:
            raise ValueError(f"{label} report is missing fields: {missing}")
    if v5["benchmark_pairs_sha256"] != v6["benchmark_pairs_sha256"]:
        raise ValueError("V5 and V6 were not evaluated on byte-identical HR/LR pairs.")
    if v5["dataset_provenance"] != v6["dataset_provenance"]:
        raise ValueError("V5 and V6 dataset provenance differs.")
    if int(v5["images_evaluated"]) != int(v6["images_evaluated"]):
        raise ValueError("V5 and V6 scene counts differ.")
    v5_rows, v6_rows = v5["per_image"], v6["per_image"]
    if [row["image"] for row in v5_rows] != [row["image"] for row in v6_rows]:
        raise ValueError("V5 and V6 ordered scene lists differ.")
    v5_psnr, v6_psnr = float(v5["pulse_global_psnr_db"]), float(v6["pulse_global_psnr_db"])
    v5_ssim, v6_ssim = float(v5["pulse_mean_ssim"]), float(v6["pulse_mean_ssim"])
    for value in (v5_psnr, v6_psnr, v5_ssim, v6_ssim):
        if not math.isfinite(value):
            raise ValueError("Benchmark reports contain non-finite quality metrics.")
    psnr_gain = v6_psnr - v5_psnr
    mse_ratio = math.pow(10.0, psnr_gain / 10.0)
    per_scene_gains = [
        float(new["pulse_psnr_db"]) - float(old["pulse_psnr_db"])
        for old, new in zip(v5_rows, v6_rows)
    ]
    per_scene_ssim_gains = [
        float(new["pulse_ssim"]) - float(old["pulse_ssim"])
        for old, new in zip(v5_rows, v6_rows)
    ]
    return {
        "schema_version": 1,
        "comparison": "PULSE_DLSS_V5_ASTRA_VS_V6_ASTRA",
        "benchmark_pairs_sha256": v5["benchmark_pairs_sha256"],
        "images_evaluated": len(v5_rows),
        "v5": {"model": v5.get("model"), "psnr_db": v5_psnr, "mean_ssim": v5_ssim, "checkpoint_sha256": v5.get("checkpoint_sha256")},
        "v6": {"model": v6.get("model"), "psnr_db": v6_psnr, "mean_ssim": v6_ssim, "checkpoint_sha256": v6.get("checkpoint_sha256")},
        "delta": {
            "psnr_db": psnr_gain,
            "mse_reduction_factor_v5_over_v6": mse_ratio,
            "ssim": v6_ssim - v5_ssim,
            "scenes_v6_better_psnr": sum(value > 0 for value in per_scene_gains),
            "scenes_v6_worse_psnr": sum(value < 0 for value in per_scene_gains),
            "mean_scene_psnr_delta_db": sum(per_scene_gains) / len(per_scene_gains),
            "mean_scene_ssim_delta": sum(per_scene_ssim_gains) / len(per_scene_ssim_gains),
        },
        "v6_beats_v5_on_both_global_metrics": psnr_gain > 0 and v6_ssim >= v5_ssim,
        "interpretation": "Positive PSNR delta means V6 reduced MSE versus V5. Quality superiority is not inferred from architecture size or training loss.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-report", type=Path, required=True)
    parser.add_argument("--v6-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v5 = json.loads(args.v5_report.read_text(encoding="utf-8"))
    v6 = json.loads(args.v6_report.read_text(encoding="utf-8"))
    report = compare(v5, v6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
