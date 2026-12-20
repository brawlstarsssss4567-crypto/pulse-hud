#!/usr/bin/env python3
"""Combined, fail-closed data readiness gate for Astra Temporal and RTX Denoiser."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from astra_temporal_data import audit_astra_temporal_dataset
from audit_rt_denoise_dataset import audit_rt_denoise_dataset


def build_readiness_report(
    temporal_root: Path,
    rtx_root: Path,
    *,
    min_temporal_train_pairs: int = 1_000_000,
    min_rtx_train_tiles: int = 1_000_000,
    min_test_sources: int = 100,
) -> dict[str, Any]:
    if min(min_temporal_train_pairs, min_rtx_train_tiles, min_test_sources) < 1:
        raise ValueError("All readiness thresholds must be positive.")

    temporal = audit_astra_temporal_dataset(temporal_root)
    rtx = audit_rt_denoise_dataset(rtx_root)
    temporal_train = int(temporal["sample_counts"]["train"])
    temporal_test_sources = int(temporal["source_counts"]["test"])
    rtx_train = int(rtx["train_tiles"])
    rtx_test_scenes = int(rtx["test_scenes"])

    checks = {
        "temporal_train_pairs": {
            "actual": temporal_train,
            "required": min_temporal_train_pairs,
            "passed": temporal_train >= min_temporal_train_pairs,
        },
        "temporal_independent_test_sources": {
            "actual": temporal_test_sources,
            "required": min_test_sources,
            "passed": temporal_test_sources >= min_test_sources,
        },
        "rtx_train_tiles": {
            "actual": rtx_train,
            "required": min_rtx_train_tiles,
            "passed": rtx_train >= min_rtx_train_tiles,
        },
        "rtx_independent_test_scenes": {
            "actual": rtx_test_scenes,
            "required": min_test_sources,
            "passed": rtx_test_scenes >= min_test_sources,
        },
        "temporal_source_split_audit": {
            "actual": bool(temporal["source_group_split_verified"]),
            "required": True,
            "passed": bool(temporal["source_group_split_verified"]),
        },
        "rtx_source_split_audit": {
            "actual": int(rtx["source_group_split_leakage"]),
            "required": 0,
            "passed": int(rtx["source_group_split_leakage"]) == 0,
        },
        "rtx_no_duplicate_tiles": {
            "actual": int(rtx["tile_duplicates"]),
            "required": 0,
            "passed": int(rtx["tile_duplicates"]) == 0,
        },
    }
    passed = all(check["passed"] for check in checks.values())
    return {
        "schema_version": 1,
        "status": "DATA_READY_FOR_TRAINING" if passed else "DATA_INCOMPLETE",
        "production_ready": passed,
        "checks": checks,
        "temporal": {
            "manifest_sha256": temporal["manifest_sha256"],
            "dataset_fingerprint": temporal["dataset_fingerprint"],
            "sample_counts": temporal["sample_counts"],
            "source_counts": temporal["source_counts"],
        },
        "rtx": {
            "manifest_sha256": rtx["manifest_sha256"],
            "train_tiles": rtx["train_tiles"],
            "validation_tiles": rtx["validation_tiles"],
            "test_tiles": rtx["test_tiles"],
            "train_scenes": rtx["train_scenes"],
            "validation_scenes": rtx["validation_scenes"],
            "test_scenes": rtx["test_scenes"],
            "render_engines": rtx["render_engines"],
        },
        "note": (
            "Passing this gate certifies dataset scale and split integrity only. "
            "It does not certify model quality, training completion, Android runtime "
            "integration, renderer integration, or production release eligibility."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal-data", type=Path, required=True)
    parser.add_argument("--rtx-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/temporal_rtx_data_readiness.json"))
    parser.add_argument("--min-temporal-train-pairs", type=int, default=1_000_000)
    parser.add_argument("--min-rtx-train-tiles", type=int, default=1_000_000)
    parser.add_argument("--min-test-sources", type=int, default=100)
    args = parser.parse_args()
    report = build_readiness_report(
        args.temporal_data, args.rtx_data,
        min_temporal_train_pairs=args.min_temporal_train_pairs,
        min_rtx_train_tiles=args.min_rtx_train_tiles,
        min_test_sources=args.min_test_sources,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["production_ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
