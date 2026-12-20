"""Cross-audit the 3D CPU reference datasets consumed by all V6 temporal tracks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from astra_temporal_data import audit_astra_temporal_dataset
from audit_rt_denoise_dataset import audit_rt_denoise_dataset
from train_pulse_framegen import VideoFrameTriplets, audit_video_sources


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def audit_reference_3d(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    summary_path = root / "reference_dataset_summary.json"
    summary = _read_json(summary_path)
    if not str(summary.get("renderer", "")).startswith("pulse-v6-cpu-3d-direct-light/1."):
        raise ValueError("Reference data was not produced by the expected V6 3D renderer.")
    if summary.get("license") != "CC0-1.0":
        raise ValueError("Reference data must be explicitly CC0-1.0.")

    temporal_root = root / "temporal"
    framegen_root = root / "framegen"
    rtx_root = root / "rtx"
    temporal = audit_astra_temporal_dataset(temporal_root, patch_size=64)
    framegen = audit_video_sources(
        framegen_root,
        "PULSE V6 CPU 3D direct-light reference sequences; original synthetic data; CC0-1.0.",
    )
    rtx = audit_rt_denoise_dataset(rtx_root)

    temporal_manifest = _read_json(temporal_root / "astra_temporal_manifest.json")
    framegen_manifest = _read_json(framegen_root / "dataset_sources.json")
    rtx_manifest = _read_json(rtx_root / "rt_denoise_manifest.json")
    temporal_by_split = {
        split: {str(source["id"]) for source in temporal_manifest["sources"] if source["split"] == split}
        for split in ("train", "validation", "test")
    }
    framegen_split_names = {"train": "train", "validation": "val", "test": "test"}
    framegen_by_split = {
        split: {str(source["id"]) for source in framegen_manifest["sources"] if source["split"] == framegen_split_names[split]}
        for split in ("train", "validation", "test")
    }
    rtx_by_split = {
        split: {str(scene["scene_id"]) for scene in rtx_manifest["scenes"] if scene["split"] == split}
        for split in ("train", "validation", "test")
    }

    for split in ("train", "validation", "test"):
        if not temporal_by_split[split]:
            raise ValueError(f"Temporal split {split} is empty.")
        if temporal_by_split[split] != framegen_by_split[split]:
            raise ValueError(f"Temporal and FrameGen source IDs differ in {split}.")
        if temporal_by_split[split] != rtx_by_split[split]:
            raise ValueError(f"Temporal and RTX source IDs differ in {split}.")
    train_ids = temporal_by_split["train"]
    validation_ids = temporal_by_split["validation"]
    test_ids = temporal_by_split["test"]
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise ValueError("A source scene is shared across train/validation/test.")

    frames_per_source = int(summary["frames_per_source"])
    frame_triplets = {}
    for split, folder_name in (("train", "train"), ("validation", "val"), ("test", "test")):
        dataset = VideoFrameTriplets(
            framegen_root / folder_name,
            patch_size=128,
            training=False,
        )
        expected_triplets = len(framegen_by_split[split]) * (frames_per_source - 2)
        if len(dataset) != expected_triplets:
            raise ValueError(
                f"FrameGen {split} triplet count mismatch: expected {expected_triplets}, got {len(dataset)}."
            )
        frame_triplets[split] = len(dataset)

    report = {
        "schema_version": 1,
        "renderer": summary["renderer"],
        "renderer_kind": summary["renderer_kind"],
        "license": summary["license"],
        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "source_groups_by_split": {
            split: len(temporal_by_split[split])
            for split in ("train", "validation", "test")
        },
        "cross_track_source_ids_match": True,
        "source_group_split_verified": True,
        "temporal": {
            "sample_counts": temporal["sample_counts"],
            "source_counts": temporal["source_counts"],
            "source_group_split_verified": temporal["source_group_split_verified"],
            "dataset_fingerprint": temporal["dataset_fingerprint"],
        },
        "frame_generation": {
            "source_group_overlap": framegen["source_groups"]["source_group_overlap"],
            "source_counts": {
                "train": framegen["source_groups"]["train_sources"],
                "validation": framegen["source_groups"]["validation_sources"],
                "test": framegen["source_groups"]["test_sources"],
            },
            "triplet_counts": frame_triplets,
        },
        "neural_rtx": {
            "train_tiles": rtx["train_tiles"],
            "validation_tiles": rtx["validation_tiles"],
            "test_tiles": rtx["test_tiles"],
            "source_group_split_leakage": rtx["source_group_split_leakage"],
            "noisy_clean_pair_delta_mae_mean": rtx["noisy_clean_pair_delta_mae_mean"],
            "render_engines": rtx["render_engines"],
            "manifest_sha256": rtx["manifest_sha256"],
        },
        "limitations": [
            "single-bounce direct-light reference, not multi-bounce path tracing",
            "simple procedural geometry and materials, not a game-engine renderer",
            "synthetic scene metrics are pipeline evidence, not proof of production model quality",
        ],
    }
    (root / "reference_3d_cross_track_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_reference_3d(args.data), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
