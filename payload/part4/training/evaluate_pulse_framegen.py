#!/usr/bin/env python3
"""Evaluate a PULSE Frame Generation checkpoint on a source-disjoint test split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from frame_interpolation_model import FRAMEGEN_ARCHITECTURE_VERSION, PULSEFrameInterpolationNet
from train_pulse_framegen import (
    VideoFrameTriplets,
    audit_video_sources,
    candidate_improves_quality,
    choose_device,
    validate,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_checkpoint(
    data: Path,
    checkpoint: Path,
    *,
    patch_size: int = 128,
    batch_size: int = 4,
    max_test_triplets: int = 0,
    device_name: str = "auto",
    dataset_provenance: str,
) -> dict[str, Any]:
    """Run one frozen checkpoint against test videos never used for training or validation."""
    if len(dataset_provenance.strip()) < 12:
        raise RuntimeError("Dataset provenance must identify the source and training rights.")
    if not checkpoint.is_file():
        raise RuntimeError(f"Checkpoint does not exist: {checkpoint}")
    audit = audit_video_sources(data, dataset_provenance)
    groups = audit.get("source_groups") or {}
    test_sources = int(groups.get("test_sources", 0))
    if test_sources < 1 or int(audit.get("test_images", 0)) < 1:
        raise RuntimeError("Independent Frame Generation evaluation requires a non-empty source-disjoint test split.")

    test_data = VideoFrameTriplets(
        data / "test",
        patch_size=patch_size,
        training=False,
        max_triplets=max_test_triplets,
    )
    loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    device = choose_device(device_name)
    model = PULSEFrameInterpolationNet().to(device)
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        # Keep compatibility with supported older PyTorch builds. The artifact is
        # a plain state_dict emitted by our own trainer, not a resume checkpoint.
        state = torch.load(checkpoint, map_location="cpu")
    if not isinstance(state, dict):
        raise RuntimeError("Frame Generation checkpoint must contain a model state_dict.")
    model.load_state_dict(state, strict=True)
    metrics = validate(model, loader, device)
    baseline_psnr = float(metrics["linear_blend_psnr_db"])
    gate_passed = candidate_improves_quality(metrics, baseline_psnr)

    manifest_path = data / "dataset_sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_source_records = [
        {
            "id": item["id"],
            "title": item["title"],
            "video_sha256": item["video_sha256"],
            "license": item["license"],
            "license_url": item["license_url"],
            "attribution": item["attribution"],
        }
        for item in manifest["sources"]
        if item.get("split") == "test"
    ]
    return {
        "schema_version": 1,
        "model": "PULSEFrameInterpolationNet-v2",
        "model_architecture_version": FRAMEGEN_ARCHITECTURE_VERSION,
        "model_abi": "PULSE_FRAMEGEN_PAIR_128X128_MOTION_COMPENSATED",
        "evaluation_type": "INDEPENDENT_SOURCE_DISJOINT_TEST",
        "test_split_only": True,
        "training_or_validation_used_for_checkpoint_selection": False,
        "checkpoint_sha256": sha256_file(checkpoint),
        "dataset_audit_sha256": sha256_file(data / "dataset_audit.json")
        if (data / "dataset_audit.json").is_file() else None,
        "test_source_count": test_sources,
        "test_image_count": int(audit["test_images"]),
        "test_triplet_count": int(metrics["triplets_evaluated"]),
        "test_sources": test_source_records,
        "device": str(device),
        "metrics": metrics,
        "quality_gate": "INDEPENDENT_TEST_GAIN" if gate_passed else "NO_INDEPENDENT_TEST_GAIN",
        "android_package_eligible": False,
        "status": "EVALUATION_ONLY_NO_PACKAGE_PROMOTION",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-test-triplets", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dataset-provenance", required=True)
    args = parser.parse_args()
    if args.patch_size < 32 or args.patch_size % 8 or args.batch_size < 1 or args.max_test_triplets < 0:
        parser.error("patch size must be >=32 and divisible by 8; batch size must be positive; test limit cannot be negative.")

    report = evaluate_checkpoint(
        args.data,
        args.checkpoint,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        max_test_triplets=args.max_test_triplets,
        device_name=args.device,
        dataset_provenance=args.dataset_provenance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
