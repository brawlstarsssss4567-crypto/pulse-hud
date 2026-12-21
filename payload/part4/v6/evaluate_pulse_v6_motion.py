"""Independent test-split evaluation for the PULSE V6 Motion Engine adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from audit_dataset import audit_dataset
from pulse_v6_motion_model import PULSEV6MotionEngineNet, PULSE_V6_MOTION_ADAPTER_VERSION
from train_pulse_framegen import VideoFrameTriplets, choose_device, validate


def evaluate(
    data_root: Path,
    checkpoint: Path,
    output: Path,
    *,
    device_name: str = "cpu",
    patch_size: int = 128,
    batch_size: int = 2,
    max_test_triplets: int = 0,
    channels: int = 32,
    blocks: int = 6,
    max_motion_pixels: float = 24.0,
    provenance: str,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"V6 Motion checkpoint is missing: {checkpoint}")
    if batch_size < 1 or max_test_triplets < 0:
        raise ValueError("batch_size must be positive and max_test_triplets cannot be negative.")

    audit = audit_dataset(Path(data_root), provenance)
    groups = audit.get("source_groups", {})
    if not isinstance(groups, dict) or groups.get("source_group_overlap") != 0:
        raise RuntimeError("Motion test evaluation requires a source-disjoint video split.")
    test_sources = int(groups.get("test_sources", 0))
    if test_sources < 1:
        raise RuntimeError("Motion test split contains no independent source video.")

    test_data = VideoFrameTriplets(
        Path(data_root) / "test",
        patch_size=patch_size,
        training=False,
        max_triplets=max_test_triplets,
    )
    device = choose_device(device_name)
    loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)
    model = PULSEV6MotionEngineNet(
        channels=channels,
        blocks=blocks,
        max_motion_pixels=max_motion_pixels,
    ).to(device).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    metrics = validate(model, loader, device)

    fingerprint_payload = {
        "dataset_audit_sha256": hashlib.sha256(
            json.dumps(audit, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "test_triplets": len(test_data),
        "test_sources": test_sources,
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "engine": "PULSE DLSS V6 Motion Engine — experimental",
        "spatial_architecture_version": 6,
        "motion_adapter_version": PULSE_V6_MOTION_ADAPTER_VERSION,
        "benchmark_split": "test",
        "independent_benchmark": True,
        "source_group_split_verified": True,
        "source_group_split_overlap": int(groups["source_group_overlap"]),
        "test_source_groups": test_sources,
        "test_triplets_evaluated": len(test_data),
        "dataset_audit_fingerprint": fingerprint_payload["dataset_audit_sha256"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        **metrics,
        "deployment_status": "EXPERIMENTAL_TEST_ONLY",
        "limitations": [
            "test scores apply only to the current synthetic 3D direct-light renderer",
            "the model is not production-ready unless it beats linear blending on diverse independent moving-region scenes",
            "CPU results do not establish mobile GPU latency or frame-pacing performance",
        ],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-test-triplets", type=int, default=0)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--max-motion-pixels", type=float, default=24.0)
    parser.add_argument(
        "--provenance",
        default="PULSE V6 CPU 3D direct-light reference sequences; original synthetic data; CC0-1.0.",
    )
    args = parser.parse_args()
    result = evaluate(
        args.data,
        args.checkpoint,
        args.output,
        device_name=args.device,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        max_test_triplets=args.max_test_triplets,
        channels=args.channels,
        blocks=args.blocks,
        max_motion_pixels=args.max_motion_pixels,
        provenance=args.provenance,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
