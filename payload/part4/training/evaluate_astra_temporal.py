"""Evaluate the frozen PULSE DLSS v5 Astra temporal model on test-only sources."""
from __future__ import annotations

import argparse
import json
import math
import hashlib
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from astra_temporal_data import AstraTemporalDataset, audit_astra_temporal_dataset, sha256_file
from astra_temporal_model import PULSEAstraTemporalReconstructionNet
from train_astra_temporal import choose_device, _batch_inputs


@torch.inference_mode()
def evaluate(
    data_root: Path,
    checkpoint: Path,
    output: Path,
    *,
    device_name: str = "auto",
    patch_size: int = 64,
    batch_size: int = 1,
    max_samples: int = 0,
    model: PULSEAstraTemporalReconstructionNet | None = None,
) -> dict[str, Any]:
    if batch_size < 1 or max_samples < 0:
        raise ValueError("batch_size must be positive and max_samples cannot be negative.")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Temporal checkpoint does not exist: {checkpoint}")
    audit = audit_astra_temporal_dataset(Path(data_root), patch_size=patch_size)
    test_data = AstraTemporalDataset(
        Path(data_root), audit, "test", patch_size=patch_size, max_samples=max_samples
    )
    device = choose_device(device_name)
    loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)
    model = (model or PULSEAstraTemporalReconstructionNet()).to(device).eval()
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)

    temporal_squared_error = 0.0
    spatial_squared_error = 0.0
    total_pixels = 0
    per_sample: list[dict[str, Any]] = []
    for batch in loader:
        current, previous, flow, confidence, guides, target = _batch_inputs(batch, device)
        temporal = model(current, previous, flow, confidence, guides).float()
        spatial = model.spatial_model(current).float()
        target = target.float()
        temporal_error = (temporal - target).square()
        spatial_error = (spatial - target).square()
        temporal_squared_error += float(temporal_error.sum().item())
        spatial_squared_error += float(spatial_error.sum().item())
        total_pixels += target.numel()
        for index in range(target.shape[0]):
            temporal_mse = float(temporal_error[index].mean().item())
            spatial_mse = float(spatial_error[index].mean().item())
            temporal_psnr = -10.0 * math.log10(max(temporal_mse, 1e-12))
            spatial_psnr = -10.0 * math.log10(max(spatial_mse, 1e-12))
            per_sample.append({
                "sample_id": batch["sample_id"][index],
                "source_id": batch["source_id"][index],
                "temporal_psnr_db": temporal_psnr,
                "spatial_psnr_db": spatial_psnr,
                "temporal_gain_db": temporal_psnr - spatial_psnr,
            })

    if total_pixels < 1:
        raise RuntimeError("Independent temporal test split is empty.")
    temporal_mse = temporal_squared_error / total_pixels
    spatial_mse = spatial_squared_error / total_pixels
    temporal_psnr = -10.0 * math.log10(max(temporal_mse, 1e-12))
    spatial_psnr = -10.0 * math.log10(max(spatial_mse, 1e-12))
    gains = sorted(item["temporal_gain_db"] for item in per_sample)
    p10_index = max(0, math.ceil(len(gains) * 0.10) - 1)
    report = {
        "schema_version": 1,
        "engine": "PULSE DLSS v5 Astra Temporal",
        "independent_benchmark": True,
        "benchmark_split": "test",
        "dataset_fingerprint": audit["dataset_fingerprint"],
        "dataset_provenance": audit["dataset_provenance"],
        "checkpoint_sha256": sha256_file(checkpoint),
        "samples_evaluated": len(per_sample),
        "test_source_groups_available": audit["source_counts"]["test"],
        "temporal_global_psnr_db": temporal_psnr,
        "spatial_global_psnr_db": spatial_psnr,
        "temporal_gain_db": temporal_psnr - spatial_psnr,
        "temporal_mse": temporal_mse,
        "spatial_mse": spatial_mse,
        "p10_sample_gain_db": gains[p10_index],
        "regression_fraction": sum(value < -0.25 for value in gains) / len(gains),
        "per_sample": per_sample,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/astra-temporal/independent_test.json"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    result = evaluate(
        args.data,
        args.checkpoint,
        args.output,
        device_name=args.device,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "per_sample"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
