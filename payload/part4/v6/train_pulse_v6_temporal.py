"""Train the experimental PULSE V6 Spatial + Temporal track."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

_TRAINING_ROOT = Path(__file__).resolve().parents[1] / "training"
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

from train_astra_temporal import run_training as _run_temporal_training  # noqa: E402
from pulse_v6_temporal_model import PULSEV6TemporalReconstructionNet  # noqa: E402


def run_training(
    data_root: Path,
    output_dir: Path,
    *,
    epochs: int = 20,
    batch_size: int = 1,
    patch_size: int = 64,
    learning_rate: float = 2e-4,
    device_name: str = "cpu",
    max_train_samples: int = 0,
    max_validation_samples: int = 0,
    seed: int = 20261220,
    gradient_checkpointing: bool = True,
    model_config: dict[str, Any] | None = None,
    spatial_checkpoint: Path | None = None,
    freeze_spatial_backbone: bool = True,
) -> dict[str, Any]:
    model = PULSEV6TemporalReconstructionNet(**(model_config or {}))
    spatial_checkpoint_sha256 = None
    if spatial_checkpoint is not None:
        spatial_checkpoint = Path(spatial_checkpoint)
        if not spatial_checkpoint.is_file():
            raise FileNotFoundError(f"V6 Spatial warm-start checkpoint is missing: {spatial_checkpoint}")
        spatial_state = torch.load(spatial_checkpoint, map_location="cpu", weights_only=True)
        if isinstance(spatial_state, dict) and "state_dict" in spatial_state:
            spatial_state = spatial_state["state_dict"]
        if not isinstance(spatial_state, dict) or not spatial_state:
            raise ValueError("V6 Spatial warm-start file is not a valid state dictionary.")
        # Strict matching prevents a different V6 width/depth/head configuration
        # from silently initializing only part of the temporal spatial backbone.
        model.spatial_model.load_state_dict(spatial_state, strict=True)
        spatial_checkpoint_sha256 = hashlib.sha256(spatial_checkpoint.read_bytes()).hexdigest()
        for parameter in model.spatial_model.parameters():
            parameter.requires_grad_(not freeze_spatial_backbone)
    else:
        raise ValueError(
            "V6 Temporal training requires a verified pretrained V6 Spatial checkpoint; "
            "random spatial initialization is reserved for unit tests."
        )
    report = _run_temporal_training(
        Path(data_root), Path(output_dir),
        epochs=epochs, batch_size=batch_size, patch_size=patch_size,
        learning_rate=learning_rate, device_name=device_name,
        max_train_samples=max_train_samples,
        max_validation_samples=max_validation_samples,
        seed=seed, gradient_checkpointing=gradient_checkpointing,
        model=model,
    )
    report["engine"] = "PULSE DLSS V6 Astra Temporal — experimental"
    report["v6_temporal_adapter_version"] = 1
    report["spatial_architecture_version"] = 6
    report["deployment_status"] = "EXPERIMENTAL_TRAINING_ONLY"
    report["spatial_warm_start"] = {
        "verified": True,
        "checkpoint_sha256": spatial_checkpoint_sha256,
        "checkpoint_file": spatial_checkpoint.name,
        "strict_state_dict_match": True,
        "architecture_config": dict(model.spatial_model.architecture_config),
        "backbone_frozen_during_temporal_warmup": freeze_spatial_backbone,
    }
    (Path(output_dir) / "training_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spatial-checkpoint", type=Path, required=True)
    parser.add_argument("--unfreeze-spatial-backbone", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-validation-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--spatial-channels", type=int, default=48)
    parser.add_argument("--spatial-depth", type=int, default=4)
    parser.add_argument("--spatial-heads", type=int, default=4)
    parser.add_argument("--spatial-window-size", type=int, default=8)
    parser.add_argument("--temporal-channels", type=int, default=48)
    parser.add_argument("--temporal-blocks", type=int, default=4)
    args = parser.parse_args()
    config = {
        "spatial_channels": args.spatial_channels,
        "spatial_depth": args.spatial_depth,
        "spatial_heads": args.spatial_heads,
        "spatial_window_size": args.spatial_window_size,
        "temporal_channels": args.temporal_channels,
        "temporal_blocks": args.temporal_blocks,
    }
    report = run_training(
        args.data, args.output, epochs=args.epochs, batch_size=args.batch_size,
        patch_size=args.patch_size, learning_rate=args.learning_rate,
        device_name=args.device, max_train_samples=args.max_train_samples,
        max_validation_samples=args.max_validation_samples, seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing, model_config=config,
        spatial_checkpoint=args.spatial_checkpoint,
        freeze_spatial_backbone=not args.unfreeze_spatial_backbone,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
