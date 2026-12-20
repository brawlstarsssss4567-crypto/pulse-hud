"""Independent test-split evaluation for the experimental V6 temporal model."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any

_TRAINING_ROOT = Path(__file__).resolve().parents[1] / "training"
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

from evaluate_astra_temporal import evaluate as _evaluate_temporal  # noqa: E402
from pulse_v6_temporal_model import PULSEV6TemporalReconstructionNet  # noqa: E402


def evaluate(
    data_root: Path,
    checkpoint: Path,
    output: Path,
    *,
    device_name: str = "cpu",
    patch_size: int = 64,
    batch_size: int = 1,
    max_samples: int = 0,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model = PULSEV6TemporalReconstructionNet(**(model_config or {}))
    report = _evaluate_temporal(
        data_root, checkpoint, output,
        device_name=device_name, patch_size=patch_size,
        batch_size=batch_size, max_samples=max_samples, model=model,
    )
    report["engine"] = "PULSE DLSS V6 Astra Temporal — experimental"
    report["v6_temporal_adapter_version"] = 1
    report["spatial_architecture_version"] = 6
    report["deployment_status"] = "EXPERIMENTAL_TRAINING_ONLY"
    Path(output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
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
    report = evaluate(
        args.data, args.checkpoint, args.output,
        device_name=args.device, patch_size=args.patch_size,
        batch_size=args.batch_size, max_samples=args.max_samples,
        model_config=config,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_sample"}, indent=2))


if __name__ == "__main__":
    main()
