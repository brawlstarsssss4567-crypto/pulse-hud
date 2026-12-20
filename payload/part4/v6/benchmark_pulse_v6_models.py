"""CPU-only, checkpoint-backed latency benchmark for the four V6 research cores.

This measures Python/PyTorch CPU inference on the current runner. It is not an
Android/Vulkan/NNAPI benchmark and must never be reported as mobile performance.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

_TRAINING_ROOT = Path(__file__).resolve().parents[1] / "training"
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

from pulse_v6_spatial_model import PULSEV6SpatialNet
from pulse_v6_temporal_model import PULSEV6TemporalReconstructionNet
from pulse_v6_rtx_model import PULSEV6NeuralRTXNet
from pulse_v6_motion_model import PULSEV6MotionEngineNet


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("Cannot calculate percentile from an empty collection.")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one.")
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def summarize_latencies(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms or any(not math.isfinite(value) or value < 0 for value in samples_ms):
        raise ValueError("Latency samples must be non-empty, finite and non-negative.")
    return {
        "mean_ms": statistics.fmean(samples_ms),
        "p50_ms": percentile(samples_ms, 0.50),
        "p95_ms": percentile(samples_ms, 0.95),
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
    }


def _load_state(model: torch.nn.Module, path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required checkpoint does not exist: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {path.name} is not a plain model state_dict.")
    model.load_state_dict(state, strict=True)
    model.eval()
    return sha256_file(path)


def _benchmark(
    name: str,
    model: torch.nn.Module,
    invoke: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    checkpoint_sha256: str,
    input_shapes: dict[str, list[int]],
) -> dict[str, Any]:
    with torch.inference_mode():
        for _ in range(warmup):
            invoke()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(iterations):
            started = time.perf_counter()
            invoke()
            samples.append((time.perf_counter() - started) * 1000.0)
    result = {
        "core": name,
        "checkpoint_sha256": checkpoint_sha256,
        "input_shapes": input_shapes,
        "iterations": iterations,
        "warmup_iterations": warmup,
        **summarize_latencies(samples),
    }
    del model
    gc.collect()
    return result


def run_benchmark(
    *,
    spatial_checkpoint: Path,
    temporal_checkpoint: Path,
    rtx_checkpoint: Path,
    motion_checkpoint: Path,
    output: Path,
    warmup: int = 3,
    iterations: int = 10,
    threads: int = 2,
    seed: int = 20261220,
) -> dict[str, Any]:
    if warmup < 0 or iterations < 1 or threads < 1:
        raise ValueError("warmup must be non-negative; iterations and threads must be positive.")
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = torch.device("cpu")
    report_cores: list[dict[str, Any]] = []

    # Spatial SR: one 64x64 LR tile -> 128x128 RGB.
    spatial = PULSEV6SpatialNet().to(device)
    spatial_hash = _load_state(spatial, spatial_checkpoint)
    spatial_input = torch.rand(1, 3, 64, 64, device=device)
    report_cores.append(_benchmark(
        "Vision Core / Spatial x2", spatial,
        lambda: spatial(spatial_input),
        warmup=warmup, iterations=iterations,
        checkpoint_sha256=spatial_hash,
        input_shapes={"current_lr": list(spatial_input.shape)},
    ))

    # Temporal SR: aligned current/previous LR, backward flow, confidence and guides.
    temporal = PULSEV6TemporalReconstructionNet().to(device)
    temporal_hash = _load_state(temporal, temporal_checkpoint)
    temporal_inputs = {
        "current_lr": torch.rand(1, 3, 64, 64, device=device),
        "previous_lr": torch.rand(1, 3, 64, 64, device=device),
        "backward_flow": torch.zeros(1, 2, 64, 64, device=device),
        "motion_confidence": torch.ones(1, 1, 64, 64, device=device),
        "scene_guides": torch.zeros(1, 7, 64, 64, device=device),
    }
    report_cores.append(_benchmark(
        "Temporal Core", temporal,
        lambda: temporal(
            temporal_inputs["current_lr"],
            temporal_inputs["previous_lr"],
            temporal_inputs["backward_flow"],
            temporal_inputs["motion_confidence"],
            temporal_inputs["scene_guides"],
        ),
        warmup=warmup, iterations=iterations,
        checkpoint_sha256=temporal_hash,
        input_shapes={key: list(value.shape) for key, value in temporal_inputs.items()},
    ))

    # Neural RTX: noisy linear radiance + depth + normals + albedo, all 64x64.
    rtx = PULSEV6NeuralRTXNet().to(device)
    rtx_hash = _load_state(rtx, rtx_checkpoint)
    rtx_guides = torch.cat((
        torch.rand(1, 3, 64, 64, device=device),
        torch.rand(1, 1, 64, 64, device=device),
        torch.rand(1, 3, 64, 64, device=device) * 2.0 - 1.0,
        torch.rand(1, 3, 64, 64, device=device),
    ), dim=1)
    report_cores.append(_benchmark(
        "Neural RTX Denoiser", rtx,
        lambda: rtx(rtx_guides),
        warmup=warmup, iterations=iterations,
        checkpoint_sha256=rtx_hash,
        input_shapes={"rtx_guides": list(rtx_guides.shape)},
    ))

    # Motion Engine: two HR endpoints -> one intermediate frame.
    motion = PULSEV6MotionEngineNet().to(device)
    motion_hash = _load_state(motion, motion_checkpoint)
    frame0 = torch.rand(1, 3, 128, 128, device=device)
    frame2 = torch.rand(1, 3, 128, 128, device=device)
    report_cores.append(_benchmark(
        "Motion Engine / Frame Generation", motion,
        lambda: motion(frame0, frame2),
        warmup=warmup, iterations=iterations,
        checkpoint_sha256=motion_hash,
        input_shapes={"frame0": list(frame0.shape), "frame2": list(frame2.shape)},
    ))

    # Linux ru_maxrss is KiB; the workflow runs on Ubuntu.
    max_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    max_rss_mb = max_rss / 1024.0 if platform.system() == "Linux" else max_rss / (1024.0 * 1024.0)
    report = {
        "schema_version": 1,
        "benchmark_type": "checkpoint_backed_cpu_core_probe",
        "device": "cpu",
        "runner_platform": platform.platform(),
        "torch_version": torch.__version__,
        "threads": threads,
        "warmup_iterations": warmup,
        "measurement_iterations": iterations,
        "peak_process_rss_mb": max_rss_mb,
        "cores": report_cores,
        "deployment_status": "CPU_RESEARCH_ONLY",
        "android_performance_claim": False,
        "limitations": [
            "The inputs are shape-valid test tensors, not a game-renderer capture.",
            "CPU runner timings do not predict Android Vulkan, NNAPI, XNNPACK or GPU latency.",
            "Peak RSS is process-wide and is not an isolated per-model allocation measurement.",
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
    parser.add_argument("--spatial-checkpoint", type=Path, required=True)
    parser.add_argument("--temporal-checkpoint", type=Path, required=True)
    parser.add_argument("--rtx-checkpoint", type=Path, required=True)
    parser.add_argument("--motion-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    report = run_benchmark(
        spatial_checkpoint=args.spatial_checkpoint,
        temporal_checkpoint=args.temporal_checkpoint,
        rtx_checkpoint=args.rtx_checkpoint,
        motion_checkpoint=args.motion_checkpoint,
        output=args.output,
        warmup=args.warmup,
        iterations=args.iterations,
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
