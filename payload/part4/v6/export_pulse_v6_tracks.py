"""Export V6 Temporal, Neural RTX and Motion models to checked ONNX bundles.

Spatial V6 export is handled by training/export_model.py. This tool covers the
three non-spatial tracks with explicit input ABIs, SHA-256 hashes, ONNX checker
validation and PyTorch-vs-ONNX Runtime CPU parity. It does not sign models or
claim Android device/GPU support.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from pulse_v6_motion_model import PULSEV6MotionEngineNet, PULSE_V6_MOTION_ADAPTER_VERSION
from pulse_v6_rtx_model import PULSEV6NeuralRTXNet, PULSE_V6_RTX_ADAPTER_VERSION
from pulse_v6_temporal_model import PULSEV6TemporalReconstructionNet, PULSE_V6_TEMPORAL_ADAPTER_VERSION


EXPORTER_VERSION = "pulse-v6-multi-track-onnx/1.1-gather-warp"
DEFAULT_OPSET = 17
DEFAULT_TOLERANCE = 5e-4

def _bilinear_warp_border(frame: torch.Tensor, flow_pixels: torch.Tensor) -> torch.Tensor:
    """Gather-based equivalent of grid_sample(bilinear, border, align_corners=True).

    Gather/GatherElements are supported by the CPU ONNX Runtime provider used
    in Android-compatible export validation, unlike GridSample on some ORT builds.
    Flow is expressed in pixel units with target-to-source XY displacement.
    """
    if frame.ndim != 4 or flow_pixels.ndim != 4 or flow_pixels.shape[1] != 2:
        raise ValueError("Bilinear warp requires NCHW frames and N2HW pixel flow.")
    batch, channels, height, width = frame.shape
    if tuple(flow_pixels.shape) != (batch, 2, height, width):
        raise ValueError("Bilinear warp flow must match the source frame dimensions.")
    dtype = frame.dtype
    device = frame.device
    x_base = torch.arange(width, device=device, dtype=dtype).view(1, 1, width).expand(batch, height, width)
    y_base = torch.arange(height, device=device, dtype=dtype).view(1, height, 1).expand(batch, height, width)
    x = (x_base + flow_pixels[:, 0].to(dtype=dtype)).clamp(0.0, float(width - 1))
    y = (y_base + flow_pixels[:, 1].to(dtype=dtype)).clamp(0.0, float(height - 1))
    x0 = torch.floor(x).to(torch.int64)
    y0 = torch.floor(y).to(torch.int64)
    x1 = torch.clamp(x0 + 1, max=width - 1)
    y1 = torch.clamp(y0 + 1, max=height - 1)
    wx = (x - x0.to(dtype=dtype)).unsqueeze(1)
    wy = (y - y0.to(dtype=dtype)).unsqueeze(1)

    flattened = frame.reshape(batch, channels, height * width)

    def sample(ix: torch.Tensor, iy: torch.Tensor) -> torch.Tensor:
        linear = (iy * width + ix).reshape(batch, 1, height * width)
        indices = linear.expand(batch, channels, height * width)
        return torch.gather(flattened, 2, indices).reshape(batch, channels, height, width)

    top_left = sample(x0, y0)
    top_right = sample(x1, y0)
    bottom_left = sample(x0, y1)
    bottom_right = sample(x1, y1)
    top = top_left * (1.0 - wx) + top_right * wx
    bottom = bottom_left * (1.0 - wx) + bottom_right * wx
    return top * (1.0 - wy) + bottom * wy


class _TemporalOnnxCompatibleNet(PULSEV6TemporalReconstructionNet):
    @classmethod
    def warp_previous(cls, previous_lr: torch.Tensor, backward_flow: torch.Tensor) -> torch.Tensor:
        return _bilinear_warp_border(previous_lr, backward_flow)


class _MotionOnnxCompatibleNet(PULSEV6MotionEngineNet):
    @staticmethod
    def _warp(frame: torch.Tensor, flow_pixels: torch.Tensor) -> torch.Tensor:
        return _bilinear_warp_border(frame, flow_pixels)



class _TemporalExportWrapper(nn.Module):
    def __init__(self, model: PULSEV6TemporalReconstructionNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        current_lr: torch.Tensor,
        previous_lr: torch.Tensor,
        backward_flow: torch.Tensor,
        motion_confidence: torch.Tensor,
        scene_guides: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            current_lr,
            previous_lr,
            backward_flow,
            motion_confidence,
            scene_guides,
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_state_dict(model: nn.Module, checkpoint: Path) -> None:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    elif isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Checkpoint does not contain a model state dictionary: {checkpoint}")
    try:
        model.load_state_dict(payload, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint architecture does not match {type(model).__name__}: {error}") from error


def _example_inputs(track: str, *, seed: int = 20261220) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rand = lambda shape: torch.rand(shape, generator=generator, dtype=torch.float32)
    if track == "temporal_sr":
        return (
            rand((1, 3, 64, 64)),
            rand((1, 3, 64, 64)),
            torch.zeros((1, 2, 64, 64), dtype=torch.float32),
            torch.ones((1, 1, 64, 64), dtype=torch.float32),
            rand((1, 7, 64, 64)),
        )
    if track == "rtx_denoise":
        guides = rand((1, 10, 64, 64))
        guides[:, 4:7] = guides[:, 4:7] * 2.0 - 1.0
        return (guides,)
    if track == "frame_generation":
        return (rand((1, 3, 128, 128)), rand((1, 3, 128, 128)))
    raise ValueError(f"Unknown V6 export track: {track}")


def _track_spec(track: str, model_config: Mapping[str, Any]) -> tuple[nn.Module, nn.Module, tuple[str, ...], tuple[str, ...], dict[str, list[int]]]:
    if track == "temporal_sr":
        model = _TemporalOnnxCompatibleNet(**dict(model_config))
        wrapper = _TemporalExportWrapper(model)
        input_names = (
            "current_lr_rgb",
            "previous_lr_rgb",
            "backward_flow_xy",
            "motion_confidence",
            "scene_guides_depth_normals_albedo",
        )
        output_names = ("temporal_sr_rgb",)
        input_shapes = {
            "current_lr_rgb": [1, 3, 64, 64],
            "previous_lr_rgb": [1, 3, 64, 64],
            "backward_flow_xy": [1, 2, 64, 64],
            "motion_confidence": [1, 1, 64, 64],
            "scene_guides_depth_normals_albedo": [1, 7, 64, 64],
        }
    elif track == "rtx_denoise":
        model = PULSEV6NeuralRTXNet(**dict(model_config))
        wrapper = model
        input_names = ("noisy_radiance_depth_normals_albedo",)
        output_names = ("denoised_linear_rgb",)
        input_shapes = {"noisy_radiance_depth_normals_albedo": [1, 10, 64, 64]}
    elif track == "frame_generation":
        model = _MotionOnnxCompatibleNet(**dict(model_config))
        wrapper = model
        input_names = ("frame0_rgb", "frame2_rgb")
        output_names = ("intermediate_frame_rgb",)
        input_shapes = {
            "frame0_rgb": [1, 3, 128, 128],
            "frame2_rgb": [1, 3, 128, 128],
        }
    else:
        raise ValueError(f"Unknown V6 export track: {track}")
    return model, wrapper, input_names, output_names, input_shapes


def export_track(
    track: str,
    checkpoint: Path,
    output_dir: Path,
    *,
    model_config: Mapping[str, Any] | None = None,
    opset: int = DEFAULT_OPSET,
    tolerance: float = DEFAULT_TOLERANCE,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Export one trained V6 model and reject the bundle if ONNX parity fails."""
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("The V6 multi-track exporter requires onnx and onnxruntime.") from error

    if opset < 17:
        raise ValueError("V6 multi-input Android export requires ONNX opset 17 or newer.")
    if not math.isfinite(float(tolerance)) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = dict(model_config or {})
    model, wrapper, input_names, output_names, input_shapes = _track_spec(track, config)
    _load_state_dict(model, Path(checkpoint))
    model.cpu().eval()
    wrapper.cpu().eval()
    example_inputs = _example_inputs(track, seed=seed)
    onnx_path = output_dir / f"pulse_v6_{track}.onnx"

    # Keep the exported spatial dimensions and batch size static. V6 spatial
    # contains adaptive pyramid pooling whose output sizes depend on H/W; the
    # legacy ONNX exporter cannot express that dynamic output-size dependency.
    # The mobile ABI uses batch=1 and explicit tensor sizes per model manifest.
    torch.onnx.export(
        wrapper,
        example_inputs if len(example_inputs) > 1 else example_inputs[0],
        str(onnx_path),
        opset_version=opset,
        input_names=list(input_names),
        output_names=list(output_names),
        do_constant_folding=True,
    )
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)

    expected_model = model
    with torch.inference_mode():
        if track == "temporal_sr":
            expected = expected_model(*example_inputs).detach().cpu().numpy()
        elif track == "rtx_denoise":
            expected = expected_model(example_inputs[0]).detach().cpu().numpy()
        else:
            expected = expected_model(*example_inputs).detach().cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feeds = {name: value.detach().cpu().numpy() for name, value in zip(input_names, example_inputs)}
    actual = session.run(list(output_names), feeds)[0]
    if actual.shape != expected.shape:
        raise RuntimeError(
            f"{track} ONNX output shape mismatch: expected {expected.shape}, got {actual.shape}."
        )
    if not np.isfinite(actual).all():
        raise RuntimeError(f"{track} ONNX output contains NaN or infinity.")
    max_abs_error = float(np.max(np.abs(actual - expected)))
    mean_abs_error = float(np.mean(np.abs(actual - expected)))
    if max_abs_error > tolerance:
        raise RuntimeError(
            f"{track} ONNX parity failed: max_abs_error={max_abs_error:.8g} > {tolerance:.8g}."
        )

    adapter_version = {
        "temporal_sr": PULSE_V6_TEMPORAL_ADAPTER_VERSION,
        "rtx_denoise": PULSE_V6_RTX_ADAPTER_VERSION,
        "frame_generation": PULSE_V6_MOTION_ADAPTER_VERSION,
    }[track]
    model_ids = {
        "temporal_sr": "pulse.v6.temporal",
        "rtx_denoise": "pulse.v6.neural_rtx",
        "frame_generation": "pulse.v6.motion",
    }
    manifest = {
        "schema_version": 1,
        "exporter": EXPORTER_VERSION,
        "track": track,
        "model_id": model_ids[track],
        "architecture": {
            "temporal_sr": "PULSEV6TemporalReconstructionNet",
            "rtx_denoise": "PULSEV6NeuralRTXNet",
            "frame_generation": "PULSEV6MotionEngineNet",
        }[track],
        "spatial_architecture_version": 6,
        "adapter_version": adapter_version,
        "model_config": config,
        "onnx_file": onnx_path.name,
        "onnx_sha256": _sha256_file(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "checkpoint_sha256": _sha256_file(Path(checkpoint)),
        "opset_version": opset,
        "input_abi": {
            "names": list(input_names),
            "shapes": input_shapes,
            "batch_axis_dynamic": False,
        },
        "output_abi": {
            "names": list(output_names),
            "shape": list(actual.shape),
        },
        "parity": {
            "provider": "CPUExecutionProvider",
            "max_abs_error": max_abs_error,
            "mean_abs_error": mean_abs_error,
            "tolerance": tolerance,
            "passed": True,
        },
        "deployment_status": "EXPERIMENTAL_UNSIGNED",
        "quality_gate_status": "NOT_EVALUATED",
        "quality_gate": {
            "status": "NOT_EVALUATED",
            "required_independent_test_split": "test",
            "required_source_group_isolation": True,
        },
        "benchmark": {
            "independent": False,
            "split": "not_evaluated",
        },
        "source_split": {
            "verified": False,
            "fingerprint_sha256": "",
        },
        "limitations": [
            "CPU ONNX parity is not proof of NNAPI or Vulkan provider support",
            "model quality must be independently benchmarked before Android release",
            "the manifest is not signed; signing is a separate release-gated step",
        ],
    }
    manifest_path = output_dir / f"pulse_v6_{track}.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def export_all_tracks(
    checkpoints: Mapping[str, Path],
    output_dir: Path,
    *,
    model_configs: Mapping[str, Mapping[str, Any]] | None = None,
    opset: int = DEFAULT_OPSET,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    required = ("temporal_sr", "rtx_denoise", "frame_generation")
    missing = [track for track in required if track not in checkpoints]
    if missing:
        raise ValueError(f"Missing V6 checkpoints for tracks: {', '.join(missing)}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for track in required:
        results[track] = export_track(
            track,
            Path(checkpoints[track]),
            output_dir,
            model_config=(model_configs or {}).get(track),
            opset=opset,
            tolerance=tolerance,
        )
    bundle = {
        "schema_version": 1,
        "bundle_id": "pulse-v6-multi-track-experimental",
        "tracks": results,
        "deployment_status": "EXPERIMENTAL_UNSIGNED",
    }
    (output_dir / "pulse_v6_multi_track_bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal-checkpoint", type=Path, required=True)
    parser.add_argument("--rtx-checkpoint", type=Path, required=True)
    parser.add_argument("--motion-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporal-config", type=Path)
    parser.add_argument("--rtx-config", type=Path)
    parser.add_argument("--motion-config", type=Path)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args()
    def read_config(path: Path | None) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path else {}
    configs = {
        "temporal_sr": read_config(args.temporal_config),
        "rtx_denoise": read_config(args.rtx_config),
        "frame_generation": read_config(args.motion_config),
    }
    result = export_all_tracks(
        {
            "temporal_sr": args.temporal_checkpoint,
            "rtx_denoise": args.rtx_checkpoint,
            "frame_generation": args.motion_checkpoint,
        },
        args.output,
        model_configs=configs,
        opset=args.opset,
        tolerance=args.tolerance,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
