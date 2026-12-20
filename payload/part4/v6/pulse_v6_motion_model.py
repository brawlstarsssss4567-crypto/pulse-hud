"""V6-facing adapter for motion-compensated neural frame generation."""
from __future__ import annotations

import torch

from frame_interpolation_model import FRAMEGEN_ARCHITECTURE_VERSION, PULSEFrameInterpolationNet

PULSE_V6_MOTION_ADAPTER_VERSION = 1


class PULSEV6MotionEngineNet(PULSEFrameInterpolationNet):
    """Two endpoint frames to one synthesized intermediate RGB frame.

    This adapter retains the audited FrameGen v2 model graph and tensor ABI.
    It is experimental until trained on diverse licensed sequences and shown
    to beat linear interpolation on independent moving-region benchmarks.
    """

    def __init__(
        self,
        channels: int = 32,
        blocks: int = 6,
        max_motion_pixels: float = 24.0,
    ) -> None:
        super().__init__(
            channels=channels,
            blocks=blocks,
            max_motion_pixels=max_motion_pixels,
        )
        self.architecture_config = {
            "adapter_version": PULSE_V6_MOTION_ADAPTER_VERSION,
            "base_architecture_version": FRAMEGEN_ARCHITECTURE_VERSION,
            "track": "frame_generation",
            "input_abi": "NCHW_RGB_ENDPOINT_PAIR_SAME_SIZE",
            "output_abi": "NCHW_RGB_MIDDLE_FRAME",
            "motion_head": "quarter_resolution_bidirectional_flow_and_visibility",
        }

    @staticmethod
    def _validate_endpoint(name: str, value: torch.Tensor) -> None:
        if not isinstance(value, torch.Tensor) or value.ndim != 4:
            raise ValueError(f"{name} must be an NCHW tensor.")
        if value.shape[1] != 3 or value.shape[-2] < 4 or value.shape[-1] < 4:
            raise ValueError(f"{name} must be an RGB frame at least 4x4.")
        if not value.is_floating_point():
            raise ValueError(f"{name} must use floating-point tensors.")
        if value.device.type == "cpu" and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} contains NaN or infinity.")

    def forward_with_motion(
        self,
        frame0: torch.Tensor,
        frame2: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._validate_endpoint("frame0", frame0)
        self._validate_endpoint("frame2", frame2)
        if frame0.shape != frame2.shape:
            raise ValueError("V6 Motion Engine endpoints must have identical dimensions.")
        if frame0.device != frame2.device:
            raise ValueError("V6 Motion Engine endpoints must be on the same device.")
        return super().forward_with_motion(frame0, frame2)
