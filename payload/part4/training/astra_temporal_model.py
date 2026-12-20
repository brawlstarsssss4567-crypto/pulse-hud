"""Experimental temporal reconstruction branch for PULSE DLSS v5 Astra.

The existing PULSE x2 model remains the safe single-frame fallback. This module
adds an optional backward-warped history path with confidence and scene guides.
It is intentionally not wired into the production/mobile ABI until matching
sequence, motion and guide datasets have been audited and trained.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from astra_spatial_model import PULSEAstraSpatialReconstructionNet

ASTRA_TEMPORAL_ARCHITECTURE_VERSION = 2
SCENE_GUIDE_CHANNELS = 7  # depth(1) + view normals(3) + diffuse albedo(3)


class AstraTemporalResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 0.2 * self.layers(value)


class PULSEAstraTemporalReconstructionNet(nn.Module):
    """Single-frame x2 reconstruction plus optional motion-compensated history.

    Inputs use the following conventions:
    - current_lr / previous_lr: NCHW RGB tensors with equal shape and values [0, 1].
    - backward_flow: N2HW displacement in low-resolution pixels. At output/current
      pixel (x,y), the vector points to the sampling location in previous_lr.
    - motion_confidence: N1HW visibility/reliability in [0, 1].
    - scene_guides: N7HW = normalized depth, view-space normal XYZ, diffuse albedo RGB.

    With no previous frame and no flow, the module is exactly the existing spatial
    model. The temporal residual head starts at zero, preserving that identity
    even when temporal inputs are supplied before training.
    """

    def __init__(
        self,
        spatial_model: nn.Module | None = None,
        *,
        channels: int = 48,
        blocks: int = 4,
        max_motion_pixels: float = 64.0,
    ) -> None:
        super().__init__()
        if channels < 8 or blocks < 1:
            raise ValueError("channels must be >= 8 and blocks must be positive.")
        if not math.isfinite(float(max_motion_pixels)) or not 0.0 < max_motion_pixels <= 512.0:
            raise ValueError("max_motion_pixels must be finite and in (0, 512].")

        self.spatial_model = spatial_model or PULSEAstraSpatialReconstructionNet()
        self.max_motion_pixels = float(max_motion_pixels)
        self.gradient_checkpointing = False
        spatial_config = getattr(self.spatial_model, "architecture_config", None)
        self.architecture_config = {
            "temporal_channels": int(channels),
            "temporal_blocks": int(blocks),
            "max_motion_pixels": self.max_motion_pixels,
            "spatial_model": type(self.spatial_model).__name__,
            "spatial_config": dict(spatial_config) if isinstance(spatial_config, dict) else None,
        }

        # Current RGB + warped history RGB + XY motion + confidence + 7 scene guides.
        self.temporal_stem = nn.Sequential(
            nn.Conv2d(3 + 3 + 2 + 1 + SCENE_GUIDE_CHANNELS, channels, 3, padding=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
        )
        self.temporal_body = nn.Sequential(
            *(AstraTemporalResidualBlock(channels) for _ in range(blocks))
        )
        self.temporal_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(4, channels // 8), 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
            nn.Conv2d(max(4, channels // 8), channels, 1),
            nn.Sigmoid(),
        )
        self.temporal_upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
        )
        self.temporal_refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        # Zero initialization guarantees exact spatial fallback before training.
        nn.init.zeros_(self.temporal_refine[-1].weight)
        nn.init.zeros_(self.temporal_refine[-1].bias)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)
        setter = getattr(self.spatial_model, "set_gradient_checkpointing", None)
        if callable(setter):
            setter(bool(enabled))

    @staticmethod
    def _validate_rgb(name: str, tensor: torch.Tensor) -> None:
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4 or tensor.shape[1] != 3:
            raise ValueError(f"{name} must be an NCHW RGB tensor.")
        if tensor.shape[-2] < 1 or tensor.shape[-1] < 1:
            raise ValueError(f"{name} dimensions must be positive.")
        if not tensor.is_floating_point():
            raise ValueError(f"{name} must use a floating-point dtype.")
        # Dataset files are fully checked by the temporal auditor. Avoid a
        # CUDA-to-CPU synchronization in every forward call; CPU smoke tests
        # still fail fast on malformed tensors.
        if tensor.device.type == "cpu" and not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values.")

    @staticmethod
    def _base_grid(
        batch: int,
        height: int,
        width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        y = (
            torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
            if height > 1 else torch.zeros(1, device=device, dtype=dtype)
        )
        x = (
            torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
            if width > 1 else torch.zeros(1, device=device, dtype=dtype)
        )
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)

    @classmethod
    def warp_previous(
        cls,
        previous_lr: torch.Tensor,
        backward_flow: torch.Tensor,
    ) -> torch.Tensor:
        """Warp previous_lr into current-frame coordinates using pixel-unit flow."""
        cls._validate_rgb("previous_lr", previous_lr)
        if (
            backward_flow.ndim != 4
            or backward_flow.shape[1] != 2
            or backward_flow.shape[0] != previous_lr.shape[0]
            or backward_flow.shape[-2:] != previous_lr.shape[-2:]
        ):
            raise ValueError("backward_flow must be an N2HW tensor matching previous_lr.")
        if not backward_flow.is_floating_point():
            raise ValueError("backward_flow must contain floating-point values.")
        if backward_flow.device.type == "cpu" and not torch.isfinite(backward_flow).all():
            raise ValueError("backward_flow contains non-finite values.")
        if backward_flow.device != previous_lr.device:
            raise ValueError("backward_flow and previous_lr must be on the same device.")

        batch, _, height, width = previous_lr.shape
        grid_dtype = torch.float32 if previous_lr.dtype in (torch.float16, torch.bfloat16) else previous_lr.dtype
        base = cls._base_grid(
            batch, height, width, device=previous_lr.device, dtype=grid_dtype
        )
        flow = backward_flow.to(dtype=grid_dtype)
        scale_x = 2.0 / max(width - 1, 1)
        scale_y = 2.0 / max(height - 1, 1)
        displacement = torch.stack(
            (flow[:, 0] * scale_x, flow[:, 1] * scale_y),
            dim=-1,
        )
        grid = base + displacement
        warped = F.grid_sample(
            previous_lr.to(dtype=grid_dtype),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return warped.to(dtype=previous_lr.dtype)

    def forward_with_aux(
        self,
        current_lr: torch.Tensor,
        previous_lr: torch.Tensor | None = None,
        backward_flow: torch.Tensor | None = None,
        motion_confidence: torch.Tensor | None = None,
        scene_guides: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self._validate_rgb("current_lr", current_lr)
        spatial = self.spatial_model(current_lr)
        expected_spatial_shape = (
            current_lr.shape[0],
            3,
            current_lr.shape[-2] * 2,
            current_lr.shape[-1] * 2,
        )
        if not isinstance(spatial, torch.Tensor) or tuple(spatial.shape) != expected_spatial_shape:
            raise ValueError(
                "spatial_model must return an NCHW RGB tensor at exactly 2x input resolution."
            )
        if spatial.device != current_lr.device or not spatial.is_floating_point():
            raise ValueError("spatial_model output must be floating point and on the current_lr device.")

        if previous_lr is None and backward_flow is None:
            if motion_confidence is not None or scene_guides is not None:
                raise ValueError("Temporal confidence/guides require previous_lr and backward_flow.")
            zeros = spatial.new_zeros((spatial.shape[0], 3, *spatial.shape[-2:]))
            confidence_out = spatial.new_zeros((spatial.shape[0], 1, *spatial.shape[-2:]))
            return {
                "prediction": spatial,
                "spatial_prediction": spatial,
                "warped_previous": zeros,
                "temporal_residual": zeros,
                "motion_confidence": confidence_out,
            }

        if previous_lr is None or backward_flow is None:
            raise ValueError("previous_lr and backward_flow must either both be provided or both be omitted.")
        self._validate_rgb("previous_lr", previous_lr)
        if previous_lr.shape != current_lr.shape:
            raise ValueError("previous_lr must have the same shape as current_lr.")
        if previous_lr.device != current_lr.device:
            raise ValueError("previous_lr and current_lr must be on the same device.")

        batch, _, height, width = current_lr.shape
        if backward_flow.shape != (batch, 2, height, width):
            raise ValueError("backward_flow must have shape [N, 2, H, W].")
        if backward_flow.device != current_lr.device:
            raise ValueError("backward_flow and current_lr must be on the same device.")
        if motion_confidence is None:
            confidence = current_lr.new_ones((batch, 1, height, width))
        else:
            if motion_confidence.shape != (batch, 1, height, width):
                raise ValueError("motion_confidence must have shape [N, 1, H, W].")
            if motion_confidence.device != current_lr.device or not motion_confidence.is_floating_point():
                raise ValueError("motion_confidence must be floating point and on the current_lr device.")
            if motion_confidence.device.type == "cpu":
                if not torch.isfinite(motion_confidence).all():
                    raise ValueError("motion_confidence contains non-finite values.")
                if bool(((motion_confidence < 0) | (motion_confidence > 1)).any()):
                    raise ValueError("motion_confidence values must be in [0, 1].")
            confidence = motion_confidence.to(dtype=current_lr.dtype)

        if scene_guides is None:
            guides = current_lr.new_zeros((batch, SCENE_GUIDE_CHANNELS, height, width))
        else:
            if scene_guides.shape != (batch, SCENE_GUIDE_CHANNELS, height, width):
                raise ValueError(
                    "scene_guides must be [N, 7, H, W]: depth, view-normal XYZ, diffuse albedo RGB."
                )
            if scene_guides.device != current_lr.device or not scene_guides.is_floating_point():
                raise ValueError("scene_guides must be floating point and on the current_lr device.")
            if scene_guides.device.type == "cpu" and not torch.isfinite(scene_guides).all():
                raise ValueError("scene_guides contains non-finite values.")
            guides = scene_guides.to(dtype=current_lr.dtype)

        bounded_flow = backward_flow.to(dtype=current_lr.dtype).clamp(
            -self.max_motion_pixels, self.max_motion_pixels
        )
        warped = self.warp_previous(previous_lr, bounded_flow)
        normalized_flow = bounded_flow / self.max_motion_pixels
        temporal_input = torch.cat(
            (current_lr, warped, normalized_flow, confidence, guides),
            dim=1,
        )
        features = self.temporal_stem(temporal_input)
        if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
            features = checkpoint(self.temporal_body, features, use_reentrant=False)
        else:
            features = self.temporal_body(features)
        features = features * (2.0 * self.temporal_attention(features))
        features = self.temporal_upsample(features)
        residual = 0.05 * torch.tanh(self.temporal_refine(features))
        confidence_out = F.interpolate(
            confidence, size=spatial.shape[-2:], mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        residual = residual * confidence_out
        prediction = (spatial + residual).clamp(0.0, 1.0)

        return {
            "prediction": prediction,
            "spatial_prediction": spatial,
            "warped_previous": warped,
            "temporal_residual": residual,
            "motion_confidence": confidence_out,
        }

    def forward(
        self,
        current_lr: torch.Tensor,
        previous_lr: torch.Tensor | None = None,
        backward_flow: torch.Tensor | None = None,
        motion_confidence: torch.Tensor | None = None,
        scene_guides: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_aux(
            current_lr,
            previous_lr,
            backward_flow,
            motion_confidence,
            scene_guides,
        )["prediction"]
