#!/usr/bin/env python3
"""Motion-compensated neural middle-frame synthesis from licensed video triplets."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FRAMEGEN_ARCHITECTURE_VERSION = 2


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 0.2 * self.layers(value)


class PULSEFrameInterpolationNet(nn.Module):
    """Two RGB endpoint frames -> a motion-compensated RGB middle-frame estimate.

    A compact quarter-resolution motion head predicts target-to-endpoint sampling
    offsets and per-pixel visibility logits. The endpoints are backward-warped
    into the midpoint, visibility-weighted, and refined by a learned residual.
    Zero initialization keeps a new model at the stable linear-blend baseline.
    """

    def __init__(
        self,
        channels: int = 32,
        blocks: int = 6,
        max_motion_pixels: float = 24.0,
    ) -> None:
        super().__init__()
        if channels < 8 or blocks < 1:
            raise ValueError("channels must be >= 8 and blocks must be positive")
        if not 0.0 < float(max_motion_pixels) <= 128.0:
            raise ValueError("max_motion_pixels must be in (0, 128]")
        self.max_motion_pixels = float(max_motion_pixels)
        self.stem = nn.Conv2d(6, channels, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        # flow0 (x,y), flow1 (x,y), and two visibility logits.
        self.motion_head = nn.Conv2d(channels, 6, 3, padding=1)
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.motion_head.weight)
        nn.init.zeros_(self.motion_head.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _base_grid(batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype) if height > 1 else torch.zeros(1, device=device, dtype=dtype)
        x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype) if width > 1 else torch.zeros(1, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)

    @classmethod
    def _warp(cls, frame: torch.Tensor, flow_pixels: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = frame.shape
        grid = cls._base_grid(batch, height, width, frame.device, frame.dtype)
        scale_x = 2.0 / max(width - 1, 1)
        scale_y = 2.0 / max(height - 1, 1)
        displacement = torch.stack(
            (flow_pixels[:, 0] * scale_x, flow_pixels[:, 1] * scale_y),
            dim=-1,
        )
        return F.grid_sample(
            frame,
            grid + displacement,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward_with_motion(
        self, frame0: torch.Tensor, frame2: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if frame0.ndim != 4 or frame2.ndim != 4:
            raise ValueError("Frame inputs must be NCHW batches.")
        if frame0.shape != frame2.shape or frame0.shape[1] != 3:
            raise ValueError("Both inputs must have identical NCHW RGB shapes.")
        height, width = frame0.shape[-2:]
        if height < 1 or width < 1:
            raise ValueError("Frame dimensions must be positive.")

        # Estimate motion at quarter resolution to keep mobile inference bounded.
        low_height, low_width = max(1, (height + 3) // 4), max(1, (width + 3) // 4)
        pair = torch.cat((frame0, frame2), dim=1)
        pair_low = F.interpolate(pair, size=(low_height, low_width), mode="bilinear", align_corners=False)
        features = self.stem(pair_low)
        features = self.body(features)
        features = features + self.body_tail(features)

        motion_low = self.motion_head(features)
        motion_full = F.interpolate(
            motion_low, size=(height, width), mode="bilinear", align_corners=False
        )
        flow0 = torch.tanh(motion_full[:, 0:2]) * self.max_motion_pixels
        flow1 = torch.tanh(motion_full[:, 2:4]) * self.max_motion_pixels
        visibility = torch.softmax(motion_full[:, 4:6], dim=1)

        warped0 = self._warp(frame0, flow0)
        warped1 = self._warp(frame2, flow1)
        base = visibility[:, 0:1] * warped0 + visibility[:, 1:2] * warped1

        full_features = F.interpolate(
            features, size=(height, width), mode="bilinear", align_corners=False
        )
        residual = 0.05 * torch.tanh(self.output(full_features))
        prediction = (base + residual).clamp(0.0, 1.0)
        motion = {
            "flow_to_frame0": flow0,
            "flow_to_frame2": flow1,
            "visibility": visibility,
        }
        return prediction, motion

    def forward(self, frame0: torch.Tensor, frame2: torch.Tensor) -> torch.Tensor:
        prediction, _ = self.forward_with_motion(frame0, frame2)
        return prediction
