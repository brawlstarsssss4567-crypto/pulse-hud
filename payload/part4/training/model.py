"""PULSE x2 v3: multi-scale residual-dense reconstruction network."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MODEL_ARCHITECTURE_VERSION = 3


class ResidualDenseBlock(nn.Module):
    """Two-layer residual-dense block with local feature fusion."""

    def __init__(self, channels: int = 48, growth_channels: int = 24) -> None:
        super().__init__()
        if channels < 8 or growth_channels < 4:
            raise ValueError("channels must be >= 8 and growth_channels must be >= 4")
        self.convs = nn.ModuleList(
            (
                nn.Conv2d(channels, growth_channels, 3, padding=1),
                nn.Conv2d(channels + growth_channels, growth_channels, 3, padding=1),
            )
        )
        self.fusion = nn.Conv2d(channels + 2 * growth_channels, channels, 1)
        self.activation = nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        features = [value]
        for conv in self.convs:
            features.append(self.activation(conv(torch.cat(features, dim=1))))
        fused = self.fusion(torch.cat(features, dim=1))
        return value + 0.2 * fused


class MultiScaleContextBlock(nn.Module):
    """Low-cost depthwise context branches at three receptive-field scales."""

    def __init__(self, channels: int = 48) -> None:
        super().__init__()
        if channels < 8:
            raise ValueError("channels must be >= 8")
        self.branches = nn.ModuleList(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                groups=channels,
            )
            for dilation in (1, 2, 3)
        )
        self.fusion = nn.Conv2d(channels * len(self.branches), channels, 1)
        self.activation = nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        multi_scale = torch.cat(
            [self.activation(branch(value)) for branch in self.branches],
            dim=1,
        )
        return value + 0.2 * self.fusion(multi_scale)


class PULSEReconstructionNet(nn.Module):
    """NCHW RGB x2 model with dense feature reuse and multi-scale context.

    The output keeps the same mobile ABI as v2: one RGB 64x64 tile in and one
    RGB 128x128 tile out. A zero-initialized residual head preserves the exact
    bicubic baseline at initialization, while the trunk learns corrections.
    """

    def __init__(
        self,
        channels: int = 48,
        blocks: int = 12,
        growth_channels: int = 24,
    ) -> None:
        super().__init__()
        if channels < 8:
            raise ValueError("channels must be >= 8")
        if blocks < 4:
            raise ValueError("blocks must be >= 4 to provide four feature stages")
        if growth_channels < 4:
            raise ValueError("growth_channels must be >= 4")

        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.shallow = nn.Conv2d(channels, channels, 3, padding=1)
        self.body = nn.ModuleList(
            ResidualDenseBlock(channels, growth_channels) for _ in range(blocks)
        )
        self.feature_fusion = nn.Conv2d(channels * 4, channels, 1)
        self.context = MultiScaleContextBlock(channels)
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
        )
        self.refine = nn.Conv2d(channels, channels, 3, padding=1)
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        self.gradient_checkpointing = False

        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Recompute dense-block activations during backward to reduce training VRAM."""
        self.gradient_checkpointing = bool(enabled)

    def forward(self, low_resolution: torch.Tensor) -> torch.Tensor:
        if low_resolution.ndim != 4 or low_resolution.shape[1] != 3:
            raise ValueError("Expected NCHW RGB input.")
        if low_resolution.shape[-2] < 1 or low_resolution.shape[-1] < 1:
            raise ValueError("Input image dimensions must be positive.")

        base = F.interpolate(
            low_resolution,
            scale_factor=2.0,
            mode="bicubic",
            align_corners=False,
        )

        features = F.leaky_relu(self.stem(low_resolution), negative_slope=0.1)
        shallow_features = F.leaky_relu(self.shallow(features), negative_slope=0.1)

        # Four progressively deeper feature snapshots are fused globally.
        stage_ends = {
            ((stage + 1) * len(self.body) + 3) // 4
            for stage in range(4)
        }
        stage_features = []
        features = shallow_features
        for index, block in enumerate(self.body, start=1):
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                features = checkpoint(block, features, use_reentrant=False)
            else:
                features = block(features)
            if index in stage_ends:
                stage_features.append(features)

        fused = self.feature_fusion(torch.cat(stage_features, dim=1))
        fused = self.context(fused)
        features = shallow_features + self.body_tail(fused)
        features = self.upsample(features)
        features = F.leaky_relu(self.refine(features), negative_slope=0.1)
        residual = 0.1 * self.output(features)
        return torch.clamp(base + residual, 0.0, 1.0)
