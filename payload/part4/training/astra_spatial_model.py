"""PULSE DLSS v5 Astra spatial x2 reconstruction backbone."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

# Checkpoint schema 6 identifies the full-backbone-compatible Astra V5.1 layout.
ASTRA_SPATIAL_ARCHITECTURE_VERSION = 6


class FixedFrequencyStem(nn.Module):
    """Expose stable RGB edge and Laplacian cues."""

    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ) / 8.0
        sobel_y = sobel_x.t().contiguous()
        laplacian = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        ) / 4.0
        kernels = torch.stack((sobel_x, sobel_y, laplacian), dim=0).unsqueeze(1)
        self.register_buffer("kernels", kernels.repeat(3, 1, 1, 1), persistent=False)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Astra spatial model expects NCHW RGB input.")
        if rgb.shape[-2] < 1 or rgb.shape[-1] < 1:
            raise ValueError("Astra spatial model input dimensions must be positive.")
        padded = F.pad(rgb, (1, 1, 1, 1), mode="replicate")
        edges = F.conv2d(padded, self.kernels.to(dtype=rgb.dtype), groups=3)
        return torch.cat((rgb, edges), dim=1)


class AstraChannelGate(nn.Module):
    """Identity-initialized channel recalibration."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.activation = nn.LeakyReLU(0.1, inplace=False)
        self.expand = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        logits = self.expand(self.activation(self.reduce(self.pool(value))))
        return value * (2.0 * torch.sigmoid(logits))


class AstraResidualDenseBlock(nn.Module):
    """Dense local feature extraction with gated residual correction."""

    def __init__(self, channels: int, growth_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, growth_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels + growth_channels, growth_channels, 3, padding=1)
        self.fusion = nn.Conv2d(channels + 2 * growth_channels, channels, 1)
        self.activation = nn.LeakyReLU(0.1, inplace=False)
        self.gate = AstraChannelGate(channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        first = self.activation(self.conv1(value))
        second = self.activation(self.conv2(torch.cat((value, first), dim=1)))
        fused = self.fusion(torch.cat((value, first, second), dim=1))
        return value + 0.2 * self.gate(fused)


class AdaptiveReceptiveField(nn.Module):
    """Select a weighted mixture of local, medium and broad depthwise context."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=3,
                    padding=dilation,
                    dilation=dilation,
                    groups=channels,
                ),
                nn.LeakyReLU(0.1, inplace=False),
            )
            for dilation in (1, 2, 3)
        )
        hidden = max(4, channels // 8)
        self.selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(hidden, len(self.branches), 1),
        )
        nn.init.zeros_(self.selector[-1].weight)
        nn.init.zeros_(self.selector[-1].bias)
        self.fusion = nn.Conv2d(channels * len(self.branches), channels, 1)

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # A zero-initialized selector produces unit weights, preserving the
        # pretrained V4 concatenation/fusion path at warm-start time.
        weights = torch.softmax(self.selector(value), dim=1) * len(self.branches)
        weighted_branches = [
            branch(value) * weights[:, index:index + 1]
            for index, branch in enumerate(self.branches)
        ]
        mixed = self.fusion(torch.cat(weighted_branches, dim=1))
        return value + 0.2 * mixed, weights


class AstraCrossScaleContext(nn.Module):
    """Combine fine detail with half-, quarter- and global-resolution context."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.local = AdaptiveReceptiveField(channels)
        self.half_context = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.LeakyReLU(0.1, inplace=False),
        )
        self.quarter_context = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.LeakyReLU(0.1, inplace=False),
        )
        self.global_projection = nn.Conv2d(channels, channels, 1)
        self.fusion = nn.Conv2d(channels * 4, channels, 1)
        self.attention = AstraChannelGate(channels)

    @staticmethod
    def _pooled(value: torch.Tensor, divisor: int, projection: nn.Module) -> torch.Tensor:
        height, width = value.shape[-2:]
        size = (
            max(1, (height + divisor - 1) // divisor),
            max(1, (width + divisor - 1) // divisor),
        )
        features = projection(F.adaptive_avg_pool2d(value, size))
        return F.interpolate(features, size=(height, width), mode="bilinear", align_corners=False)

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = value.shape[-2:]
        local, receptive_weights = self.local(value)
        half = self._pooled(value, 2, self.half_context)
        quarter = self._pooled(value, 4, self.quarter_context)
        global_context = self.global_projection(
            F.adaptive_avg_pool2d(value, 1)
        ).expand(-1, -1, height, width)
        fused = self.fusion(torch.cat((local, half, quarter, global_context), dim=1))
        return self.attention(value + 0.1 * fused), receptive_weights


class PULSEAstraSpatialReconstructionNet(nn.Module):
    """Frequency-guided, multi-scale, adaptive-receptive-field x2 reconstruction.

    Public ABI: NCHW RGB input at arbitrary positive HxW -> NCHW RGB output at
    2Hx2W. A zero-initialized residual head preserves exact bicubic identity at
    initialization, so untrained v5 does not inject random texture.
    """

    def __init__(
        self,
        channels: int = 48,
        groups: int = 4,
        blocks_per_group: int = 3,
        growth_channels: int = 24,
    ) -> None:
        super().__init__()
        if channels < 8 or groups < 2 or blocks_per_group < 1 or growth_channels < 4:
            raise ValueError("Invalid Astra spatial model capacity configuration.")
        self.architecture_config = {
            "channels": int(channels),
            "groups": int(groups),
            "blocks_per_group": int(blocks_per_group),
            "growth_channels": int(growth_channels),
        }
        self.frequency = FixedFrequencyStem()
        self.stem = nn.Conv2d(12, channels, 3, padding=1)
        self.shallow = nn.Conv2d(channels, channels, 3, padding=1)
        self.groups = nn.ModuleList(
            nn.Sequential(
                *(AstraResidualDenseBlock(channels, growth_channels) for _ in range(blocks_per_group)),
                nn.Identity(),
            )
            for _ in range(groups)
        )
        self.group_fusion = nn.Conv2d(channels * groups, channels, 1)
        self.context = AstraCrossScaleContext(channels)
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.1, inplace=False),
        )
        # Keep the pretrained V4 refinement operator directly transferable.
        self.refine = nn.Conv2d(channels, channels, 3, padding=1)
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        self.gradient_checkpointing = False
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)

    def forward_with_aux(self, low_resolution: torch.Tensor) -> dict[str, torch.Tensor]:
        if low_resolution.ndim != 4 or low_resolution.shape[1] != 3:
            raise ValueError("Astra spatial model expects NCHW RGB input.")
        if low_resolution.shape[-2] < 1 or low_resolution.shape[-1] < 1:
            raise ValueError("Astra spatial model input dimensions must be positive.")

        base = F.interpolate(
            low_resolution,
            scale_factor=2.0,
            mode="bicubic",
            align_corners=False,
        )
        shallow = F.leaky_relu(
            self.stem(self.frequency(low_resolution)),
            negative_slope=0.1,
        )
        shallow = F.leaky_relu(self.shallow(shallow), negative_slope=0.1)
        features = shallow
        snapshots = []
        for group in self.groups:
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                features = checkpoint(group, features, use_reentrant=False)
            else:
                features = group(features)
            snapshots.append(features)

        fused = self.group_fusion(torch.cat(snapshots, dim=1))
        context, receptive_weights = self.context(fused)
        features = shallow + self.body_tail(context)
        features = self.upsample(features)
        # Match the V4 refinement activation exactly; the convolution weights
        # are transferred from V4, while this functional activation adds no
        # extra module or parameter to the mobile inference graph.
        features = F.leaky_relu(self.refine(features), negative_slope=0.1)
        residual = 0.1 * self.output(features)
        prediction = torch.clamp(base + residual, 0.0, 1.0)
        return {
            "prediction": prediction,
            "bicubic_base": base,
            "residual": residual,
            "receptive_field_weights": receptive_weights,
        }

    def forward(self, low_resolution: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(low_resolution)["prediction"]
