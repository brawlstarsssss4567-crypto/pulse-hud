"""PULSE x2 v5: unified frequency, dense, cross-scale and pyramid reconstruction."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MODEL_ARCHITECTURE_VERSION = 5


class FixedFrequencyFeatures(nn.Module):
    """Expose stable edge and Laplacian cues without changing the RGB input ABI."""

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
        # One X/Y/Laplacian triplet for each RGB input channel.
        self.register_buffer("kernels", kernels.repeat(3, 1, 1, 1), persistent=False)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Expected NCHW RGB input.")
        if rgb.shape[-2] < 1 or rgb.shape[-1] < 1:
            raise ValueError("Input image dimensions must be positive.")
        padded = F.pad(rgb, (1, 1, 1, 1), mode="replicate")
        edges = F.conv2d(padded, self.kernels.to(dtype=rgb.dtype), groups=3)
        return torch.cat((rgb, edges), dim=1)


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


class ChannelAttention(nn.Module):
    """Identity-initialized channel recalibration using global image context."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        if channels < 8 or reduction < 1:
            raise ValueError("channels must be >= 8 and reduction must be positive")
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.activation = nn.LeakyReLU(negative_slope=0.1, inplace=False)
        self.expand = nn.Conv2d(hidden, channels, 1)
        # 2 * sigmoid(0) == 1: a fresh model starts as an identity gate.
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        logits = self.expand(self.activation(self.reduce(self.pool(value))))
        return value * (2.0 * torch.sigmoid(logits))


class CrossScaleDetailFusion(nn.Module):
    """Fuse explicit high-frequency cues back into the learned feature trunk."""

    def __init__(self, channels: int = 48) -> None:
        super().__init__()
        if channels < 8:
            raise ValueError("channels must be >= 8")
        hidden = max(4, channels // 8)
        self.detail_projection = nn.Sequential(
            nn.Conv2d(9, channels, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        # 2 * sigmoid(0) == 1: the detail path starts neutrally gated.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, features: torch.Tensor, frequency_cues: torch.Tensor) -> torch.Tensor:
        if frequency_cues.ndim != 4 or frequency_cues.shape[1] != 9:
            raise ValueError("Expected nine Sobel/Laplacian frequency cue channels.")
        if features.shape[0] != frequency_cues.shape[0] or features.shape[-2:] != frequency_cues.shape[-2:]:
            raise ValueError("Feature and frequency cue shapes must align.")
        detail = self.detail_projection(frequency_cues)
        gate = 2.0 * torch.sigmoid(self.gate(features))
        return features + 0.1 * gate * detail


class AdaptiveStageFusion(nn.Module):
    """Select useful feature depth per spatial position instead of fixed concatenation."""

    def __init__(self, channels: int = 48, stages: int = 4) -> None:
        super().__init__()
        if channels < 8 or stages < 2:
            raise ValueError("channels must be >= 8 and stages must be >= 2")
        self.channels = channels
        self.stages = stages
        self.score = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, stage_features: list[torch.Tensor]) -> torch.Tensor:
        if len(stage_features) != self.stages:
            raise ValueError(f"Expected exactly {self.stages} feature stages.")
        reference_shape = stage_features[0].shape
        if reference_shape[1] != self.channels or any(
            item.shape != reference_shape for item in stage_features
        ):
            raise ValueError("All feature stages must have matching NCHW shapes.")
        stacked = torch.stack(stage_features, dim=1)
        logits = torch.stack([self.score(item) for item in stage_features], dim=1)
        weights = torch.softmax(logits, dim=1)
        return torch.sum(stacked * weights, dim=1)


class PooledGlobalAttention(nn.Module):
    """Low-cost multi-head spatial attention over a pooled token grid."""

    def __init__(self, channels: int = 48, heads: int = 4, grid_size: int = 8) -> None:
        super().__init__()
        if channels < 8 or heads < 1 or channels % heads:
            raise ValueError("channels must be >= 8 and divisible by heads")
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.grid_size = grid_size
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.projection = nn.Conv2d(channels, channels, kernel_size=1)
        # Exact identity at initialization; attention learns only when its
        # projection has acquired a useful residual during optimization.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4 or value.shape[1] != self.channels:
            raise ValueError("Expected NCHW features with the configured channel count.")
        height, width = value.shape[-2:]
        pooled_height = min(self.grid_size, height)
        pooled_width = min(self.grid_size, width)
        pooled = F.adaptive_avg_pool2d(value, (pooled_height, pooled_width))
        batch, _, _, _ = pooled.shape
        token_count = pooled_height * pooled_width
        qkv = self.qkv(pooled).reshape(
            batch, 3, self.heads, self.head_dim, token_count
        )
        query, key, content = qkv.unbind(dim=1)
        scores = torch.matmul(query.transpose(-2, -1), key) * (self.head_dim ** -0.5)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, content.transpose(-2, -1))
        attended = attended.transpose(-2, -1).reshape(
            batch, self.channels, pooled_height, pooled_width
        )
        attended = self.projection(attended)
        attended = F.interpolate(
            attended, size=(height, width), mode="bilinear", align_corners=False
        )
        return value + attended


class SpatialAttention(nn.Module):
    """Identity-initialized spatial mask complementary to channel attention."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd integer >= 3")
        self.projection = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2
        )
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4:
            raise ValueError("Expected NCHW feature tensor.")
        average = value.mean(dim=1, keepdim=True)
        maximum = value.amax(dim=1, keepdim=True)
        logits = self.projection(torch.cat((average, maximum), dim=1))
        return value * (2.0 * torch.sigmoid(logits))


class PyramidContextBlock(nn.Module):
    """Fuse local detail with half-, quarter- and whole-image context."""

    def __init__(self, channels: int = 48) -> None:
        super().__init__()
        if channels < 8:
            raise ValueError("channels must be >= 8")
        self.local = MultiScaleContextBlock(channels)
        self.half_scale = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
        )
        self.quarter_scale = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
        )
        self.global_projection = nn.Conv2d(channels, channels, 1)
        self.fusion = nn.Conv2d(channels * 4, channels, 1)
        self.attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()

    @staticmethod
    def _pooled_context(
        value: torch.Tensor,
        divisor: int,
        projection: nn.Module,
    ) -> torch.Tensor:
        height, width = value.shape[-2:]
        pooled_size = (
            max(1, (height + divisor - 1) // divisor),
            max(1, (width + divisor - 1) // divisor),
        )
        projected = projection(F.adaptive_avg_pool2d(value, pooled_size))
        return F.interpolate(
            projected,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        height, width = value.shape[-2:]
        local = self.local(value)
        half = self._pooled_context(value, 2, self.half_scale)
        quarter = self._pooled_context(value, 4, self.quarter_scale)
        global_context = self.global_projection(
            F.adaptive_avg_pool2d(value, output_size=1)
        ).expand(-1, -1, height, width)
        fused = self.fusion(torch.cat((local, half, quarter, global_context), dim=1))
        return self.spatial_attention(self.attention(value + 0.1 * fused))


class PULSEReconstructionNet(nn.Module):
    """Frequency-conditioned x2 reconstruction with hierarchical context.

    The external mobile ABI remains NCHW RGB 64x64 input to RGB 128x128 output.
    Internally, fixed Sobel/Laplacian features provide explicit detail cues;
    residual-dense blocks learn local texture; adaptive stage selection, pooled
    global attention, spatial/channel attention and a half/quarter/global pyramid
    restore broader context. The zero-initialized residual head keeps exact
    bicubic identity at initialization, so v5 cannot inject random detail. The unified trunk combines dense local learning, frequency cues, cross-scale detail fusion, pyramid context and channel attention.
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

        self.frequency_features = FixedFrequencyFeatures()
        self.stem = nn.Conv2d(12, channels, 3, padding=1)
        self.shallow = nn.Conv2d(channels, channels, 3, padding=1)
        self.body = nn.ModuleList(
            ResidualDenseBlock(channels, growth_channels) for _ in range(blocks)
        )
        self.stage_fusion = AdaptiveStageFusion(channels, stages=4)
        self.cross_scale_detail = CrossScaleDetailFusion(channels)
        self.context = PyramidContextBlock(channels)
        self.global_attention = PooledGlobalAttention(channels, heads=4, grid_size=8)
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

        frequency_input = self.frequency_features(low_resolution)
        features = F.leaky_relu(self.stem(frequency_input), negative_slope=0.1)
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

        fused = self.stage_fusion(stage_features)
        fused = self.cross_scale_detail(fused, frequency_input[:, 3:, :, :])
        fused = self.context(fused)
        fused = self.global_attention(fused)
        features = shallow_features + self.body_tail(fused)
        features = self.upsample(features)
        features = F.leaky_relu(self.refine(features), negative_slope=0.1)
        residual = 0.1 * self.output(features)
        return torch.clamp(base + residual, 0.0, 1.0)
