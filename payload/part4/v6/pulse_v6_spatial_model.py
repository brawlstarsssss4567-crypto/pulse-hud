"""PULSE DLSS V6 Astra spatial x2 model.

V6 introduces explicit polyphase feature lifting, local window attention with
relative-position bias, gated spatial mixing, and a shared multi-scale pyramid.
It is an original research model; it does not contain NVIDIA DLSS weights.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


PULSE_V6_SPATIAL_ARCHITECTURE_VERSION = 6


class PolyphaseFeatureStem(nn.Module):
    """Lift the four sub-pixel phases into a full-resolution feature map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rgb_projection = nn.Conv2d(3, channels, 3, padding=1)
        self.phase_projection = nn.Conv2d(12, channels * 4, 3, padding=1)
        self.phase_fusion = nn.Conv2d(channels * 2, channels, 1)
        self.activation = nn.GELU()

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        height, width = rgb.shape[-2:]
        pad_h, pad_w = height % 2, width % 2
        padded = F.pad(rgb, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else rgb
        phases = F.pixel_unshuffle(padded, 2)
        phases = F.pixel_shuffle(self.phase_projection(phases), 2)
        phases = phases[..., :height, :width]
        direct = self.rgb_projection(rgb)
        return self.activation(self.phase_fusion(torch.cat((direct, phases), dim=1)))


class WindowSelfAttention(nn.Module):
    """Windowed multi-head self-attention with learned relative-position bias."""

    def __init__(self, channels: int, heads: int = 4, window_size: int = 8) -> None:
        super().__init__()
        if channels < 4 or heads < 1 or channels % heads:
            raise ValueError("channels must be divisible by a positive attention head count.")
        if window_size < 2:
            raise ValueError("window_size must be at least 2.")
        self.channels = int(channels)
        self.heads = int(heads)
        self.window_size = int(window_size)
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.projection = nn.Conv2d(channels, channels, 1)
        self.relative_bias = nn.Parameter(torch.zeros(heads, (2 * window_size - 1) ** 2))
        coordinates = torch.stack(
            torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij")
        )
        flattened = coordinates.flatten(1)
        relative = flattened[:, :, None] - flattened[:, None, :] + window_size - 1
        relative_index = relative[0] * (2 * window_size - 1) + relative[1]
        self.register_buffer("relative_index", relative_index.long(), persistent=True)
        nn.init.trunc_normal_(self.relative_bias, std=0.02)

    def _partition(self, value: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = value.shape
        window = self.window_size
        return (
            value.permute(0, 2, 3, 1)
            .reshape(batch, height // window, window, width // window, window, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, window * window, channels)
        )

    def _reverse(self, windows: torch.Tensor, batch: int, height: int, width: int) -> torch.Tensor:
        window = self.window_size
        return (
            windows.reshape(batch, height // window, width // window, window, window, self.channels)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(batch, self.channels, height, width)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = value.shape
        window = self.window_size
        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        qkv = self.qkv(value)
        if pad_h or pad_w:
            qkv = F.pad(qkv, (0, pad_w, 0, pad_h), mode="replicate")
        padded_h, padded_w = qkv.shape[-2:]
        query, key, content = (self._partition(part) for part in qkv.chunk(3, dim=1))
        token_count = window * window

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(-1, token_count, self.heads, self.head_dim).transpose(1, 2)

        query, key, content = split_heads(query), split_heads(key), split_heads(content)
        attention = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        bias = self.relative_bias[:, self.relative_index.reshape(-1)].reshape(
            self.heads, token_count, token_count
        )
        attention = torch.softmax(attention + bias.unsqueeze(0), dim=-1)
        mixed = torch.matmul(attention, content).transpose(1, 2).reshape(
            -1, token_count, self.channels
        )
        merged = self._reverse(mixed, batch, padded_h, padded_w)
        return self.projection(merged[..., :height, :width])


class GatedSpatialMixer(nn.Module):
    """NAF-style multiplicative channel mixing with a depthwise spatial filter."""

    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.expand = nn.Conv2d(channels, hidden * 2, 1)
        self.depthwise = nn.Conv2d(hidden, hidden, 5, padding=2, groups=hidden)
        self.project = nn.Conv2d(hidden, channels, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        first, second = self.expand(value).chunk(2, dim=1)
        return self.project(self.depthwise(F.silu(first) * second))


class PULSEV6HybridBlock(nn.Module):
    """Window attention plus a gated local mixer, both residual-scaled."""

    def __init__(self, channels: int, heads: int, window_size: int) -> None:
        super().__init__()
        self.norm_attention = nn.GroupNorm(1, channels)
        self.attention = WindowSelfAttention(channels, heads, window_size)
        self.norm_mixer = nn.GroupNorm(1, channels)
        self.mixer = GatedSpatialMixer(channels)
        self.attention_scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-3))
        self.mixer_scale = nn.Parameter(torch.full((1, channels, 1, 1), 1e-2))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value + self.attention_scale * self.attention(self.norm_attention(value))
        return value + self.mixer_scale * self.mixer(self.norm_mixer(value))


class PULSEV6MultiScalePyramid(nn.Module):
    """Fuse fine, half-, quarter- and global-context feature streams."""

    def __init__(self, channels: int) -> None:
        super().__init__()

        def branch() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(channels, channels, 5, padding=2, groups=channels),
                nn.Conv2d(channels, channels, 1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 1),
            )

        self.half_branch = branch()
        self.quarter_branch = branch()
        self.global_branch = nn.Conv2d(channels, channels, 1)
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.spatial_gate = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

    def _pool_project(self, value: torch.Tensor, divisor: int, branch: nn.Module) -> torch.Tensor:
        height, width = value.shape[-2:]
        size = (max(1, (height + divisor - 1) // divisor), max(1, (width + divisor - 1) // divisor))
        pooled = F.adaptive_avg_pool2d(value, size)
        return F.interpolate(branch(pooled), size=(height, width), mode="bilinear", align_corners=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        height, width = value.shape[-2:]
        half = self._pool_project(value, 2, self.half_branch)
        quarter = self._pool_project(value, 4, self.quarter_branch)
        global_context = self.global_branch(F.adaptive_avg_pool2d(value, 1)).expand(
            -1, -1, height, width
        )
        fused = self.fusion(torch.cat((value, half, quarter, global_context), dim=1))
        return value + 0.2 * torch.sigmoid(self.spatial_gate(fused)) * fused


class PULSEV6SpatialNet(nn.Module):
    """Polyphase + window-attention + multi-scale x2 image reconstruction.

    Input and output are NCHW RGB in [0, 1]. The network preserves the existing
    Android x2 tensor ABI while changing the internal architecture.
    """

    def __init__(
        self,
        channels: int = 48,
        depth: int = 4,
        heads: int = 4,
        window_size: int = 8,
    ) -> None:
        super().__init__()
        if channels < 8 or depth < 1 or heads < 1 or channels % heads:
            raise ValueError("Invalid PULSE V6 model capacity configuration.")
        if window_size < 2:
            raise ValueError("window_size must be at least 2.")
        self.architecture_config = {
            "channels": int(channels),
            "depth": int(depth),
            "heads": int(heads),
            "window_size": int(window_size),
        }
        self.stem = PolyphaseFeatureStem(channels)
        self.blocks = nn.ModuleList(
            PULSEV6HybridBlock(channels, heads, window_size) for _ in range(depth)
        )
        self.pyramid = PULSEV6MultiScalePyramid(channels)
        self.body_fusion = nn.Conv2d(channels * 2, channels, 1)
        self.up_project = nn.Conv2d(channels, channels * 4, 3, padding=1)
        self.high_resolution_refine = nn.Sequential(
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.rgb_residual_head = nn.Conv2d(channels, 3, 3, padding=1)
        self.detail_residual_head = nn.Conv2d(channels, 3, 3, padding=1)
        self.confidence_head = nn.Conv2d(channels, 1, 3, padding=1)
        self.gradient_checkpointing = False
        nn.init.normal_(self.rgb_residual_head.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.rgb_residual_head.bias)
        nn.init.normal_(self.detail_residual_head.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.detail_residual_head.bias)
        nn.init.zeros_(self.confidence_head.weight)
        nn.init.zeros_(self.confidence_head.bias)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)

    def forward_with_aux(self, low_resolution: torch.Tensor) -> dict[str, torch.Tensor]:
        if low_resolution.ndim != 4 or low_resolution.shape[1] != 3:
            raise ValueError("PULSE V6 expects NCHW RGB input.")
        if low_resolution.shape[-2] < 1 or low_resolution.shape[-1] < 1:
            raise ValueError("PULSE V6 input dimensions must be positive.")
        if not torch.is_floating_point(low_resolution):
            raise TypeError("PULSE V6 expects floating-point RGB tensors.")

        height, width = low_resolution.shape[-2:]
        base = F.interpolate(
            low_resolution,
            size=(height * 2, width * 2),
            mode="bicubic",
            align_corners=False,
        ).clamp(0.0, 1.0)

        shallow = self.stem(low_resolution)
        features = shallow
        for block in self.blocks:
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                features = checkpoint(block, features, use_reentrant=False)
            else:
                features = block(features)

        attended = self.pyramid(features)
        fused = self.body_fusion(torch.cat((shallow, attended), dim=1))
        high_resolution = F.pixel_shuffle(self.up_project(fused), 2)
        high_resolution = high_resolution + self.high_resolution_refine(high_resolution)

        rgb_residual = self.rgb_residual_head(high_resolution)
        detail_residual = self.detail_residual_head(high_resolution)
        confidence = 2.0 * torch.sigmoid(self.confidence_head(high_resolution))
        residual = confidence * (rgb_residual + 0.25 * detail_residual)
        prediction = torch.clamp(base + residual, 0.0, 1.0)
        return {
            "prediction": prediction,
            "bicubic_base": base,
            "residual": residual,
            "confidence": confidence,
        }

    def forward(self, low_resolution: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(low_resolution)["prediction"]
