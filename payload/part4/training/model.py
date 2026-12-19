"""PULSE x2 v2 reconstruction network: residual trunk + sub-pixel upsampling."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MODEL_ARCHITECTURE_VERSION = 2


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 48) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 0.1 * self.layers(value)


class PULSEReconstructionNet(nn.Module):
    """NCHW RGB x2 model with a bicubic base and learned high-frequency residual.

    The low-resolution trunk learns context before a sub-pixel (PixelShuffle)
    upsampling stage. A zero-initialized output head guarantees that a fresh
    checkpoint is exactly the bicubic baseline until training changes it.
    """

    def __init__(self, channels: int = 48, blocks: int = 12) -> None:
        super().__init__()
        if channels < 8 or blocks < 1:
            raise ValueError("channels must be >= 8 and blocks must be positive")
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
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
        """Recompute residual-block activations during backward to reduce training VRAM."""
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
        features = self.stem(low_resolution)
        if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
            for block in self.body:
                features = checkpoint(block, features, use_reentrant=False)
        else:
            features = self.body(features)
        features = features + self.body_tail(features)
        features = self.upsample(features)
        features = F.leaky_relu(self.refine(features), negative_slope=0.1)
        residual = 0.1 * self.output(features)
        return torch.clamp(base + residual, 0.0, 1.0)
