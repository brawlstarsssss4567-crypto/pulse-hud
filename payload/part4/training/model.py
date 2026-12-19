"""Original compact PULSE x2 RGB reconstruction network."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 48) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 0.2 * self.layers(value)


class PULSEReconstructionNet(nn.Module):
    """Fixed ABI: NCHW RGB 64x64 in, NCHW RGB 128x128 out.

    The bicubic image is a stable base; the learned residual restores details.
    Zero-initializing the residual head makes an untrained model exactly equal
    to the bicubic baseline, so random initialization cannot damage the image.
    """

    def __init__(self, channels: int = 48, blocks: int = 6) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        self.gradient_checkpointing = False
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Recompute residual-block activations during backward to reduce training VRAM."""
        self.gradient_checkpointing = bool(enabled)

    def forward(self, low_resolution: torch.Tensor) -> torch.Tensor:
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
        features = self.body_tail(features)
        features = F.interpolate(features, size=base.shape[-2:], mode="bilinear", align_corners=False)
        residual = 0.1 * torch.tanh(self.output(features))
        return torch.clamp(base + residual, 0.0, 1.0)
