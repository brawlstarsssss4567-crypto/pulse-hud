"""PULSE RTX Neural Denoiser v3: frequency-aware, G-buffer-conditioned HDR reconstruction."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

MODEL_ARCHITECTURE_VERSION = 3
TILE_SIZE = 64
INPUT_CHANNELS = 10
INPUT_ABI = "PULSE_RTX_NEURAL_DENOISE_64X64_10CH"


class FixedRadianceFrequencyFeatures(nn.Module):
    """Expose per-channel Sobel and Laplacian cues without changing the mobile ABI."""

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

    def forward(self, radiance: torch.Tensor) -> torch.Tensor:
        if radiance.ndim != 4 or radiance.shape[1] != 3:
            raise ValueError("Expected NCHW RGB radiance.")
        padded = F.pad(radiance, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(padded, self.kernels.to(dtype=radiance.dtype), groups=3)


class ResidualBlock(nn.Module):
    """Two-convolution residual block with no batch-dependent state."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 8:
            raise ValueError("channels must be >= 8")
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.activation = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = self.conv2(self.activation(self.conv1(value)))
        return value + 0.2 * residual


class GuideConditionedModulation(nn.Module):
    """Use depth, normals and albedo to modulate radiance features."""

    def __init__(self, guide_channels: int, feature_channels: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(guide_channels, feature_channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(feature_channels, feature_channels, 1),
        )
        self.gate = nn.Conv2d(feature_channels, feature_channels, 1)

    def forward(self, features: torch.Tensor, guides: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(guides)
        modulation = 0.5 + torch.sigmoid(self.gate(encoded))
        return features * modulation + 0.1 * encoded


class MultiScaleRadianceContext(nn.Module):
    """Depthwise multi-dilation context for broad and fine radiance structures."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv2d(
                channels, channels, 3, padding=dilation,
                dilation=dilation, groups=channels,
            )
            for dilation in (1, 2, 4)
        )
        self.fusion = nn.Conv2d(channels * 3, channels, 1)
        self.activation = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        context = torch.cat([self.activation(branch(value)) for branch in self.branches], dim=1)
        return value + 0.2 * self.fusion(context)


class PULSENeuralDenoiser(nn.Module):
    """10-channel noisy-HDR + G-buffer guide model, RGB radiance output.

    Input channels remain noisy RGB, normalized view depth, signed view normals,
    and diffuse albedo. Nine fixed radiance-frequency channels are added only
    inside the model. The zero-initialized residual head preserves the noisy
    input exactly at initialization, maintaining a safe baseline.
    """

    def __init__(self, base_channels: int = 24) -> None:
        super().__init__()
        if base_channels < 8 or base_channels % 4:
            raise ValueError("base_channels must be >= 8 and divisible by 4")
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.frequency_features = FixedRadianceFrequencyFeatures()
        self.stem = nn.Conv2d(INPUT_CHANNELS + 9, c1, 3, padding=1)
        self.encoder1 = nn.Sequential(ResidualBlock(c1), ResidualBlock(c1))
        self.guide_modulation = GuideConditionedModulation(7, c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.encoder2 = nn.Sequential(ResidualBlock(c2), ResidualBlock(c2))
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.bottleneck = nn.Sequential(ResidualBlock(c3), ResidualBlock(c3))
        self.radiance_context = MultiScaleRadianceContext(c3)

        self.fuse2 = nn.Conv2d(c3 + c2, c2, 1)
        self.decoder2 = nn.Sequential(ResidualBlock(c2), ResidualBlock(c2))
        self.fuse1 = nn.Conv2d(c2 + c1, c1, 1)
        self.decoder1 = nn.Sequential(ResidualBlock(c1), ResidualBlock(c1))
        self.output = nn.Conv2d(c1, 3, 3, padding=1)

        self.activation = nn.LeakyReLU(0.1, inplace=False)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, guides: torch.Tensor) -> torch.Tensor:
        if guides.ndim != 4 or guides.shape[1] != INPUT_CHANNELS:
            raise ValueError(f"Expected NCHW input with exactly {INPUT_CHANNELS} channels.")
        height, width = int(guides.shape[-2]), int(guides.shape[-1])
        if height < 16 or width < 16 or height % 4 or width % 4:
            raise ValueError("Input tile dimensions must be >=16 and divisible by 4.")

        noisy_rgb = guides[:, 0:3]
        frequency = self.frequency_features(noisy_rgb)
        network_input = torch.cat((guides, frequency), dim=1)
        level1 = self.encoder1(self.activation(self.stem(network_input)))
        level1 = self.guide_modulation(level1, guides[:, 3:10])
        level2 = self.encoder2(self.activation(self.down1(level1)))
        latent = self.radiance_context(self.bottleneck(self.activation(self.down2(level2))))

        up2 = F.interpolate(latent, size=level2.shape[-2:], mode="bilinear", align_corners=False)
        decoded2 = self.decoder2(self.activation(self.fuse2(torch.cat((up2, level2), dim=1))))
        up1 = F.interpolate(decoded2, size=level1.shape[-2:], mode="bilinear", align_corners=False)
        decoded1 = self.decoder1(self.activation(self.fuse1(torch.cat((up1, level1), dim=1))))

        residual = 0.1 * self.output(decoded1)
        return torch.clamp(noisy_rgb + residual, min=0.0, max=1.0)
