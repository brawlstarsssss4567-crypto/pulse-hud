#!/usr/bin/env python3
"""Original neural middle-frame predictor trained from licensed video triplets."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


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
    """Two RGB 128x128 endpoint frames -> one RGB 128x128 middle-frame estimate.

    Linear blending is the stable base. A zero-initialized learned residual
    starts exactly at that baseline, so a random checkpoint cannot introduce
    arbitrary temporal detail or noise before training.
    """

    def __init__(self, channels: int = 32, blocks: int = 6) -> None:
        super().__init__()
        if channels < 8 or blocks < 1:
            raise ValueError("channels must be >= 8 and blocks must be positive")
        self.stem = nn.Conv2d(6, channels, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, frame0: torch.Tensor, frame2: torch.Tensor) -> torch.Tensor:
        if frame0.ndim != 4 or frame2.ndim != 4:
            raise ValueError("Frame inputs must be NCHW batches.")
        if frame0.shape != frame2.shape or frame0.shape[1] != 3:
            raise ValueError("Both inputs must have identical NCHW RGB shapes.")
        base = ((frame0 + frame2) * 0.5).clamp(0.0, 1.0)
        features = self.stem(torch.cat((frame0, frame2), dim=1))
        features = self.body(features)
        features = self.body_tail(features)
        residual = 0.05 * torch.tanh(self.output(features))
        return (base + residual).clamp(0.0, 1.0)
