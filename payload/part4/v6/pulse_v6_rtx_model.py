"""V6-facing adapter for the guide-conditioned neural radiance denoiser."""
from __future__ import annotations

import torch

from neural_denoiser import INPUT_ABI, MODEL_ARCHITECTURE_VERSION, TILE_SIZE, PULSENeuralDenoiser

PULSE_V6_RTX_ADAPTER_VERSION = 1


class PULSEV6NeuralRTXNet(PULSENeuralDenoiser):
    """PULSE V6 10-channel HDR/G-buffer denoiser adapter.

    This is a research neural denoiser, not hardware ray tracing and not an
    NVIDIA RTX implementation. The model preserves the established ten-channel
    ABI and exact 64x64 tile size so its weights remain compatible with the
    already-audited PULSE denoiser training pipeline.
    """

    def __init__(self, base_channels: int = 24) -> None:
        super().__init__(base_channels=base_channels)
        self.architecture_config = {
            "adapter_version": PULSE_V6_RTX_ADAPTER_VERSION,
            "base_architecture_version": MODEL_ARCHITECTURE_VERSION,
            "input_abi": INPUT_ABI,
            "input_channels": 10,
            "tile_size": TILE_SIZE,
            "track": "rtx_denoise",
            "implementation": "guide_conditioned_neural_radiance_denoising",
            "hardware_ray_tracing": False,
        }

    def forward(self, guides: torch.Tensor) -> torch.Tensor:
        if not isinstance(guides, torch.Tensor) or guides.ndim != 4:
            raise ValueError("V6 RTX input must be an NCHW tensor.")
        if guides.shape[1:] != (10, TILE_SIZE, TILE_SIZE):
            raise ValueError(
                f"V6 RTX input must follow {INPUT_ABI}: [N, 10, 64, 64]."
            )
        if not guides.is_floating_point():
            raise ValueError("V6 RTX input must use floating-point tensors.")
        if guides.device.type == "cpu" and not bool(torch.isfinite(guides).all()):
            raise ValueError("V6 RTX input contains NaN or infinity.")
        return super().forward(guides)
