"""V6 Spatial + temporal reconstruction adapter."""
from __future__ import annotations
import sys
from pathlib import Path

_TRAINING_ROOT = Path(__file__).resolve().parents[1] / "training"
if str(_TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINING_ROOT))

from astra_temporal_model import (  # noqa: E402
    ASTRA_TEMPORAL_ARCHITECTURE_VERSION,
    PULSEAstraTemporalReconstructionNet,
)
from pulse_v6_spatial_model import PULSE_V6_SPATIAL_ARCHITECTURE_VERSION, PULSEV6SpatialNet  # noqa: E402

PULSE_V6_TEMPORAL_ADAPTER_VERSION = 1


class PULSEV6TemporalReconstructionNet(PULSEAstraTemporalReconstructionNet):
    """V6 x2 spatial model plus motion-compensated temporal history.

    Inputs retain the audited ABI: current/previous NCHW RGB, backward flow in
    low-resolution pixel units, confidence in [0,1], and seven scene guides:
    depth, view normals XYZ and diffuse albedo RGB. This remains experimental
    until trained and evaluated on independent source-isolated sequences.
    """

    def __init__(
        self,
        *,
        spatial_channels: int = 48,
        spatial_depth: int = 4,
        spatial_heads: int = 4,
        spatial_window_size: int = 8,
        temporal_channels: int = 48,
        temporal_blocks: int = 4,
        max_motion_pixels: float = 64.0,
    ) -> None:
        spatial = PULSEV6SpatialNet(
            channels=spatial_channels,
            depth=spatial_depth,
            heads=spatial_heads,
            window_size=spatial_window_size,
        )
        super().__init__(
            spatial_model=spatial,
            channels=temporal_channels,
            blocks=temporal_blocks,
            max_motion_pixels=max_motion_pixels,
        )
        self.architecture_config.update({
            "v6_spatial_architecture_version": PULSE_V6_SPATIAL_ARCHITECTURE_VERSION,
            "temporal_base_architecture_version": ASTRA_TEMPORAL_ARCHITECTURE_VERSION,
            "v6_temporal_adapter_version": PULSE_V6_TEMPORAL_ADAPTER_VERSION,
            "track": "temporal_sr",
        })
