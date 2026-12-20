"""Architecture-aware model construction for the PULSE Android x2 exporter."""
from __future__ import annotations

from typing import Any

from astra_spatial_model import ASTRA_SPATIAL_ARCHITECTURE_VERSION, PULSEAstraSpatialReconstructionNet
from astra_v6_model import PULSE_DLSS_V6_ARCHITECTURE_VERSION, PULSEDLSSV6ReconstructionNet
from model import MODEL_ARCHITECTURE_VERSION, PULSEReconstructionNet

V4_ARCHITECTURE = "PULSEReconstructionNet-x2"
V5_ARCHITECTURE = "PULSEAstraSpatialReconstructionNet-x2"
V6_ARCHITECTURE = "PULSEDLSSV6ReconstructionNet-x2"


def build_export_model(
    training_metrics: dict[str, Any],
):
    """Build the exact model described by training metadata and return its identity."""
    if not isinstance(training_metrics, dict):
        raise ValueError("Training metrics must be a JSON object.")
    architecture = training_metrics.get("architecture")
    version = training_metrics.get("model_architecture_version")

    if architecture == V4_ARCHITECTURE and version == MODEL_ARCHITECTURE_VERSION:
        return PULSEReconstructionNet(), architecture, version
    if architecture == V5_ARCHITECTURE and version == ASTRA_SPATIAL_ARCHITECTURE_VERSION:
        config = training_metrics.get("architecture_config")
        if not isinstance(config, dict):
            raise ValueError("Astra v5 training metrics are missing architecture_config.")
        required = ("channels", "groups", "blocks_per_group", "growth_channels")
        if any(isinstance(config.get(key), bool) or not isinstance(config.get(key), int) for key in required):
            raise ValueError("Astra v5 architecture_config contains missing or invalid values.")
        try:
            model = PULSEAstraSpatialReconstructionNet(
                channels=config["channels"],
                groups=config["groups"],
                blocks_per_group=config["blocks_per_group"],
                growth_channels=config["growth_channels"],
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid Astra v5 architecture_config: {error}") from error
        return model, architecture, version
    if architecture == V6_ARCHITECTURE and version == PULSE_DLSS_V6_ARCHITECTURE_VERSION:
        config = training_metrics.get("architecture_config")
        if not isinstance(config, dict):
            raise ValueError("PULSE DLSS v6 training metrics are missing architecture_config.")
        required = ("channels", "blocks")
        if any(isinstance(config.get(key), bool) or not isinstance(config.get(key), int) for key in required):
            raise ValueError("PULSE DLSS v6 architecture_config contains missing or invalid values.")
        try:
            residual_scale = config.get("detail_residual_scale", 0.10)
            confidence_bias = config.get("confidence_bias_init", 0.0)
            model = PULSEDLSSV6ReconstructionNet(
                channels=config["channels"],
                blocks=config["blocks"],
                detail_residual_scale=residual_scale,
                confidence_bias_init=confidence_bias,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid PULSE DLSS v6 architecture_config: {error}") from error
        return model, architecture, version

    raise ValueError(
        "Unsupported model architecture/version combination: "
        f"{architecture!r} / {version!r}."
    )
