"""Compose the best V6 Vision Core weights into the V6 Temporal expert.

Only the strictly compatible spatial_model.* namespace is replaced. Temporal
adapter weights are preserved. No parameter averaging or partial tensor loading
is permitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch


SPATIAL_PREFIX = "spatial_model."


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(Path(path), map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError(f"Checkpoint does not contain a non-empty state_dict: {path}")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor) for key, value in payload.items()):
        raise ValueError(f"Checkpoint contains a non-tensor state entry: {path}")
    return {key: value.detach().cpu() for key, value in payload.items()}


def compose_state_dicts(
    spatial_state: Mapping[str, torch.Tensor],
    temporal_state: Mapping[str, torch.Tensor],
    *,
    prefix: str = SPATIAL_PREFIX,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Replace the temporal model's embedded spatial backbone after strict checks."""
    if not prefix or not prefix.endswith("."):
        raise ValueError("Spatial namespace prefix must be a non-empty dotted prefix.")
    if not spatial_state or not temporal_state:
        raise ValueError("Spatial and temporal state dictionaries must be non-empty.")

    spatial_keys = set(spatial_state)
    temporal_spatial = {
        key[len(prefix):]: value
        for key, value in temporal_state.items()
        if key.startswith(prefix)
    }
    temporal_keys = set(temporal_spatial)
    if spatial_keys != temporal_keys:
        missing = sorted(spatial_keys - temporal_keys)
        extra = sorted(temporal_keys - spatial_keys)
        raise ValueError(
            "Spatial namespace key mismatch; refusing partial composition. "
            f"Missing from temporal: {missing[:8]}; extra in temporal: {extra[:8]}."
        )

    for key in sorted(spatial_keys):
        source, target = spatial_state[key], temporal_spatial[key]
        if tuple(source.shape) != tuple(target.shape):
            raise ValueError(
                f"Tensor shape mismatch for {key}: spatial={tuple(source.shape)}, "
                f"temporal={tuple(target.shape)}."
            )
        if source.dtype != target.dtype:
            raise ValueError(
                f"Tensor dtype mismatch for {key}: spatial={source.dtype}, temporal={target.dtype}."
            )
        if source.is_floating_point() and not bool(torch.isfinite(source).all()):
            raise ValueError(f"Spatial tensor contains NaN or infinity: {key}")

    composed = {
        key: value.detach().cpu().clone()
        for key, value in temporal_state.items()
    }
    for key, value in spatial_state.items():
        composed[f"{prefix}{key}"] = value.detach().cpu().clone()

    # Every non-spatial temporal tensor must be byte-identical after composition.
    non_spatial_keys = [key for key in temporal_state if not key.startswith(prefix)]
    for key in non_spatial_keys:
        if not torch.equal(composed[key], temporal_state[key]):
            raise RuntimeError(f"Temporal adapter tensor was unexpectedly modified: {key}")

    metadata = {
        "schema_version": 1,
        "composition": "strict_spatial_backbone_transfer",
        "spatial_namespace_prefix": prefix,
        "spatial_tensor_count": len(spatial_keys),
        "temporal_tensor_count": len(temporal_state),
        "temporal_adapter_tensor_count": len(non_spatial_keys),
        "strict_key_match": True,
        "strict_shape_match": True,
        "temporal_adapter_preserved": True,
        "parameter_averaging": False,
    }
    return composed, metadata


def compose_checkpoints(
    spatial_checkpoint: Path,
    temporal_checkpoint: Path,
    output_checkpoint: Path,
    metadata_output: Path,
) -> dict[str, Any]:
    spatial_checkpoint = Path(spatial_checkpoint)
    temporal_checkpoint = Path(temporal_checkpoint)
    output_checkpoint = Path(output_checkpoint)
    metadata_output = Path(metadata_output)

    if not spatial_checkpoint.is_file() or not temporal_checkpoint.is_file():
        raise FileNotFoundError("Both source checkpoints must exist before Terra composition.")
    spatial_sha = sha256_file(spatial_checkpoint)
    temporal_sha = sha256_file(temporal_checkpoint)

    spatial_state = _load_state_dict(spatial_checkpoint)
    temporal_state = _load_state_dict(temporal_checkpoint)
    composed, report = compose_state_dicts(spatial_state, temporal_state)

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_checkpoint.with_suffix(output_checkpoint.suffix + ".tmp")
    torch.save(composed, temporary)
    os.replace(temporary, output_checkpoint)

    report.update({
        "spatial_parent_sha256": spatial_sha,
        "temporal_parent_sha256": temporal_sha,
        "composed_checkpoint_sha256": sha256_file(output_checkpoint),
        "composed_checkpoint_bytes": output_checkpoint.stat().st_size,
        "source_spatial_checkpoint": spatial_checkpoint.name,
        "source_temporal_checkpoint": temporal_checkpoint.name,
        "deployment_status": "EXPERIMENTAL_REQUIRES_NEW_INDEPENDENT_TEST",
        "quality_claim": None,
        "note": (
            "The temporal checkpoint was trained from an earlier V6 spatial backbone. "
            "This transfer updates only the embedded spatial namespace; the temporal "
            "adapter itself has not been retrained against the new backbone. Re-run the "
            "same frozen independent temporal test before promoting this composition."
        ),
    })
    metadata_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial-checkpoint", type=Path, required=True)
    parser.add_argument("--temporal-checkpoint", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compose_checkpoints(
        args.spatial_checkpoint,
        args.temporal_checkpoint,
        args.output_checkpoint,
        args.metadata_output,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
