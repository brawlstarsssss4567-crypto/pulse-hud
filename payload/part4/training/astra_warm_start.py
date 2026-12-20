"""Audited, tensor-shape-safe V4 -> PULSE DLSS V5 Astra warm start."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

SOURCE_ARCHITECTURE = "PULSEReconstructionNet-x2"
TARGET_ARCHITECTURE = "PULSEAstraSpatialReconstructionNet-x2"
SOURCE_VERSION = 4
TARGET_VERSION = 6
INFERENCE_ABI = "PULSE_ANDROID_X2_TILE_64X64"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict) or not payload:
        raise ValueError("V4 warm-start checkpoint must contain a non-empty state dictionary.")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor) for key, value in payload.items()):
        raise ValueError("V4 warm-start checkpoint contains unsupported state entries.")
    return payload


def _neutralize_new_paths(model: nn.Module) -> list[str]:
    """Make newly introduced aggregation paths neutral before copying V4 tensors."""
    initialized: list[str] = []
    with torch.no_grad():
        groups = getattr(model, "groups", None)
        if groups is not None:
            for group_index, group in enumerate(groups):
                tail = group[-1]
                if isinstance(tail, nn.Conv2d) and tail.in_channels == tail.out_channels:
                    nn.init.dirac_(tail.weight)
                    if tail.bias is not None:
                        tail.bias.zero_()
                    initialized.append(f"groups.{group_index}.last_conv=identity")
        group_fusion = getattr(model, "group_fusion", None)
        if isinstance(group_fusion, nn.Conv2d):
            if group_fusion.kernel_size != (1, 1) or group_fusion.bias is None:
                raise ValueError("Astra group_fusion has an unexpected layout.")
            channels = group_fusion.out_channels
            if group_fusion.in_channels % channels:
                raise ValueError("Astra group_fusion input is not an integer number of feature groups.")
            count = group_fusion.in_channels // channels
            group_fusion.weight.zero_()
            group_fusion.bias.zero_()
            identity = torch.eye(channels, dtype=group_fusion.weight.dtype, device=group_fusion.weight.device)
            for index in range(count):
                group_fusion.weight[:, index * channels:(index + 1) * channels, 0, 0].copy_(identity / count)
            initialized.append("group_fusion=mean_identity")
        context = getattr(model, "context", None)
        local = getattr(context, "local", None)
        branches = getattr(local, "branches", None)
        if branches is not None:
            for index, branch in enumerate(branches):
                if len(branch) >= 2 and isinstance(branch[1], nn.Conv2d):
                    projection = branch[1]
                    if projection.kernel_size == (1, 1) and projection.in_channels == projection.out_channels:
                        projection.weight.zero_()
                        identity = torch.eye(
                            projection.out_channels,
                            dtype=projection.weight.dtype,
                            device=projection.weight.device,
                        )
                        projection.weight[:, :, 0, 0].copy_(identity)
                        if projection.bias is not None:
                            projection.bias.zero_()
                        initialized.append(f"context.local.branches.{index}.pointwise=identity")
    return initialized


def warm_start_v4_to_astra(
    model: nn.Module,
    checkpoint_path: Path,
    source_metrics_path: Path,
    *,
    expected_train_content_sha256: str,
    expected_validation_content_sha256: str,
    minimum_parameter_coverage: float = 0.35,
) -> dict[str, Any]:
    """Copy explicitly approved V4 tensors into the full-backbone-compatible Astra V5.1 model.

    Optimizer, scheduler, sampler, EMA and random states are intentionally not
    imported. The returned report is suitable for checkpoint provenance.
    """
    checkpoint_path = Path(checkpoint_path)
    source_metrics_path = Path(source_metrics_path)
    if not checkpoint_path.is_file() or not source_metrics_path.is_file():
        raise FileNotFoundError("Both V4 checkpoint and V4 training metrics are required.")
    if not 0.0 < minimum_parameter_coverage <= 1.0:
        raise ValueError("minimum_parameter_coverage must be within (0, 1].")

    metadata = json.loads(source_metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("V4 training metrics must contain a JSON object.")
    if metadata.get("architecture") != SOURCE_ARCHITECTURE or metadata.get("model_architecture_version") != SOURCE_VERSION:
        raise ValueError("Warm-start source must be a measured PULSE V4 reconstruction checkpoint.")
    if metadata.get("train_content_sha256") != expected_train_content_sha256:
        raise ValueError("V4 warm-start training content does not match the Astra training dataset.")
    if metadata.get("validation_content_sha256") != expected_validation_content_sha256:
        raise ValueError("V4 warm-start validation content does not match the Astra validation dataset.")
    if int(metadata.get("validation_images_audited", 0)) < 1:
        raise ValueError("V4 source metrics do not contain audited validation data.")

    source = _load_state_dict(checkpoint_path)
    if "stem.weight" not in source or "body.0.convs.0.weight" not in source:
        raise ValueError("V4 checkpoint is missing required reconstruction backbone tensors.")
    if source["stem.weight"].shape[1] != 12:
        raise ValueError("V4 checkpoint does not use the expected RGB + frequency stem.")

    target = model.state_dict()
    candidate_pairs: list[tuple[str, str, str]] = []

    def add(source_key: str, target_key: str, note: str) -> None:
        candidate_pairs.append((source_key, target_key, note))

    for key in ("stem.weight", "stem.bias", "shallow.weight", "shallow.bias",
                "body_tail.weight", "body_tail.bias", "upsample.0.weight",
                "upsample.0.bias", "output.weight", "output.bias"):
        add(key, key, "same_role_same_shape")

    target_config = getattr(model, "architecture_config", {})
    groups = int(target_config.get("groups", 0))
    blocks_per_group = int(target_config.get("blocks_per_group", 0))
    target_block_count = groups * blocks_per_group
    source_block_count = len({
        int(key.split(".")[1])
        for key in source
        if key.startswith("body.") and key.split(".")[1].isdigit()
    })
    if groups < 2 or blocks_per_group < 1 or source_block_count < 1:
        raise ValueError("Could not derive compatible V4/Astra residual-dense stage counts.")
    for target_index in range(target_block_count):
        source_index = round(target_index * (source_block_count - 1) / max(1, target_block_count - 1))
        target_group, target_block = divmod(target_index, blocks_per_group)
        target_prefix = f"groups.{target_group}.{target_block}"
        source_prefix = f"body.{source_index}"
        for source_layer, target_layer in (
            ("convs.0", "conv1"),
            ("convs.1", "conv2"),
            ("fusion", "fusion"),
        ):
            for suffix in ("weight", "bias"):
                add(
                    f"{source_prefix}.{source_layer}.{suffix}",
                    f"{target_prefix}.{target_layer}.{suffix}",
                    f"evenly_sampled_dense_block_{source_index}_to_{target_index}",
                )

    # Astra's four groups deliberately end on V4's four feature-fusion
    # boundaries (3/6/9/12 blocks for the standard 12-block V4 model).
    # In that aligned case the fusion operator is not a new path: it is the
    # same learned four-stage aggregation and should be transferred exactly.
    source_stage_end_indices = {
        ((stage + 1) * source_block_count + 3) // 4 - 1
        for stage in range(4)
    }
    target_group_end_indices = [
        (group_index + 1) * blocks_per_group - 1
        for group_index in range(groups)
    ]
    mapped_group_end_indices = [
        round(index * (source_block_count - 1) / max(1, target_block_count - 1))
        for index in target_group_end_indices
    ]
    if (
        groups == 4
        and len(source_stage_end_indices) == 4
        and mapped_group_end_indices == sorted(source_stage_end_indices)
    ):
        for suffix in ("weight", "bias"):
            add(
                f"feature_fusion.{suffix}",
                f"group_fusion.{suffix}",
                "exact_v4_four_stage_fusion_transfer",
            )

    context_pairs = (
        ("context.half_scale.0", "context.half_context.0"),
        ("context.half_scale.1", "context.half_context.1"),
        ("context.quarter_scale.0", "context.quarter_context.0"),
        ("context.quarter_scale.1", "context.quarter_context.1"),
        ("context.global_projection", "context.global_projection"),
        ("context.local.fusion", "context.local.fusion"),
        ("context.fusion", "context.fusion"),
        ("context.attention.reduce", "context.attention.reduce"),
        ("context.attention.expand", "context.attention.expand"),
    )
    for source_prefix, target_prefix in context_pairs:
        for suffix in ("weight", "bias"):
            add(f"{source_prefix}.{suffix}", f"{target_prefix}.{suffix}", "same_role_same_shape")

    # The V4 branches are depthwise 3x3 filters. Astra wraps each corresponding
    # filter in a pointwise projection and an activation; only the 3x3 weights
    # are copied, with the pointwise projections initialized to identity.
    for index in range(3):
        for suffix in ("weight", "bias"):
            add(
                f"context.local.branches.{index}.{suffix}",
                f"context.local.branches.{index}.0.{suffix}",
                "depthwise_context_filter",
            )
    for suffix in ("weight", "bias"):
        add(f"refine.{suffix}", f"refine.{suffix}", "same_role_same_shape")

    neutral_initializations = _neutralize_new_paths(model)
    loaded: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    loaded_target_keys: set[str] = set()
    with torch.no_grad():
        for source_key, target_key, note in candidate_pairs:
            if source_key not in source:
                skipped.append({"source": source_key, "target": target_key, "reason": "source_key_missing"})
                continue
            if target_key not in target:
                skipped.append({"source": source_key, "target": target_key, "reason": "target_key_missing"})
                continue
            source_tensor = source[source_key]
            target_tensor = target[target_key]
            if tuple(source_tensor.shape) != tuple(target_tensor.shape):
                skipped.append({
                    "source": source_key,
                    "target": target_key,
                    "reason": f"shape_mismatch:{tuple(source_tensor.shape)}!={tuple(target_tensor.shape)}",
                })
                continue
            target_tensor.copy_(source_tensor.to(dtype=target_tensor.dtype))
            loaded_target_keys.add(target_key)
            loaded.append({
                "source": source_key,
                "target": target_key,
                "shape": list(target_tensor.shape),
                "mapping": note,
            })

    named_parameters = dict(model.named_parameters())
    target_parameter_numel = sum(parameter.numel() for parameter in named_parameters.values())
    loaded_parameter_numel = sum(
        named_parameters[key].numel()
        for key in loaded_target_keys
        if key in named_parameters
    )
    coverage = loaded_parameter_numel / max(1, target_parameter_numel)
    if coverage < minimum_parameter_coverage:
        raise ValueError(
            f"V4 warm-start parameter coverage {coverage:.3f} is below required "
            f"{minimum_parameter_coverage:.3f}; refusing partial initialization."
        )
    # Report the mean-identity initialization only when it remains the
    # active fallback. In the aligned standard architecture, V4's trained
    # feature-fusion weights replace that neutral initialization.
    if {"group_fusion.weight", "group_fusion.bias"}.issubset(loaded_target_keys):
        neutral_initializations = [
            item for item in neutral_initializations if item != "group_fusion=mean_identity"
        ]

    return {
        "method": "audited_v4_to_v5_astra_tensor_transfer_v3",
        "source_architecture": SOURCE_ARCHITECTURE,
        "source_architecture_version": SOURCE_VERSION,
        "target_architecture": TARGET_ARCHITECTURE,
        "target_architecture_version": TARGET_VERSION,
        "source_checkpoint_sha256": _sha256(checkpoint_path),
        "source_metrics_sha256": _sha256(source_metrics_path),
        "source_benchmark_abi": INFERENCE_ABI,
        "source_train_content_sha256": metadata["train_content_sha256"],
        "source_validation_content_sha256": metadata["validation_content_sha256"],
        "source_validation_images_audited": int(metadata["validation_images_audited"]),
        "source_tensor_count": len(source),
        "loaded_tensor_count": len(loaded),
        "loaded_parameter_numel": loaded_parameter_numel,
        "target_parameter_numel": target_parameter_numel,
        "target_parameter_coverage": coverage,
        "minimum_parameter_coverage": minimum_parameter_coverage,
        "neutral_initializations": neutral_initializations,
        "loaded_tensors": loaded,
        "skipped_tensors": skipped,
        "optimizer_state_imported": False,
        "validation_data_used_for_training": False,
    }



def warm_start_astra_v6_to_astra_v6(
    model: nn.Module,
    checkpoint_path: Path,
    source_metrics_path: Path,
    *,
    expected_validation_content_sha256: str,
) -> dict[str, Any]:
    """Initialize a fresh Astra V5.1 run from an audited schema-6 Astra checkpoint.

    The training split may be expanded or otherwise changed, but the held-out
    validation content must remain identical. Optimizer, scheduler, sampler,
    EMA and RNG state are deliberately reset for the new data regime.
    """
    checkpoint_path = Path(checkpoint_path)
    source_metrics_path = Path(source_metrics_path)
    if not checkpoint_path.is_file() or not source_metrics_path.is_file():
        raise FileNotFoundError("Both Astra seed checkpoint and training metrics are required.")
    metadata = json.loads(source_metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Astra seed training metrics must contain a JSON object.")
    if (
        metadata.get("architecture") != TARGET_ARCHITECTURE
        or metadata.get("model_architecture_version") != TARGET_VERSION
    ):
        raise ValueError("Seed checkpoint must be a measured Astra schema-6 model.")
    source_config = metadata.get("architecture_config")
    target_config = getattr(model, "architecture_config", None)
    if not isinstance(source_config, dict) or not isinstance(target_config, dict):
        raise ValueError("Astra seed and target model must declare architecture_config.")
    normalized_source = {key: int(value) for key, value in source_config.items()}
    normalized_target = {key: int(value) for key, value in target_config.items()}
    if normalized_source != normalized_target:
        raise ValueError("Astra seed architecture_config does not match the target model.")
    source_validation = metadata.get("validation_content_sha256")
    if (
        not isinstance(expected_validation_content_sha256, str)
        or len(expected_validation_content_sha256) != 64
        or source_validation != expected_validation_content_sha256
    ):
        raise ValueError("Astra seed validation content fingerprint does not match the current held-out set.")

    source = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(source, dict)
        or not source
        or any(
            not isinstance(key, str) or not isinstance(value, torch.Tensor)
            for key, value in source.items()
        )
    ):
        raise ValueError("Astra seed checkpoint must contain a non-empty tensor state dictionary.")
    target = model.state_dict()
    missing = sorted(set(target) - set(source))
    unexpected = sorted(set(source) - set(target))
    shape_mismatches = {
        key: (tuple(source[key].shape), tuple(target[key].shape))
        for key in set(source).intersection(target)
        if tuple(source[key].shape) != tuple(target[key].shape)
    }
    if missing or unexpected or shape_mismatches:
        raise ValueError(
            "Astra seed checkpoint state layout does not match the target model: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}, "
            f"shape_mismatches={dict(list(shape_mismatches.items())[:8])}."
        )
    model.load_state_dict(source, strict=True)
    return {
        "method": "audited_astra_v6_to_astra_v6_weight_transfer_v1",
        "source_architecture": TARGET_ARCHITECTURE,
        "source_architecture_version": TARGET_VERSION,
        "target_architecture": TARGET_ARCHITECTURE,
        "target_architecture_version": TARGET_VERSION,
        "source_checkpoint_sha256": _sha256(checkpoint_path),
        "source_metrics_sha256": _sha256(source_metrics_path),
        "source_train_content_sha256": metadata.get("train_content_sha256"),
        "source_validation_content_sha256": source_validation,
        "target_architecture_config": normalized_target,
        "loaded_tensor_count": len(source),
        "loaded_parameter_numel": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "optimizer_state_imported": False,
        "scheduler_state_imported": False,
        "sampler_state_imported": False,
        "ema_state_imported": False,
        "validation_data_used_for_training": False,
        "training_split_may_change": True,
    }
