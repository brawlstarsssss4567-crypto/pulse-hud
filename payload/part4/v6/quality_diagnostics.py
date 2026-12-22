"""Diagnostic image-detail metrics for PULSE V6 paired x2 evaluation.

These metrics explain where a model struggles; they do not replace PSNR/SSIM
or independently establish perceptual superiority.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F


DETAIL_BUCKETS = ("low_detail", "medium_detail", "high_detail")


def compute_detail_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Measure target texture, gradient error and high-frequency reconstruction error.

    Inputs are matching NCHW RGB tensors. The target detail score is mean Sobel
    gradient magnitude. Edge and high-frequency errors are diagnostic only.
    Replicate padding avoids manufacturing strong image-border edges.
    """
    if prediction.ndim != 4 or target.ndim != 4:
        raise ValueError("prediction and target must be NCHW tensors.")
    if prediction.shape != target.shape or prediction.shape[1] != 3:
        raise ValueError("prediction and target must be matching NCHW RGB tensors.")
    if not torch.is_floating_point(prediction) or not torch.is_floating_point(target):
        raise TypeError("prediction and target must use floating-point tensors.")
    if not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(target).all()):
        raise ValueError("prediction and target must contain only finite values.")

    weights = target.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    target_gray = (target * weights).sum(dim=1, keepdim=True)
    prediction_gray = (prediction * weights).sum(dim=1, keepdim=True)
    sobel_x = target.new_tensor(
        ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
    ).view(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(2, 3)

    def gradients(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padded = F.pad(value, (1, 1, 1, 1), mode="replicate")
        return (
            F.conv2d(padded, sobel_x),
            F.conv2d(padded, sobel_y),
        )

    target_x, target_y = gradients(target_gray)
    prediction_x, prediction_y = gradients(prediction_gray)
    target_magnitude = torch.sqrt(target_x.square() + target_y.square() + 1e-12)
    edge_l1 = 0.5 * (
        (prediction_x - target_x).abs().mean()
        + (prediction_y - target_y).abs().mean()
    )

    target_blur = F.avg_pool2d(target, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    prediction_blur = F.avg_pool2d(
        prediction, kernel_size=3, stride=1, padding=1, count_include_pad=False
    )
    high_frequency_l1 = (
        (prediction - prediction_blur) - (target - target_blur)
    ).abs().mean()

    return {
        "target_detail_score": float(target_magnitude.mean().item()),
        "edge_l1": float(edge_l1.item()),
        "high_frequency_l1": float(high_frequency_l1.item()),
    }


def compute_per_sample_detail_errors(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-image Sobel edge and high-frequency L1 errors for replay ranking.

    This helper is intended for training-split hard-example prioritization only.
    It does not read or consume validation/test samples. The main reconstruction
    objective can remain MSE while replay probability also reflects detail errors.
    """
    if prediction.ndim != 4 or target.ndim != 4:
        raise ValueError("prediction and target must be NCHW tensors.")
    if prediction.shape != target.shape or prediction.shape[1] != 3:
        raise ValueError("prediction and target must be matching NCHW RGB tensors.")
    if not torch.is_floating_point(prediction) or not torch.is_floating_point(target):
        raise TypeError("prediction and target must use floating-point tensors.")
    if prediction.shape[-2] < 2 or prediction.shape[-1] < 2:
        raise ValueError("detail replay requires images at least 2x2.")
    if not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(target).all()):
        raise ValueError("prediction and target must contain only finite values.")

    weights = target.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    target_gray = (target * weights).sum(dim=1, keepdim=True)
    prediction_gray = (prediction * weights).sum(dim=1, keepdim=True)
    sobel_x = target.new_tensor(
        ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
    ).view(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(2, 3)

    def gradient_pair(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padded = F.pad(value, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(padded, sobel_x), F.conv2d(padded, sobel_y)

    target_x, target_y = gradient_pair(target_gray)
    prediction_x, prediction_y = gradient_pair(prediction_gray)
    edge_error = 0.5 * (
        (prediction_x - target_x).abs().mean(dim=(1, 2, 3))
        + (prediction_y - target_y).abs().mean(dim=(1, 2, 3))
    )

    target_blur = F.avg_pool2d(target, 3, stride=1, padding=1, count_include_pad=False)
    prediction_blur = F.avg_pool2d(
        prediction, 3, stride=1, padding=1, count_include_pad=False
    )
    target_high = target - target_blur
    prediction_high = prediction - prediction_blur
    high_frequency_error = (prediction_high - target_high).abs().mean(dim=(1, 2, 3))
    return edge_error, high_frequency_error


def assign_detail_buckets(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Assign deterministic, near-equal tertiles ranked by target detail score."""
    copied = [dict(row) for row in rows]
    if not copied:
        return copied
    scored: list[tuple[float, str, int]] = []
    for index, row in enumerate(copied):
        try:
            score = float(row["target_detail_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Every scene requires a numeric target_detail_score.") from error
        if not isfinite(score) or score < 0:
            raise ValueError("target_detail_score must be finite and non-negative.")
        scored.append((score, str(row.get("image", "")), index))
    ranked = sorted(scored, key=lambda value: (value[0], value[1], value[2]))
    total = len(ranked)
    for rank, (_, _, original_index) in enumerate(ranked):
        bucket_index = min(2, (rank * 3) // total)
        copied[original_index]["detail_bucket"] = DETAIL_BUCKETS[bucket_index]
    return copied


def summarize_detail_buckets(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    """Summarize quality and diagnostic errors for each populated detail tertile."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        bucket = row.get("detail_bucket")
        if bucket not in DETAIL_BUCKETS:
            raise ValueError(f"Unknown or missing detail bucket: {bucket!r}.")
        groups[str(bucket)].append(row)

    metrics = (
        "target_detail_score",
        "pulse_psnr_db",
        "pulse_ssim",
        "gain_db",
        "edge_l1",
        "high_frequency_l1",
    )
    result: dict[str, dict[str, float | int]] = {}
    for bucket in DETAIL_BUCKETS:
        values = groups.get(bucket, [])
        if not values:
            continue
        summary: dict[str, float | int] = {"scenes": len(values)}
        for key in metrics:
            numbers = [float(row[key]) for row in values if key in row]
            if len(numbers) != len(values) or not all(isfinite(number) for number in numbers):
                raise ValueError(f"Detail bucket {bucket} has missing or non-finite {key}.")
            summary[f"mean_{key}"] = sum(numbers) / len(numbers)
        result[bucket] = summary
    return result
