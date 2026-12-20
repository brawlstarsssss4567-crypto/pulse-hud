"""PSNR gain diagnostics with an explicit, measurable 10 dB stretch target."""
from __future__ import annotations

import math
from typing import Any

STRETCH_GAIN_TARGET_DB = 10.0
MICRO_GAIN_LIMIT_DB = 0.05
MATERIAL_GAIN_LIMIT_DB = 1.0


def analyze_psnr_gain(
    candidate_psnr_db: float,
    baseline_psnr_db: float,
    target_gain_db: float = STRETCH_GAIN_TARGET_DB,
) -> dict[str, Any]:
    """Explain a measured PSNR delta in dB and its equivalent MSE reduction.

    A +10 dB gain means candidate MSE is one tenth of baseline MSE. Inputs
    must come from the same frozen benchmark set and evaluation protocol.
    """
    candidate = float(candidate_psnr_db)
    baseline = float(baseline_psnr_db)
    target = float(target_gain_db)
    if not all(math.isfinite(value) for value in (candidate, baseline, target)):
        raise ValueError("PSNR values and target gain must be finite.")
    if target <= 0.0:
        raise ValueError("target_gain_db must be positive.")

    gain = candidate - baseline
    try:
        mse_ratio = math.pow(10.0, -gain / 10.0)
        target_mse_ratio = math.pow(10.0, -target / 10.0)
    except OverflowError as error:
        raise ValueError("PSNR delta is outside the supported numeric range.") from error
    if not math.isfinite(mse_ratio) or mse_ratio <= 0.0:
        raise ValueError("PSNR delta produced an invalid MSE ratio.")

    reached = gain >= target
    additional_factor = max(1.0, mse_ratio / target_mse_ratio)
    additional_reduction = (
        0.0 if reached else max(0.0, 1.0 - target_mse_ratio / mse_ratio)
    )

    if reached:
        gain_class = "TEN_DB_TARGET_REACHED" if target == 10.0 else "STRETCH_TARGET_REACHED"
    elif gain < 0.0:
        gain_class = "REGRESSION"
    elif gain < MICRO_GAIN_LIMIT_DB:
        gain_class = "MICRO_GAIN_NOT_A_MILESTONE"
    elif gain < MATERIAL_GAIN_LIMIT_DB:
        gain_class = "SMALL_GAIN"
    else:
        gain_class = "MATERIAL_GAIN_BELOW_STRETCH_TARGET"

    return {
        "candidate_psnr_db": candidate,
        "baseline_psnr_db": baseline,
        "gain_db": gain,
        "target_gain_db": target,
        "required_candidate_psnr_db": baseline + target,
        "mse_ratio_vs_baseline": mse_ratio,
        "mse_reduction_fraction_vs_baseline": 1.0 - mse_ratio,
        "target_mse_ratio": target_mse_ratio,
        "additional_mse_reduction_factor_needed": additional_factor,
        "additional_mse_reduction_fraction_needed": additional_reduction,
        "target_reached": reached,
        "gain_class": gain_class,
    }
