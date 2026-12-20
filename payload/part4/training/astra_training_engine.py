"""PULSE DLSS v5 Astra: deterministic curriculum and experiment-selection utilities.

Astra is a training controller, not a pretrained model. It schedules the existing
x2 model's training distribution and replay policy while keeping validation data
out of the sampler. Large indexed corpora use the disk-backed sampler in
active_learning_sampler.py.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

ASTRA_ENGINE_VERSION = "5.0.0-astra"
VALID_DEGRADATION_PROFILES = frozenset({"benchmark", "mixed"})


@dataclass(frozen=True)
class AstraEpochPlan:
    epoch: int
    total_epochs: int
    progress: float
    phase: str
    replay_fraction_scale: float
    degradation_profile: str

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


class AstraTrainingController:
    """Create a reproducible three-stage curriculum for PULSE x2 training.

    Foundation learns the exact benchmark degradation first. Refinement gradually
    enables hard-example replay and, when requested, mixed degradations.
    Consolidation returns to benchmark-only degradation and lowers replay pressure.
    """

    def __init__(
        self,
        *,
        foundation_fraction: float = 0.20,
        consolidation_fraction: float = 0.20,
        refinement_replay_min: float = 0.25,
        refinement_replay_max: float = 0.75,
        consolidation_replay_scale: float = 0.25,
    ) -> None:
        values = (
            foundation_fraction,
            consolidation_fraction,
            refinement_replay_min,
            refinement_replay_max,
            consolidation_replay_scale,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Astra curriculum values must be finite.")
        if not 0.0 < foundation_fraction < 1.0:
            raise ValueError("foundation_fraction must be between 0 and 1.")
        if not 0.0 < consolidation_fraction < 1.0:
            raise ValueError("consolidation_fraction must be between 0 and 1.")
        if foundation_fraction + consolidation_fraction >= 1.0:
            raise ValueError("Foundation and consolidation must leave a refinement phase.")
        if not 0.0 <= refinement_replay_min <= refinement_replay_max <= 1.0:
            raise ValueError("Refinement replay scales must satisfy 0 <= min <= max <= 1.")
        if not 0.0 <= consolidation_replay_scale <= 1.0:
            raise ValueError("consolidation_replay_scale must be between 0 and 1.")
        self.foundation_fraction = float(foundation_fraction)
        self.consolidation_fraction = float(consolidation_fraction)
        self.refinement_replay_min = float(refinement_replay_min)
        self.refinement_replay_max = float(refinement_replay_max)
        self.consolidation_replay_scale = float(consolidation_replay_scale)

    @property
    def config(self) -> dict[str, float | str]:
        return {
            "engine_version": ASTRA_ENGINE_VERSION,
            "foundation_fraction": self.foundation_fraction,
            "consolidation_fraction": self.consolidation_fraction,
            "refinement_replay_min": self.refinement_replay_min,
            "refinement_replay_max": self.refinement_replay_max,
            "consolidation_replay_scale": self.consolidation_replay_scale,
        }

    def plan(
        self,
        epoch: int,
        total_epochs: int,
        requested_degradation_profile: str = "benchmark",
    ) -> AstraEpochPlan:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer.")
        if isinstance(total_epochs, bool) or not isinstance(total_epochs, int) or total_epochs < 1:
            raise ValueError("total_epochs must be a positive integer.")
        if epoch > total_epochs:
            raise ValueError("epoch cannot exceed total_epochs.")
        if requested_degradation_profile not in VALID_DEGRADATION_PROFILES:
            raise ValueError("degradation profile must be 'benchmark' or 'mixed'.")

        progress = (epoch - 1) / max(total_epochs - 1, 1)
        refinement_end = 1.0 - self.consolidation_fraction
        if progress < self.foundation_fraction:
            phase = "foundation"
            replay_scale = 0.0
            scheduled_degradation = "benchmark"
        elif progress < refinement_end:
            phase = "refinement"
            phase_progress = (
                progress - self.foundation_fraction
            ) / max(refinement_end - self.foundation_fraction, 1e-12)
            replay_scale = self.refinement_replay_min + (
                self.refinement_replay_max - self.refinement_replay_min
            ) * min(1.0, max(0.0, phase_progress))
            scheduled_degradation = "mixed"
        else:
            phase = "consolidation"
            replay_scale = self.consolidation_replay_scale
            scheduled_degradation = "benchmark"

        # Benchmark-only remains strict. Mixed mode is introduced only in the
        # middle stage and then removed for a final pass on the target distribution.
        degradation = (
            scheduled_degradation
            if requested_degradation_profile == "mixed"
            else "benchmark"
        )
        return AstraEpochPlan(
            epoch=epoch,
            total_epochs=total_epochs,
            progress=round(progress, 8),
            phase=phase,
            replay_fraction_scale=round(replay_scale, 8),
            degradation_profile=degradation,
        )


def rank_validation_trials(
    trials: Iterable[dict[str, Any]],
    *,
    latency_budget_ms: float | None = None,
    memory_budget_mb: float | None = None,
) -> list[dict[str, Any]]:
    """Rank tuning trials using validation metrics only.

    PSNR is the primary objective; SSIM, latency and memory break ties. A test
    split is rejected so the final independent benchmark cannot leak into tuning.
    """
    if latency_budget_ms is not None and (
        not math.isfinite(float(latency_budget_ms)) or float(latency_budget_ms) <= 0
    ):
        raise ValueError("latency_budget_ms must be positive and finite.")
    if memory_budget_mb is not None and (
        not math.isfinite(float(memory_budget_mb)) or float(memory_budget_mb) <= 0
    ):
        raise ValueError("memory_budget_mb must be positive and finite.")

    seen_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for trial in trials:
        if not isinstance(trial, dict):
            raise ValueError("Every trial must be an object.")
        trial_id = trial.get("trial_id")
        if not isinstance(trial_id, str) or not trial_id.strip() or trial_id in seen_ids:
            raise ValueError("Every trial needs a unique, non-empty trial_id.")
        seen_ids.add(trial_id)
        if trial.get("split") != "validation":
            raise ValueError("Astra hyperparameter selection accepts validation metrics only.")
        try:
            psnr = float(trial["psnr_db"])
            ssim = float(trial["ssim"])
            latency = float(trial["latency_ms"])
            memory = float(trial["peak_memory_mb"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Trial {trial_id} is missing numeric quality/performance metrics.") from error
        if not all(math.isfinite(value) for value in (psnr, ssim, latency, memory)):
            raise ValueError(f"Trial {trial_id} contains non-finite metrics.")
        if not 0.0 <= ssim <= 1.0 or latency <= 0.0 or memory <= 0.0:
            raise ValueError(f"Trial {trial_id} contains out-of-range metrics.")
        eligible = (
            (latency_budget_ms is None or latency <= float(latency_budget_ms))
            and (memory_budget_mb is None or memory <= float(memory_budget_mb))
        )
        normalized.append({
            **trial,
            "psnr_db": psnr,
            "ssim": ssim,
            "latency_ms": latency,
            "peak_memory_mb": memory,
            "eligible": eligible,
        })

    normalized.sort(
        key=lambda item: (
            not item["eligible"],
            -item["psnr_db"],
            -item["ssim"],
            item["latency_ms"],
            item["peak_memory_mb"],
            item["trial_id"],
        )
    )
    for rank, item in enumerate(normalized, start=1):
        item["rank"] = rank
    return normalized
