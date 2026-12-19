#!/usr/bin/env python3
"""Select a safe PULSE x2 GPU micro-batch while preserving effective batch size."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

TARGET_EFFECTIVE_BATCH_SIZE = 32


@dataclass(frozen=True)
class TrainingMemoryProfile:
    batch_size: int
    gradient_accumulation_steps: int
    num_workers: int
    gradient_checkpointing: bool

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps


def select_training_profile(memory_mib: int) -> TrainingMemoryProfile:
    """Choose a conservative micro-batch from total dedicated GPU memory."""
    if isinstance(memory_mib, bool) or not isinstance(memory_mib, int):
        raise ValueError("GPU memory must be an integer number of MiB.")
    if memory_mib < 2048:
        raise ValueError("PULSE x2 full training requires at least 2 GiB of dedicated GPU memory.")

    if memory_mib <= 6 * 1024:
        profile = TrainingMemoryProfile(1, 32, 2, True)
    elif memory_mib <= 12 * 1024:
        profile = TrainingMemoryProfile(2, 16, 2, True)
    elif memory_mib <= 24 * 1024:
        profile = TrainingMemoryProfile(4, 8, 4, False)
    elif memory_mib <= 48 * 1024:
        profile = TrainingMemoryProfile(8, 4, 4, False)
    elif memory_mib <= 80 * 1024:
        profile = TrainingMemoryProfile(16, 2, 4, False)
    else:
        profile = TrainingMemoryProfile(32, 1, 4, False)

    if profile.effective_batch_size != TARGET_EFFECTIVE_BATCH_SIZE:
        raise RuntimeError("Selected GPU profile changed the target effective batch size.")
    return profile


def github_env_values(profile: TrainingMemoryProfile) -> dict[str, str]:
    return {
        "BATCH_SIZE": str(profile.batch_size),
        "GRADIENT_ACCUMULATION_STEPS": str(profile.gradient_accumulation_steps),
        "NUM_WORKERS": str(profile.num_workers),
        "GRADIENT_CHECKPOINTING": str(profile.gradient_checkpointing).lower(),
        "PULSE_X2_EFFECTIVE_BATCH_SIZE": str(profile.effective_batch_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--github-env", type=Path, required=True)
    args = parser.parse_args()

    profile = select_training_profile(args.memory_mib)
    values = github_env_values(profile)
    args.github_env.parent.mkdir(parents=True, exist_ok=True)
    with args.github_env.open("a", encoding="utf-8") as stream:
        for key, value in values.items():
            stream.write(f"{key}={value}\n")

    print(
        "PULSE x2 GPU profile: "
        f"VRAM={args.memory_mib} MiB, micro_batch={profile.batch_size}, "
        f"accumulation={profile.gradient_accumulation_steps}, "
        f"effective_batch={profile.effective_batch_size}, "
        f"gradient_checkpointing={profile.gradient_checkpointing}, "
        f"workers={profile.num_workers}"
    )


if __name__ == "__main__":
    main()
