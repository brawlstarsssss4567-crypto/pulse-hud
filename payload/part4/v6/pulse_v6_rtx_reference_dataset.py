"""Deterministic CC0 synthetic radiance pairs for RTX pipeline smoke tests only.

This is not a substitute for Blender Cycles/path-traced training captures. It
provides a tiny offline dataset so the denoiser's audit/train/test path can be
verified without GPU hardware, external media, paid services or large downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


RENDERER_VERSION = "pulse-v6-synthetic-radiance/1.0"
LICENSE = "CC0-1.0"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
REPOSITORY = "https://github.com/brawlstarsssss4567-crypto/pulse-hud"
SPLITS = ("train", "validation", "test")
TILE_SIZE = 64
GUIDE_ORDER = [
    "noisy_color.rgb",
    "linear_depth.r",
    "view_normals.xyz",
    "diffuse_albedo.rgb",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _render_tile(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:TILE_SIZE, 0:TILE_SIZE].astype(np.float32)
    xf = x / float(TILE_SIZE - 1)
    yf = y / float(TILE_SIZE - 1)
    phase = (seed % 313) / 313.0 * 6.283185307179586

    # A deterministic HDR-like radiance field with smooth lighting and fine texture.
    wave = 0.5 + 0.5 * np.sin(x * 0.37 + np.cos(y * 0.19 + phase))
    checker = ((x.astype(np.int32) // 4 + y.astype(np.int32) // 4) % 2).astype(np.float32)
    red = 0.18 + 0.40 * xf + 0.12 * wave + 0.035 * checker
    green = 0.16 + 0.38 * yf + 0.10 * np.cos(x * 0.21 - phase) ** 2 + 0.025 * (1.0 - checker)
    blue = 0.22 + 0.28 * (1.0 - xf) + 0.12 * np.sin((x + y) * 0.13 + phase) ** 2
    clean = np.stack((red, green, blue), axis=-1).astype(np.float32)
    clean = np.clip(clean, 0.02, 0.96)

    # The noise level is deliberately measurable and seeded for reproducibility.
    sigma = 0.055 + 0.01 * ((seed % 5) / 4.0)
    noisy = np.clip(clean + rng.normal(0.0, sigma, size=clean.shape), 0.0, 1.0).astype(np.float32)

    depth = (0.18 + 0.70 * (0.65 * xf + 0.35 * yf))[..., None].astype(np.float32)
    normals = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.float32)
    nx = (xf - 0.5) * 0.20
    ny = (yf - 0.5) * 0.20
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    normals[..., 0] = nx
    normals[..., 1] = ny
    normals[..., 2] = nz
    normal_lengths = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = (normals / np.maximum(normal_lengths, 1e-8)).astype(np.float32)

    albedo = np.stack((
        0.12 + 0.75 * xf,
        0.15 + 0.72 * yf,
        0.20 + 0.55 * (1.0 - xf * yf),
    ), axis=-1).astype(np.float32)
    return {
        "noisy_color": noisy,
        "clean_color": clean,
        "linear_depth": depth,
        "view_normals": normals,
        "diffuse_albedo": np.clip(albedo, 0.0, 1.0),
    }


def render_reference_rtx_dataset(
    output_dir: Path,
    *,
    sources_per_split: int = 1,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Build source-isolated train/validation/test data for fast CPU smoke tests."""
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing RTX reference data: {output}")
    if sources_per_split < 1 or seed < 0:
        raise ValueError("sources_per_split must be positive and seed cannot be negative.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pulse-v6-rtx-reference-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        scenes: list[dict[str, Any]] = []
        tile_counts = {split: 0 for split in SPLITS}

        for split_index, split in enumerate(SPLITS):
            for source_number in range(sources_per_split):
                scene_id = f"{split}-scene-{source_number + 1:02d}"
                group_id = f"{split}-source-{source_number + 1:02d}"
                scene_seed = seed + split_index * 1009 + source_number * 97
                arrays = _render_tile(scene_seed)
                relative = f"tiles/{split}/{scene_id}-tile-0001.npz"
                tile_path = staging / relative
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(tile_path, **arrays)
                tile_hash = _sha256_file(tile_path)
                scenes.append({
                    "scene_id": scene_id,
                    "source_group_id": group_id,
                    "source_sha256": _hash_text(
                        f"{RENDERER_VERSION}|{scene_id}|{scene_seed}|{TILE_SIZE}"
                    ),
                    "split": split,
                    "source_url": (
                        f"{REPOSITORY}/blob/pulse-v6-roadmap-integration/"
                        "payload/part4/v6/pulse_v6_rtx_reference_dataset.py"
                    ),
                    "attribution": (
                        "Original deterministic synthetic radiance pair generated by the PULSE V6 reference dataset tool."
                    ),
                    "license": LICENSE,
                    "license_url": LICENSE_URL,
                    "commercial_use_allowed": True,
                    "training_use_confirmed": True,
                    "render_engine": "PULSE Synthetic Radiance Reference",
                    "render_engine_version": RENDERER_VERSION,
                    "clean_reference_method": (
                        "Deterministic analytic linear-radiance field before seeded additive sensor/render noise."
                    ),
                    "noisy_spp": 4,
                    "reference_spp": 128,
                    "tiles": [{
                        "tile_id": "tile-0001",
                        "file": relative,
                        "sha256": tile_hash,
                    }],
                })
                tile_counts[split] += 1

        manifest = {
            "schema_version": 1,
            "pipeline": "PULSE_RTX_NEURAL_DENOISE",
            "tile_size": TILE_SIZE,
            "radiance_encoding": "linear_rgb_float32",
            "radiance_peak": 1.0,
            "depth_far": 100.0,
            "guide_order": GUIDE_ORDER,
            "dataset_kind": "synthetic_smoke_only",
            "renderer": RENDERER_VERSION,
            "split_policy": "whole-source-group; train/validation/test source groups are disjoint",
            "scenes": scenes,
        }
        (staging / "rt_denoise_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (staging / "ATTRIBUTION.txt").write_text(
            "Original synthetic radiance fields generated deterministically by PULSE V6.\n"
            f"Renderer: {RENDERER_VERSION}\nLicense: {LICENSE} ({LICENSE_URL})\n"
            "No third-party photos, videos, meshes, textures, fonts or HDRIs are used.\n"
            "This smoke dataset is not a substitute for physically rendered Blender Cycles pairs.\n",
            encoding="utf-8",
        )
        summary = {
            "schema_version": 1,
            "dataset_kind": "synthetic_smoke_only",
            "renderer": RENDERER_VERSION,
            "license": LICENSE,
            "tile_size": TILE_SIZE,
            "tile_counts": tile_counts,
            "source_groups_per_split": {
                split: sources_per_split for split in SPLITS
            },
            "limitations": [
                "analytic synthetic radiance and seeded noise, not path-traced images",
                "intended only to validate dataset audit, trainer, checkpoint and test evaluator",
            ],
        }
        (staging / "reference_dataset_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.rename(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sources-per-split", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    print(json.dumps(
        render_reference_rtx_dataset(
            args.output, sources_per_split=args.sources_per_split, seed=args.seed
        ),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
