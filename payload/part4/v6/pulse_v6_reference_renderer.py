"""Deterministic CPU 2.5D reference renderer for synthetic PULSE sequences.

This renderer is for repeatable model/ABI tests. It is not a game renderer,
path tracer or photorealistic dataset. No external media or paid compute is used.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

RENDERER_VERSION = "pulse-v6-procedural-reference/1.0"
LICENSE = "CC0-1.0"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
REPOSITORY = "https://github.com/brawlstarsssss4567-crypto/pulse-hud"
SPLITS = ("train", "validation", "test")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _render_frame(width: int, height: int, frame_index: int, frame_count: int, seed: int):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    progress = frame_index / max(frame_count - 1, 1)
    phase = (seed % 997) / 997.0 * math.tau
    center_x = width * (0.30 + 0.38 * progress)
    center_y = height * (0.50 + 0.035 * math.sin(progress * math.tau + phase))
    radius = min(width, height) * (0.145 + (seed % 7) * 0.002)
    nx = (xx - center_x) / radius
    ny = (yy - center_y) / radius
    radius_squared = nx * nx + ny * ny
    mask = radius_squared <= 1.0
    normal_z = np.sqrt(np.clip(1.0 - radius_squared, 0.0, 1.0)).astype(np.float32)
    grid = (np.sin(xx * 0.31 + phase) * np.cos(yy * 0.27 - phase)).astype(np.float32)
    weave = (np.sin((xx + yy) * 0.73) * 0.5 + 0.5).astype(np.float32)
    background = np.stack((
        0.08 + 0.19 * xx / max(width - 1, 1) + 0.025 * grid,
        0.12 + 0.20 * yy / max(height - 1, 1) + 0.020 * np.cos(xx * 0.17 + phase),
        0.23 + 0.11 * (1.0 - yy / max(height - 1, 1)) + 0.025 * np.sin((xx + yy) * 0.12),
    ), axis=-1).astype(np.float32)
    background += (weave * 0.018)[..., None]
    albedo = np.clip(background.copy(), 0.0, 1.0)
    hue = (seed % 11) / 11.0
    object_color = np.array((0.72 - 0.18 * hue, 0.20 + 0.32 * hue, 0.10 + 0.16 * (1.0 - hue)), dtype=np.float32)
    stripes = (0.88 + 0.12 * np.sin((xx * 0.48 + yy * 0.19) + phase)).astype(np.float32)
    sphere_shading = (0.62 + 0.38 * normal_z).astype(np.float32)
    object_albedo = np.broadcast_to(object_color, (height, width, 3)).copy()
    albedo[mask] = (object_albedo * stripes[..., None])[mask]
    rgb = background.copy()
    rgb[mask] = (object_albedo * (stripes * sphere_shading)[..., None])[mask]
    rgb8 = np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    depth = np.full((height, width), 0.82, dtype=np.float32)
    depth[mask] = 0.28 + 0.06 * (1.0 - normal_z[mask])
    normal_x = np.zeros((height, width), dtype=np.float32)
    normal_y = np.zeros((height, width), dtype=np.float32)
    normal_x[mask] = nx[mask] * 0.85
    normal_y[mask] = -ny[mask] * 0.85
    normals = np.stack((normal_x, normal_y, np.where(mask, normal_z, 1.0)), axis=-1).astype(np.float32)
    return rgb8, {
        "mask": mask, "center_x": float(center_x), "center_y": float(center_y),
        "depth": depth, "normals": normals,
        "albedo": np.clip(albedo, 0.0, 1.0).astype(np.float32),
    }


def _write_png(path: Path, pixels: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="RGB").save(path, format="PNG", optimize=False)
    return _sha256_file(path)


def _write_temporal_motion(path: Path, previous: dict[str, Any], current: dict[str, Any], width: int, height: int) -> None:
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    dx = current["center_x"] - previous["center_x"]
    dy = current["center_y"] - previous["center_y"]
    previous_x = np.clip(np.rint(grid_x - dx).astype(np.int32), 0, width - 1)
    previous_y = np.clip(np.rint(grid_y - dy).astype(np.int32), 0, height - 1)
    previous_mask = previous["mask"][previous_y, previous_x]
    current_mask = current["mask"]
    disoccluded = (current_mask & ~previous_mask) | (previous["mask"] & ~current_mask)
    confidence_hr = np.ones((height, width), dtype=np.float32)
    confidence_hr[disoccluded] = 0.0
    flow_x_hr = np.zeros((height, width), dtype=np.float32)
    flow_y_hr = np.zeros((height, width), dtype=np.float32)
    flow_x_hr[current_mask] = -dx
    flow_y_hr[current_mask] = -dy
    low_h, low_w = height // 2, width // 2
    backward_flow = np.stack((
        flow_x_hr[::2, ::2] * 0.5,
        flow_y_hr[::2, ::2] * 0.5,
    ), axis=0).astype(np.float32)
    motion_confidence = confidence_hr[::2, ::2][None, ...].astype(np.float32)
    guides_hr = np.concatenate((
        current["depth"][..., None], current["normals"], current["albedo"],
    ), axis=-1)
    scene_guides = np.moveaxis(guides_hr[::2, ::2, :], -1, 0).astype(np.float32)
    if backward_flow.shape != (2, low_h, low_w):
        raise RuntimeError("Reference renderer generated an invalid backward-flow tensor.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, backward_flow=backward_flow,
        motion_confidence=motion_confidence, scene_guides=scene_guides,
    )


def render_reference_datasets(
    output_dir: Path, *, width: int = 128, height: int = 128,
    frames_per_source: int = 18, sources_per_split: int = 2,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Generate an audited temporal corpus and FrameGen-ready train/val/test data."""
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing reference dataset: {output}")
    if width < 128 or height < 128 or width % 2 or height % 2:
        raise ValueError("width and height must be even and at least 128 pixels.")
    if frames_per_source < 18:
        raise ValueError("frames_per_source must be at least 18 for validation coverage.")
    if sources_per_split < 1 or seed < 0:
        raise ValueError("sources_per_split must be positive and seed cannot be negative.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pulse-v6-reference-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        temporal_root, framegen_root = staging / "temporal", staging / "framegen"
        temporal_sources: list[dict[str, Any]] = []
        framegen_sources: list[dict[str, Any]] = []
        frame_counts: dict[str, int] = {}
        temporal_samples = 0

        for split_index, split in enumerate(SPLITS):
            framegen_split = "val" if split == "validation" else split
            frame_counts[framegen_split] = 0
            for source_number in range(sources_per_split):
                source_id = f"{split}-scene-{source_number + 1:02d}"
                scene_seed = seed + split_index * 1009 + source_number * 97
                source_sha = _digest_text(
                    f"{RENDERER_VERSION}|{source_id}|{scene_seed}|{width}|{height}|{frames_per_source}"
                )
                title = f"Synthetic procedural scene {source_id}"
                source_url = (
                    f"{REPOSITORY}/blob/pulse-v6-roadmap-integration/"
                    "payload/part4/v6/pulse_v6_reference_renderer.py"
                )
                attribution = "Original synthetic images generated by the PULSE V6 CPU Reference Renderer."
                frames = []
                sequence_digest = hashlib.sha256()
                frame_folder = framegen_root / framegen_split / source_id
                for frame_index in range(frames_per_source):
                    rendered = _render_frame(width, height, frame_index, frames_per_source, scene_seed)
                    frames.append(rendered)
                    image_path = frame_folder / f"frame_{frame_index + 1:08d}.png"
                    image_hash = _write_png(image_path, rendered[0])
                    sequence_digest.update(bytes.fromhex(image_hash))
                    frame_counts[framegen_split] += 1

                temporal_samples_for_source = []
                for frame_index in range(1, frames_per_source):
                    previous_pixels, previous_meta = frames[frame_index - 1]
                    current_pixels, current_meta = frames[frame_index]
                    sample_id = f"{source_id}-pair-{frame_index:04d}"
                    sample_folder = temporal_root / split / source_id / sample_id
                    previous_path, current_path = sample_folder / "previous.png", sample_folder / "current.png"
                    motion_path = sample_folder / "motion.npz"
                    previous_hash = _write_png(previous_path, previous_pixels)
                    current_hash = _write_png(current_path, current_pixels)
                    _write_temporal_motion(motion_path, previous_meta, current_meta, width, height)
                    temporal_samples_for_source.append({
                        "id": sample_id,
                        "previous_hr": previous_path.relative_to(temporal_root).as_posix(),
                        "current_hr": current_path.relative_to(temporal_root).as_posix(),
                        "motion_npz": motion_path.relative_to(temporal_root).as_posix(),
                        "sha256": {
                            "previous_hr": previous_hash,
                            "current_hr": current_hash,
                            "motion_npz": _sha256_file(motion_path),
                        },
                    })
                    temporal_samples += 1

                temporal_sources.append({
                    "id": source_id, "split": split, "source_sha256": source_sha,
                    "title": title, "source_url": source_url, "license": LICENSE,
                    "license_url": LICENSE_URL, "attribution": attribution,
                    "training_allowed": True, "commercial_use_allowed": True,
                    "renderer": RENDERER_VERSION, "samples": temporal_samples_for_source,
                })
                framegen_sources.append({
                    "id": source_id, "split": framegen_split,
                    "video_sha256": sequence_digest.hexdigest(),
                    "file": f"synthetic-{source_id}.sequence",
                    "title": title, "source_url": source_url, "license": LICENSE,
                    "license_url": LICENSE_URL, "attribution": attribution,
                    "commercial_use_allowed": True, "training_use_confirmed": True,
                    "source_kind": "synthetic_frame_sequence", "renderer": RENDERER_VERSION,
                })

        temporal_manifest = {
            "schema_version": 1,
            "dataset_provenance": (
                f"{RENDERER_VERSION}; original deterministic synthetic scenes; "
                "CC0-1.0; source-level train/validation/test isolation."
            ),
            "split_policy": "whole-source-video; no source sequence crosses train/validation/test",
            "renderer": RENDERER_VERSION,
            "sources": temporal_sources,
        }
        (temporal_root / "astra_temporal_manifest.json").write_text(
            json.dumps(temporal_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (temporal_root / "ATTRIBUTION.txt").write_text(
            "Original synthetic images and motion guides generated by PULSE V6 CPU Reference Renderer.\n"
            f"Renderer: {RENDERER_VERSION}\nLicense: {LICENSE} ({LICENSE_URL})\n"
            "No third-party photographs, videos, meshes, textures, fonts or HDRIs are used.\n",
            encoding="utf-8",
        )
        framegen_manifest = {
            "schema_version": 2,
            "split_policy": "whole-source-video; no source video crosses train/val/test",
            "extraction_fps": 30.0, "renderer": RENDERER_VERSION,
            "frame_counts": frame_counts, "sources": framegen_sources,
        }
        (framegen_root / "dataset_sources.json").write_text(
            json.dumps(framegen_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (framegen_root / "ATTRIBUTION.txt").write_text(
            "Original synthetic frame sequences generated by PULSE V6 CPU Reference Renderer.\n"
            f"Renderer: {RENDERER_VERSION}\nLicense: {LICENSE} ({LICENSE_URL})\n"
            "Each source sequence is assigned wholly to exactly one split.\n",
            encoding="utf-8",
        )
        summary = {
            "schema_version": 1, "renderer": RENDERER_VERSION, "license": LICENSE,
            "width": width, "height": height,
            "frames_per_source": frames_per_source, "sources_per_split": sources_per_split,
            "framegen_frames_by_split": frame_counts, "temporal_samples": temporal_samples,
            "temporal_source_groups_by_split": {split: sources_per_split for split in SPLITS},
            "framegen_source_groups_by_split": {
                "train": sources_per_split, "val": sources_per_split, "test": sources_per_split,
            },
            "limitations": [
                "procedural 2.5D CPU renderer, not a game renderer or path tracer",
                "synthetic motion and guides are suitable for pipeline smoke tests, not production quality claims",
            ],
        }
        (staging / "reference_dataset_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--frames-per-source", type=int, default=18)
    parser.add_argument("--sources-per-split", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    report = render_reference_datasets(
        args.output, width=args.width, height=args.height,
        frames_per_source=args.frames_per_source,
        sources_per_split=args.sources_per_split, seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
