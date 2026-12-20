"""Deterministic CPU 3D direct-light reference renderer for V6 video/RTX data.

The renderer casts camera rays against moving/static spheres and a textured
floor, samples an area light stochastically, and writes aligned RGB/depth/
view-normal/albedo/backward-flow data. It is an auditable synthetic direct-light
renderer, not a multi-bounce path tracer or a game-engine renderer.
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

RENDERER_VERSION = "pulse-v6-cpu-3d-direct-light/1.1-multiscene"
LICENSE = "CC0-1.0"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
REPOSITORY = "https://github.com/brawlstarsssss4567-crypto/pulse-hud"
SPLITS = ("train", "validation", "test")
CAMERA_Z = 4.0
CAMERA_WIDTH = 4.8
CAMERA_HEIGHT = 3.2
FLOOR_Z = -1.05
DEPTH_FAR = 8.0
RADIANCE_PEAK = 6.0
RTX_TILE_SIZE = 64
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


def _sphere_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    center: tuple[float, float, float],
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nearest positive ray/sphere distance and hit mask."""
    offset = origin - np.asarray(center, dtype=np.float32)
    b = 2.0 * np.sum(offset * direction, axis=-1)
    c = np.sum(offset * offset, axis=-1) - radius * radius
    discriminant = b * b - 4.0 * c
    valid = discriminant >= 0.0
    root = np.sqrt(np.maximum(discriminant, 0.0))
    near = (-b - root) * 0.5
    far = (-b + root) * 0.5
    distance = np.where(near > 1e-4, near, far)
    valid &= distance > 1e-4
    distance = np.where(valid, distance, np.inf).astype(np.float32)
    return distance, valid


def _ray_sphere_occluded(
    origin: np.ndarray,
    direction: np.ndarray,
    max_distance: np.ndarray,
    center: tuple[float, float, float],
    radius: float,
) -> np.ndarray:
    distance, valid = _sphere_intersection(origin, direction, center, radius)
    return valid & (distance < (max_distance - 2e-3))


def _scene_geometry(seed: int, frame_index: int, frame_count: int) -> dict[str, Any]:
    """Resolve deterministic scene-family parameters, then animate only the main object."""
    scene_rng = np.random.default_rng(seed * 1_000_003 + 0x5EED)
    progress = frame_index / max(frame_count - 1, 1)
    phase = float(scene_rng.uniform(0.0, math.tau))
    main_base_x = float(scene_rng.uniform(-0.28, 0.28))
    main_base_y = float(scene_rng.uniform(-0.16, 0.16))
    motion_amplitude_x = float(scene_rng.uniform(0.34, 0.78))
    motion_amplitude_y = float(scene_rng.uniform(0.07, 0.24))
    motion_frequency = float(scene_rng.uniform(0.68, 1.32))
    main_z = float(scene_rng.uniform(-0.18, 0.04))
    main_center = (
        float(main_base_x + motion_amplitude_x * math.sin(progress * math.tau * motion_frequency + phase)),
        float(main_base_y + motion_amplitude_y * math.sin(progress * math.tau * 0.5 * motion_frequency + phase * 0.7)),
        main_z,
    )
    static_center = (
        float(scene_rng.uniform(-1.46, -0.82)),
        float(scene_rng.uniform(-0.24, 0.34)),
        float(scene_rng.uniform(-0.60, -0.40)),
    )
    main_radius = float(scene_rng.uniform(0.54, 0.78))
    static_radius = float(scene_rng.uniform(0.23, 0.35))
    light_center = (
        float(scene_rng.uniform(-2.25, 2.25)),
        float(scene_rng.uniform(1.95, 3.15)),
        float(scene_rng.uniform(2.85, 4.10)),
    )
    light_extent = (
        float(scene_rng.uniform(0.32, 0.78)),
        float(scene_rng.uniform(0.24, 0.64)),
        float(scene_rng.uniform(0.08, 0.22)),
    )
    return {
        "main_center": main_center,
        "static_center": static_center,
        "main_radius": main_radius,
        "static_radius": static_radius,
        "phase": phase,
        "light_center": light_center,
        "light_extent": light_extent,
        "stripe_frequency": float(scene_rng.uniform(11.0, 27.0)),
        "floor_tile_scale": float(scene_rng.uniform(2.2, 5.2)),
        "floor_wave_frequency": float(scene_rng.uniform(9.0, 21.0)),
        "specular_exponent": float(scene_rng.uniform(14.0, 56.0)),
        "light_power": float(scene_rng.uniform(2.6, 4.8)),
        "ambient_level": float(scene_rng.uniform(0.07, 0.15)),
        "main_specular": float(scene_rng.uniform(0.10, 0.27)),
        "static_specular": float(scene_rng.uniform(0.07, 0.18)),
        "floor_specular": float(scene_rng.uniform(0.025, 0.09)),
    }


def _shade_sample(
    width: int,
    height: int,
    seed: int,
    frame_index: int,
    frame_count: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    geometry = _scene_geometry(seed, frame_index, frame_count)
    main_center = geometry["main_center"]
    static_center = geometry["static_center"]
    main_radius = geometry["main_radius"]
    static_radius = geometry["static_radius"]
    phase = geometry["phase"]

    pixel_size_x = CAMERA_WIDTH / width
    pixel_size_y = CAMERA_HEIGHT / height
    y_index, x_index = np.mgrid[0:height, 0:width].astype(np.float32)
    jitter_x = rng.uniform(-0.5, 0.5, size=(height, width)).astype(np.float32)
    jitter_y = rng.uniform(-0.5, 0.5, size=(height, width)).astype(np.float32)
    world_x = (x_index + 0.5 + jitter_x) * pixel_size_x - CAMERA_WIDTH * 0.5
    world_y = CAMERA_HEIGHT * 0.5 - (y_index + 0.5 + jitter_y) * pixel_size_y

    position = np.stack((world_x, world_y, np.full_like(world_x, CAMERA_Z)), axis=-1)
    ray_direction = np.zeros_like(position)
    ray_direction[..., 2] = -1.0

    main_distance, main_hit = _sphere_intersection(
        position, ray_direction, main_center, main_radius
    )
    static_distance, static_hit = _sphere_intersection(
        position, ray_direction, static_center, static_radius
    )
    floor_distance = (CAMERA_Z - FLOOR_Z)
    floor_hit = np.ones((height, width), dtype=bool)

    nearest = np.full((height, width), floor_distance, dtype=np.float32)
    object_id = np.zeros((height, width), dtype=np.uint8)
    choose_main = main_hit & (main_distance < nearest)
    nearest[choose_main] = main_distance[choose_main]
    object_id[choose_main] = 1
    choose_static = static_hit & (static_distance < nearest)
    nearest[choose_static] = static_distance[choose_static]
    object_id[choose_static] = 2

    hit_position = position + ray_direction * nearest[..., None]
    normal = np.zeros_like(hit_position, dtype=np.float32)
    floor_mask = object_id == 0
    normal[floor_mask] = (0.0, 0.0, 1.0)
    main_mask = object_id == 1
    static_mask = object_id == 2
    normal[main_mask] = (
        hit_position[main_mask] - np.asarray(main_center, dtype=np.float32)
    ) / main_radius
    normal[static_mask] = (
        hit_position[static_mask] - np.asarray(static_center, dtype=np.float32)
    ) / static_radius
    normal_length = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = normal / np.maximum(normal_length, 1e-8)

    # Distinct material textures create a mix of large smooth regions and
    # fine-frequency detail for reconstruction/denoising analysis.
    hue = (seed % 17) / 17.0
    main_base = np.asarray((0.72 - 0.20 * hue, 0.20 + 0.35 * hue, 0.12 + 0.18 * (1.0 - hue)), dtype=np.float32)
    static_base = np.asarray((0.12 + 0.20 * hue, 0.42, 0.76 - 0.22 * hue), dtype=np.float32)
    stripe = 0.78 + 0.22 * (
        0.5 + 0.5 * np.sin(
            (hit_position[..., 0] + hit_position[..., 2]) * geometry["stripe_frequency"] + phase
        )
    )
    static_pattern = 0.84 + 0.16 * (
        0.5 + 0.5 * np.cos(hit_position[..., 1] * 24.0 - phase)
    )
    floor_checker = (
        np.floor((world_x + 2.4) * geometry["floor_tile_scale"]) + np.floor((world_y + 1.6) * geometry["floor_tile_scale"])
    ) % 2
    floor_pattern = 0.55 + 0.38 * floor_checker + 0.07 * (
        0.5 + 0.5 * np.sin(world_x * geometry["floor_wave_frequency"] + world_y * (geometry["floor_wave_frequency"] * 0.81) + phase)
    )
    albedo = np.empty((height, width, 3), dtype=np.float32)
    albedo[floor_mask] = (
        np.asarray((0.46, 0.48, 0.52), dtype=np.float32)
        * floor_pattern[floor_mask, None]
    )
    albedo[main_mask] = main_base[None, :] * stripe[main_mask, None]
    albedo[static_mask] = static_base[None, :] * static_pattern[static_mask, None]
    albedo = np.clip(albedo, 0.0, 1.0)

    # Stochastic area-light integration. The clean reference uses many samples;
    # the noisy input uses fewer samples from a separate deterministic stream.
    light_center = np.asarray(geometry["light_center"], dtype=np.float32)
    light_extent = np.asarray(geometry["light_extent"], dtype=np.float32)
    light_offset = rng.uniform(-1.0, 1.0, size=(height, width, 3)).astype(np.float32)
    light_position = light_center + light_offset * light_extent
    light_vector = light_position - hit_position
    light_distance = np.linalg.norm(light_vector, axis=-1)
    light_direction = light_vector / np.maximum(light_distance[..., None], 1e-6)
    ndotl = np.maximum(np.sum(normal * light_direction, axis=-1), 0.0)

    shadow_origin = hit_position + normal * 2e-3
    occluded_main = _ray_sphere_occluded(
        shadow_origin, light_direction, light_distance, main_center, main_radius
    )
    occluded_static = _ray_sphere_occluded(
        shadow_origin, light_direction, light_distance, static_center, static_radius
    )
    visible = ~(occluded_main | occluded_static)
    visible &= ndotl > 0.0

    attenuation = 1.0 / (0.55 + 0.12 * light_distance * light_distance)
    direct = geometry["light_power"] * ndotl * visible.astype(np.float32) * attenuation
    ambient = geometry["ambient_level"] + 0.025 * (normal[..., 2] > 0.5)
    diffuse = albedo * (ambient[..., None] + direct[..., None])

    view_direction = np.zeros_like(normal)
    view_direction[..., 2] = 1.0
    half_vector = light_direction + view_direction
    half_vector /= np.maximum(np.linalg.norm(half_vector, axis=-1, keepdims=True), 1e-6)
    specular_strength = np.where(
        object_id == 1,
        geometry["main_specular"],
        np.where(object_id == 2, geometry["static_specular"], geometry["floor_specular"]),
    )
    specular = (
        specular_strength
        * np.power(np.maximum(np.sum(normal * half_vector, axis=-1), 0.0), geometry["specular_exponent"])
        * visible.astype(np.float32)
        * attenuation
    )
    radiance = np.clip(diffuse + specular[..., None], 0.0, RADIANCE_PEAK).astype(np.float32)
    depth = np.clip(nearest / DEPTH_FAR, 0.0, 1.0)[..., None].astype(np.float32)
    return {
        "radiance": radiance,
        "depth": depth,
        "normal": normal.astype(np.float32),
        "albedo": albedo.astype(np.float32),
        "object_id": object_id,
        "main_center": np.asarray(main_center, dtype=np.float32),
        "geometry": geometry,
    }


def _render_radiance(
    width: int,
    height: int,
    seed: int,
    frame_index: int,
    frame_count: int,
    spp: int,
) -> dict[str, np.ndarray]:
    if spp < 1:
        raise ValueError("spp must be positive.")
    accumulators: dict[str, np.ndarray] = {}
    object_ids = None
    main_center = None
    for sample_index in range(spp):
        rng = np.random.default_rng(seed * 1_000_003 + frame_index * 1009 + sample_index * 7919)
        result = _shade_sample(width, height, seed, frame_index, frame_count, rng)
        for key in ("radiance", "depth", "normal", "albedo"):
            if key not in accumulators:
                accumulators[key] = result[key].astype(np.float64)
            else:
                accumulators[key] += result[key].astype(np.float64)
        if object_ids is None:
            object_ids = result["object_id"]
            main_center = result["main_center"]
    output = {
        key: (value / spp).astype(np.float32)
        for key, value in accumulators.items()
    }
    output["object_id"] = object_ids
    output["main_center"] = main_center
    return output


def _tone_map(radiance: np.ndarray) -> np.ndarray:
    mapped = np.maximum(radiance, 0.0) / (1.0 + np.maximum(radiance, 0.0))
    srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
    return np.round(srgb * 255.0).astype(np.uint8)


def _write_png(path: Path, pixels: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="RGB").save(path, format="PNG", compress_level=2)
    return _sha256_file(path)


def _write_motion(
    path: Path,
    previous: dict[str, np.ndarray],
    current: dict[str, np.ndarray],
    width: int,
    height: int,
) -> None:
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    pixel_per_world_x = width / CAMERA_WIDTH
    pixel_per_world_y = height / CAMERA_HEIGHT
    center_delta = current["main_center"] - previous["main_center"]
    flow_hr_x = np.zeros((height, width), dtype=np.float32)
    flow_hr_y = np.zeros((height, width), dtype=np.float32)
    moving = current["object_id"] == 1
    flow_hr_x[moving] = -center_delta[0] * pixel_per_world_x
    flow_hr_y[moving] = center_delta[1] * pixel_per_world_y

    previous_x = np.clip(np.rint(grid_x + flow_hr_x).astype(np.int32), 0, width - 1)
    previous_y = np.clip(np.rint(grid_y + flow_hr_y).astype(np.int32), 0, height - 1)
    previous_ids = previous["object_id"][previous_y, previous_x]
    confidence_hr = (previous_ids == current["object_id"]).astype(np.float32)

    low_h, low_w = height // 2, width // 2
    backward_flow = np.stack(
        (flow_hr_x[::2, ::2] * 0.5, flow_hr_y[::2, ::2] * 0.5),
        axis=0,
    ).astype(np.float32)
    motion_confidence = confidence_hr[::2, ::2][None, ...].astype(np.float32)
    guides_hr = np.concatenate(
        (current["depth"], current["normal"], current["albedo"]), axis=-1
    )
    scene_guides = np.moveaxis(guides_hr[::2, ::2, :], -1, 0).astype(np.float32)
    if backward_flow.shape != (2, low_h, low_w):
        raise RuntimeError("3D renderer emitted an invalid backward-flow tensor.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        backward_flow=backward_flow,
        motion_confidence=motion_confidence,
        scene_guides=scene_guides,
    )


def render_reference_3d_datasets(
    output_dir: Path,
    *,
    width: int = 128,
    height: int = 128,
    frames_per_source: int = 18,
    sources_per_split: int = 2,
    noisy_spp: int = 1,
    reference_spp: int = 12,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Generate whole-source-split video, temporal and paired radiance datasets."""
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing 3D reference dataset: {output}")
    if width < 128 or height < 128 or width % 2 or height % 2:
        raise ValueError("width and height must be even and at least 128 pixels.")
    if frames_per_source < 18:
        raise ValueError("frames_per_source must be at least 18 for Motion training triplets.")
    if sources_per_split < 1 or seed < 0:
        raise ValueError("sources_per_split must be positive and seed cannot be negative.")
    if noisy_spp < 1 or reference_spp <= noisy_spp:
        raise ValueError("reference_spp must be greater than noisy_spp.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pulse-v6-3d-reference-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        temporal_root = staging / "temporal"
        framegen_root = staging / "framegen"
        rtx_root = staging / "rtx"
        temporal_sources: list[dict[str, Any]] = []
        framegen_sources: list[dict[str, Any]] = []
        rtx_sources: list[dict[str, Any]] = []
        frame_counts: dict[str, int] = {}
        temporal_samples = 0
        rtx_tile_counts = {split: 0 for split in SPLITS}

        for split_index, split in enumerate(SPLITS):
            framegen_split = "val" if split == "validation" else split
            frame_counts[framegen_split] = 0
            for source_number in range(sources_per_split):
                source_id = f"{split}-3d-scene-{source_number + 1:02d}"
                scene_seed = seed + split_index * 1009 + source_number * 97
                scene_identity = _hash_text(
                    f"{RENDERER_VERSION}|{source_id}|{scene_seed}|{width}|{height}|{frames_per_source}"
                )
                title = f"PULSE synthetic 3D direct-light scene {source_id}"
                source_url = (
                    f"{REPOSITORY}/blob/pulse-v6-roadmap-integration/"
                    "payload/part4/v6/pulse_v6_reference_renderer_3d.py"
                )
                attribution = (
                    "Original synthetic 3D scene, geometry and radiance generated by the PULSE V6 CPU reference renderer."
                )

                frames: list[dict[str, np.ndarray]] = []
                sequence_digest = hashlib.sha256()
                frame_folder = framegen_root / framegen_split / source_id
                for frame_index in range(frames_per_source):
                    rendered = _render_radiance(
                        width, height, scene_seed, frame_index, frames_per_source,
                        max(2, min(reference_spp, 6)),
                    )
                    frames.append(rendered)
                    image_path = frame_folder / f"frame_{frame_index + 1:08d}.png"
                    image_hash = _write_png(image_path, _tone_map(rendered["radiance"]))
                    sequence_digest.update(bytes.fromhex(image_hash))
                    frame_counts[framegen_split] += 1

                temporal_samples_for_source = []
                for frame_index in range(1, frames_per_source):
                    previous = frames[frame_index - 1]
                    current = frames[frame_index]
                    sample_id = f"{source_id}-pair-{frame_index:04d}"
                    sample_folder = temporal_root / split / source_id / sample_id
                    previous_path = sample_folder / "previous.png"
                    current_path = sample_folder / "current.png"
                    motion_path = sample_folder / "motion.npz"
                    previous_hash = _write_png(previous_path, _tone_map(previous["radiance"]))
                    current_hash = _write_png(current_path, _tone_map(current["radiance"]))
                    _write_motion(motion_path, previous, current, width, height)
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
                    "id": source_id,
                    "split": split,
                    "source_sha256": scene_identity,
                    "title": title,
                    "source_url": source_url,
                    "license": LICENSE,
                    "license_url": LICENSE_URL,
                    "attribution": attribution,
                    "training_allowed": True,
                    "commercial_use_allowed": True,
                    "renderer": RENDERER_VERSION,
                    "renderer_kind": "3D multi-scene sphere/floor direct-light ray casting with randomized per-source geometry, area-light and material families",
                    "samples": temporal_samples_for_source,
                })
                framegen_sources.append({
                    "id": source_id,
                    "split": framegen_split,
                    "video_sha256": sequence_digest.hexdigest(),
                    "file": f"synthetic-{source_id}.sequence",
                    "title": title,
                    "source_url": source_url,
                    "license": LICENSE,
                    "license_url": LICENSE_URL,
                    "attribution": attribution,
                    "commercial_use_allowed": True,
                    "training_use_confirmed": True,
                    "source_kind": "synthetic_3d_direct_light_frame_sequence",
                    "renderer": RENDERER_VERSION,
                })

                # Independent 64x64 noisy/clean radiance pair with G-buffer guides.
                rtx_noisy = _render_radiance(
                    RTX_TILE_SIZE, RTX_TILE_SIZE, scene_seed + 17777,
                    frames_per_source // 2, frames_per_source, noisy_spp,
                )
                rtx_clean = _render_radiance(
                    RTX_TILE_SIZE, RTX_TILE_SIZE, scene_seed + 17777,
                    frames_per_source // 2, frames_per_source, reference_spp,
                )
                relative = f"tiles/{split}/{source_id}-tile-0001.npz"
                tile_path = rtx_root / relative
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    tile_path,
                    noisy_color=rtx_noisy["radiance"].astype(np.float32),
                    clean_color=rtx_clean["radiance"].astype(np.float32),
                    linear_depth=rtx_clean["depth"].astype(np.float32),
                    view_normals=rtx_clean["normal"].astype(np.float32),
                    diffuse_albedo=rtx_clean["albedo"].astype(np.float32),
                )
                tile_hash = _sha256_file(tile_path)
                rtx_sources.append({
                    "scene_id": source_id,
                    "source_group_id": source_id,
                    "source_sha256": scene_identity,
                    "split": split,
                    "source_url": source_url,
                    "attribution": attribution,
                    "license": LICENSE,
                    "license_url": LICENSE_URL,
                    "commercial_use_allowed": True,
                    "training_use_confirmed": True,
                    "render_engine": "PULSE CPU 3D Direct-Light Reference Renderer",
                    "render_engine_version": RENDERER_VERSION,
                    "clean_reference_method": (
                        f"Mean linear radiance from {reference_spp} deterministic stochastic area-light samples; "
                        "single-bounce direct-light reference, not multi-bounce path tracing."
                    ),
                    "noisy_spp": noisy_spp,
                    "reference_spp": reference_spp,
                    "tiles": [{
                        "tile_id": "tile-0001",
                        "file": relative,
                        "sha256": tile_hash,
                    }],
                })
                rtx_tile_counts[split] += 1

        temporal_manifest = {
            "schema_version": 1,
            "dataset_provenance": (
                f"{RENDERER_VERSION}; original synthetic 3D direct-light scenes; "
                "CC0-1.0; complete source scenes isolated across train/validation/test."
            ),
            "split_policy": "whole-source-video; no source sequence crosses train/validation/test",
            "renderer": RENDERER_VERSION,
            "sources": temporal_sources,
        }
        temporal_root.mkdir(parents=True, exist_ok=True)
        (temporal_root / "astra_temporal_manifest.json").write_text(
            json.dumps(temporal_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (temporal_root / "ATTRIBUTION.txt").write_text(
            "Original synthetic 3D reference scenes generated by the PULSE V6 CPU renderer.\n"
            f"Renderer: {RENDERER_VERSION}\nLicense: {LICENSE} ({LICENSE_URL})\n"
            "This is a direct-light ray renderer with stochastic area-light sampling, not multi-bounce path tracing.\n",
            encoding="utf-8",
        )

        framegen_root.mkdir(parents=True, exist_ok=True)
        framegen_manifest = {
            "schema_version": 2,
            "split_policy": "whole-source-video; no source video crosses train/val/test",
            "extraction_fps": 30.0,
            "renderer": RENDERER_VERSION,
            "frame_counts": frame_counts,
            "sources": framegen_sources,
        }
        (framegen_root / "dataset_sources.json").write_text(
            json.dumps(framegen_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (framegen_root / "ATTRIBUTION.txt").write_text(
            "Original synthetic 3D frame sequences generated by PULSE V6 CPU renderer.\n"
            f"Renderer: {RENDERER_VERSION}\nLicense: {LICENSE} ({LICENSE_URL})\n"
            "Source scenes are isolated whole between train/validation/test.\n",
            encoding="utf-8",
        )

        rtx_root.mkdir(parents=True, exist_ok=True)
        rtx_manifest = {
            "schema_version": 1,
            "pipeline": "PULSE_RTX_NEURAL_DENOISE",
            "tile_size": RTX_TILE_SIZE,
            "radiance_encoding": "linear_rgb_float32",
            "radiance_peak": RADIANCE_PEAK,
            "depth_far": DEPTH_FAR,
            "guide_order": GUIDE_ORDER,
            "dataset_kind": "synthetic_3d_direct_light_reference",
            "renderer": RENDERER_VERSION,
            "split_policy": "whole-source-scene; no source group crosses train/validation/test",
            "scenes": rtx_sources,
        }
        (rtx_root / "rt_denoise_manifest.json").write_text(
            json.dumps(rtx_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (rtx_root / "ATTRIBUTION.txt").write_text(
            "Original synthetic noisy/clean radiance pairs and G-buffer guides generated by PULSE V6 CPU renderer.\n"
            f"Renderer: {RENDERER_VERSION}\nLicense: {LICENSE} ({LICENSE_URL})\n"
            "Single-bounce direct-light sampling is used for clean references; not a path-traced production corpus.\n",
            encoding="utf-8",
        )

        summary = {
            "schema_version": 1,
            "renderer": RENDERER_VERSION,
            "renderer_kind": "3D direct-light ray renderer with stochastic area-light sampling",
            "license": LICENSE,
            "width": width,
            "height": height,
            "frames_per_source": frames_per_source,
            "sources_per_split": sources_per_split,
            "temporal_samples": temporal_samples,
            "framegen_frames_by_split": frame_counts,
            "rtx_tiles_by_split": rtx_tile_counts,
            "rtx_noisy_spp": noisy_spp,
            "rtx_reference_spp": reference_spp,
            "source_group_split_verified": True,
            "scene_family_variation": "deterministic per-source object position/radius, motion path, area-light position/extent, floor texture frequency and specular response",
            "limitations": [
                "single-bounce direct-light renderer, not multi-bounce path tracing",
                "simple spheres and textured floor, not a game scene or production material library",
                "synthetic data for pipeline validation and research warm-up, not evidence of production denoiser quality",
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
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--frames-per-source", type=int, default=18)
    parser.add_argument("--sources-per-split", type=int, default=2)
    parser.add_argument("--noisy-spp", type=int, default=1)
    parser.add_argument("--reference-spp", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    print(json.dumps(
        render_reference_3d_datasets(
            args.output,
            width=args.width,
            height=args.height,
            frames_per_source=args.frames_per_source,
            sources_per_split=args.sources_per_split,
            noisy_spp=args.noisy_spp,
            reference_spp=args.reference_spp,
            seed=args.seed,
        ),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
