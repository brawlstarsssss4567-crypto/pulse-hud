#!/usr/bin/env python3
"""Audit paired noisy/clean path-traced render tiles for PULSE RTX Neural Denoiser."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

MANIFEST_NAME = "rt_denoise_manifest.json"
REQUIRED_ARRAYS = {
    "noisy_color": 3,
    "clean_color": 3,
    "linear_depth": 1,
    "view_normals": 3,
    "diffuse_albedo": 3,
}
SPLITS = ("train", "validation", "test")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read RTX denoising manifest: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RuntimeError("Unsupported RTX denoising manifest schema.")
    if payload.get("pipeline") != "PULSE_RTX_NEURAL_DENOISE":
        raise RuntimeError("Manifest pipeline must be PULSE_RTX_NEURAL_DENOISE.")
    if payload.get("tile_size") != 64:
        raise RuntimeError("RTX denoising dataset must use the 64x64 mobile tile ABI.")
    if payload.get("radiance_encoding") != "linear_rgb_float32":
        raise RuntimeError("Radiance must be stored as float32 linear RGB.")
    peak = payload.get("radiance_peak")
    if isinstance(peak, bool) or not isinstance(peak, (int, float)) or not math.isfinite(float(peak)) or float(peak) <= 0:
        raise RuntimeError("radiance_peak must be a positive finite number.")
    depth_far = payload.get("depth_far")
    if isinstance(depth_far, bool) or not isinstance(depth_far, (int, float)) or not math.isfinite(float(depth_far)) or float(depth_far) <= 0:
        raise RuntimeError("depth_far must be a positive finite number.")
    if payload.get("guide_order") != [
        "noisy_color.rgb", "linear_depth.r", "view_normals.xyz", "diffuse_albedo.rgb"
    ]:
        raise RuntimeError("Guide channel order does not match the PULSE Neural Denoiser ABI.")
    scenes = payload.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise RuntimeError("Manifest must contain a non-empty scenes array.")
    return payload


def _validate_tile(path: Path, tile_size: int, radiance_peak: float) -> float:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(REQUIRED_ARRAYS):
                raise RuntimeError(f"{path.name} must contain exactly {sorted(REQUIRED_ARRAYS)}.")
            arrays: dict[str, np.ndarray] = {}
            for name, channels in REQUIRED_ARRAYS.items():
                value = archive[name]
                expected_shape = (tile_size, tile_size, channels)
                if value.shape != expected_shape:
                    raise RuntimeError(f"{path.name}:{name} has shape {value.shape}, expected {expected_shape}.")
                if value.dtype != np.float32:
                    raise RuntimeError(f"{path.name}:{name} must be float32.")
                if not np.isfinite(value).all():
                    raise RuntimeError(f"{path.name}:{name} contains NaN or infinity.")
                arrays[name] = value

            for name in ("noisy_color", "clean_color"):
                value = arrays[name]
                if float(value.min()) < 0.0 or float(value.max()) > radiance_peak:
                    raise RuntimeError(f"{path.name}:{name} must be in [0, radiance_peak].")
            # A denoising pair with identical noisy/reference radiance can silently
            # train an identity mapping. Reject it before the data enters a run.
            pair_delta_mae = float(
                np.mean(
                    np.abs(
                        arrays["noisy_color"].astype(np.float64)
                        - arrays["clean_color"].astype(np.float64)
                    )
                )
            )
            if not math.isfinite(pair_delta_mae) or pair_delta_mae <= 1e-8:
                raise RuntimeError(
                    f"{path.name}: noisy_color and clean_color are identical or "
                    "too close to provide denoising supervision."
                )
            albedo = arrays["diffuse_albedo"]
            if float(albedo.min()) < 0.0 or float(albedo.max()) > 1.0:
                raise RuntimeError(f"{path.name}:diffuse_albedo must be normalized to [0,1].")
            depth = arrays["linear_depth"]
            if float(depth.min()) < 0.0 or float(depth.max()) > 1.0:
                raise RuntimeError(f"{path.name}:linear_depth must be normalized to [0,1].")
            normals = arrays["view_normals"]
            normal_lengths = np.linalg.norm(normals, axis=2)
            if float(normal_lengths.min()) < 0.25 or float(normal_lengths.max()) > 1.75:
                raise RuntimeError(f"{path.name}:view_normals must be valid non-zero signed normals.")
            return pair_delta_mae
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"Cannot read valid NPZ tile {path}: {error}") from error


def audit_rt_denoise_dataset(data_root: Path) -> dict[str, Any]:
    manifest_path = data_root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing {MANIFEST_NAME} in {data_root}.")
    manifest = _load_manifest(manifest_path)
    tile_size = int(manifest["tile_size"])
    radiance_peak = float(manifest["radiance_peak"])

    scene_ids: set[str] = set()
    group_splits: dict[str, str] = {}
    source_hash_splits: dict[str, str] = {}
    tile_hashes: set[str] = set()
    listed_files: set[str] = set()
    split_counts = {split: 0 for split in SPLITS}
    split_scenes = {split: 0 for split in SPLITS}
    render_engines: set[str] = set()
    pair_delta_values: list[float] = []

    for scene in manifest["scenes"]:
        if not isinstance(scene, dict):
            raise RuntimeError("Scene manifest entries must be objects.")
        scene_id = scene.get("scene_id")
        group_id = scene.get("source_group_id")
        split = scene.get("split")
        source_hash = scene.get("source_sha256")
        if not isinstance(scene_id, str) or not IDENTIFIER_RE.fullmatch(scene_id) or scene_id in scene_ids:
            raise RuntimeError("Scene IDs must be valid and unique.")
        if not isinstance(group_id, str) or not IDENTIFIER_RE.fullmatch(group_id):
            raise RuntimeError(f"{scene_id} needs a valid source_group_id.")
        if split not in SPLITS:
            raise RuntimeError(f"{scene_id} has invalid split {split!r}.")
        if not isinstance(source_hash, str) or not SHA256_RE.fullmatch(source_hash):
            raise RuntimeError(f"{scene_id} has no valid source_sha256.")
        scene_ids.add(scene_id)

        prior_split = group_splits.setdefault(group_id, split)
        if prior_split != split:
            raise RuntimeError("A source_group_id crosses train/validation/test splits.")
        prior_hash_split = source_hash_splits.setdefault(source_hash, split)
        if prior_hash_split != split:
            raise RuntimeError("Identical rendered source scene crosses dataset splits.")

        license_name = scene.get("license")
        if not isinstance(license_name, str) or not license_name.strip():
            raise RuntimeError(f"{scene_id} is missing license metadata.")
        if scene.get("commercial_use_allowed") is not True:
            raise RuntimeError(f"{scene_id} does not attest commercial-use permission.")
        if scene.get("training_use_confirmed") is not True:
            raise RuntimeError(f"{scene_id} does not attest ML training permission.")
        for field in ("source_url", "attribution", "render_engine", "render_engine_version", "clean_reference_method"):
            if not isinstance(scene.get(field), str) or not scene[field].strip():
                raise RuntimeError(f"{scene_id} is missing {field}.")
        noisy_spp, reference_spp = scene.get("noisy_spp"), scene.get("reference_spp")
        if (
            isinstance(noisy_spp, bool) or not isinstance(noisy_spp, int) or noisy_spp < 1
            or isinstance(reference_spp, bool) or not isinstance(reference_spp, int)
            or reference_spp <= noisy_spp
        ):
            raise RuntimeError(f"{scene_id} must have reference_spp greater than noisy_spp.")
        render_engines.add(scene["render_engine"])

        tiles = scene.get("tiles")
        if not isinstance(tiles, list) or not tiles:
            raise RuntimeError(f"{scene_id} must list at least one tile.")
        split_scenes[split] += 1
        for tile in tiles:
            if not isinstance(tile, dict):
                raise RuntimeError(f"{scene_id} contains an invalid tile manifest entry.")
            tile_id = tile.get("tile_id")
            relative = tile.get("file")
            expected_hash = tile.get("sha256")
            if not isinstance(tile_id, str) or not IDENTIFIER_RE.fullmatch(tile_id):
                raise RuntimeError(f"{scene_id} contains an invalid tile_id.")
            if not isinstance(relative, str) or not relative.strip():
                raise RuntimeError(f"{scene_id}/{tile_id} is missing a relative file path.")
            pure_path = PurePosixPath(relative)
            if pure_path.is_absolute() or ".." in pure_path.parts or "\\" in relative:
                raise RuntimeError(f"{scene_id}/{tile_id} has an unsafe path.")
            if relative in listed_files:
                raise RuntimeError(f"Duplicate tile path in manifest: {relative}")
            listed_files.add(relative)
            if not isinstance(expected_hash, str) or not SHA256_RE.fullmatch(expected_hash):
                raise RuntimeError(f"{scene_id}/{tile_id} has an invalid SHA-256.")
            tile_path = data_root / Path(*pure_path.parts)
            if not tile_path.is_file():
                raise RuntimeError(f"Missing tile file: {relative}")
            actual_hash = sha256_file(tile_path)
            if actual_hash != expected_hash:
                raise RuntimeError(f"Tile hash mismatch: {relative}")
            if actual_hash in tile_hashes:
                raise RuntimeError(f"Duplicate tile content detected: {relative}")
            tile_hashes.add(actual_hash)
            pair_delta_values.append(_validate_tile(tile_path, tile_size, radiance_peak))
            split_counts[split] += 1

    if any(split_counts[split] < 1 for split in SPLITS):
        raise RuntimeError("Train, validation and independent test splits must all contain tiles.")

    actual_files = {
        path.relative_to(data_root).as_posix()
        for path in data_root.rglob("*.npz")
        if path.is_file()
    }
    if actual_files != listed_files:
        missing = sorted(listed_files - actual_files)
        extra = sorted(actual_files - listed_files)
        raise RuntimeError(f"Manifest tile list does not match files on disk; missing={missing[:3]}, extra={extra[:3]}.")

    return {
        "schema_version": 1,
        "pipeline": manifest["pipeline"],
        "manifest_sha256": sha256_file(manifest_path),
        "radiance_peak": radiance_peak,
        "depth_far": float(manifest["depth_far"]),
        "tile_size": tile_size,
        "train_tiles": split_counts["train"],
        "validation_tiles": split_counts["validation"],
        "test_tiles": split_counts["test"],
        "train_scenes": split_scenes["train"],
        "validation_scenes": split_scenes["validation"],
        "test_scenes": split_scenes["test"],
        "source_group_count": len(group_splits),
        "source_group_split_leakage": 0,
        "tile_duplicates": 0,
        "noisy_clean_pair_delta_mae_min": min(pair_delta_values),
        "noisy_clean_pair_delta_mae_mean": sum(pair_delta_values) / len(pair_delta_values),
        "render_engines": sorted(render_engines),
        "independent_test_available": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/rt_denoise_audit.json"))
    args = parser.parse_args()
    report = audit_rt_denoise_dataset(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
