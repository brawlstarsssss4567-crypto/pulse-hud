#!/usr/bin/env python3
"""Run inside Blender to capture paired Cycles renders and build audited RTX tiles.

Example:
  blender --background scene.blend --python render_blender_rt_denoise.py -- \
    --output ./rt-denoise-data --scene-id room-a-camera-01 \
    --source-group-id original-room-a --split train \
    --source-url https://example.org/scene --attribution "Scene creator" \
    --license "CC BY 4.0" --commercial-use-allowed --training-use-confirmed

The script intentionally requires explicit rights attestations. It does not infer
license permissions from a filename or from the fact that a scene can be opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError as error:
    raise RuntimeError(
        "Blender's Python environment needs NumPy. Install NumPy into Blender's bundled Python first."
    ) from error

TILE_SIZE = 64
MANIFEST_NAME = "rt_denoise_manifest.json"
GUIDE_ORDER = [
    "noisy_color.rgb",
    "linear_depth.r",
    "view_normals.xyz",
    "diffuse_albedo.rgb",
]


def parse_arguments() -> argparse.Namespace:
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--source-group-id", required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--attribution", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--commercial-use-allowed", action="store_true", required=True)
    parser.add_argument("--training-use-confirmed", action="store_true", required=True)
    parser.add_argument("--noisy-spp", type=int, default=4)
    parser.add_argument("--reference-spp", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--resolution-x", type=int, default=128)
    parser.add_argument("--resolution-y", type=int, default=128)
    parser.add_argument("--radiance-peak", type=float, default=16.0)
    parser.add_argument("--depth-far", type=float, default=1000.0)
    parser.add_argument("--keep-exr", action="store_true")
    args = parser.parse_args(arguments)

    for name in ("scene_id", "source_group_id"):
        value = getattr(args, name)
        if not value or len(value) > 96 or not value[0].isalnum():
            parser.error(f"{name} must start with an alphanumeric character and be at most 96 characters.")
        if any(not (char.isalnum() or char in "_.-") for char in value):
            parser.error(f"{name} may contain only letters, digits, dot, underscore and hyphen.")
    if not args.source_url.strip() or not args.attribution.strip() or not args.license.strip():
        parser.error("source-url, attribution and license must be non-empty.")
    if args.noisy_spp < 1 or args.reference_spp <= args.noisy_spp:
        parser.error("reference-spp must be higher than noisy-spp.")
    if args.resolution_x < TILE_SIZE or args.resolution_y < TILE_SIZE:
        parser.error("Render resolution must be at least 64x64.")
    if args.resolution_x % TILE_SIZE or args.resolution_y % TILE_SIZE:
        parser.error("Render dimensions must be multiples of 64 so no partial tiles are discarded.")
    if not math.isfinite(args.radiance_peak) or args.radiance_peak <= 0:
        parser.error("radiance-peak must be positive and finite.")
    if not math.isfinite(args.depth_far) or args.depth_far <= 0:
        parser.error("depth-far must be positive and finite.")
    return args


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_blender_exr(
    bpy: Any, path: Path, channels: int, *, allow_nonfinite: bool = False
) -> np.ndarray:
    if not path.is_file():
        raise RuntimeError(f"Expected EXR output was not created: {path}")
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        try:
            image.colorspace_settings.name = "Non-Color"
        except (AttributeError, TypeError):
            pass
        width, height = (int(image.size[0]), int(image.size[1]))
        stored_channels = int(image.channels)
        pixels = np.asarray(image.pixels[:], dtype=np.float32)
        expected = width * height * stored_channels
        if width < 1 or height < 1 or stored_channels < channels or pixels.size != expected:
            raise RuntimeError(
                f"EXR {path.name} has an unexpected layout: "
                f"{width}x{height}, {stored_channels} channels, {pixels.size} values."
            )
        array = pixels.reshape(height, width, stored_channels)[..., :channels].copy()
        if not allow_nonfinite and not np.isfinite(array).all():
            raise RuntimeError(f"EXR {path.name} contains NaN or infinity.")
        return array
    finally:
        bpy.data.images.remove(image)


def find_output(folder: Path, prefix: str) -> Path:
    matches = sorted(folder.glob(f"{prefix}*.exr"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {prefix} EXR in {folder}, found {len(matches)}."
        )
    return matches[0]


def create_output_nodes(
    bpy: Any,
    scene: Any,
    base_path: Path,
    outputs: list[tuple[str, str, str]],
) -> None:
    """Create render-pass outputs with Blender 4.x and 5.x compositor APIs."""
    if hasattr(scene, "compositing_node_group"):
        # Blender 5.0 moved compositing to a separate node-group datablock.
        tree = scene.compositing_node_group
        if tree is None:
            tree = bpy.data.node_groups.new("PULSE RT Denoise Capture", "CompositorNodeTree")
            scene.compositing_node_group = tree
        tree.nodes.clear()
        tree.interface.clear()
        tree.interface.new_socket(
            name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"
        )
        render_layers = tree.nodes.new("CompositorNodeRLayers")
        group_output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(group_output.inputs["Image"], render_layers.outputs["Image"])
    else:
        # Blender 4.x legacy Scene.use_nodes / Scene.node_tree API.
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()
        render_layers = tree.nodes.new("CompositorNodeRLayers")
    render_layers.location = (0, 0)
    for index, (name, socket_name, color_mode) in enumerate(outputs):
        if socket_name not in render_layers.outputs:
            available = [socket.name for socket in render_layers.outputs]
            raise RuntimeError(
                f"Blender render pass {socket_name!r} is unavailable. "
                f"Enable the pass in this Blender version; available outputs: {available}"
            )
        node = tree.nodes.new("CompositorNodeOutputFile")
        node.name = f"PULSE_{name}"
        node.label = f"PULSE {name}"
        if hasattr(node, "file_slots"):
            # Blender 4.x legacy File Output API.
            node.base_path = str(base_path / name)
            node.file_slots[0].path = f"{name}_"
            input_socket = node.inputs[0]
        else:
            # Blender 5.x File Output API uses named items and a directory/file name.
            node.directory = str(base_path / name)
            node.file_name = f"{name}_"
            node.file_output_items.clear()
            socket_type = "VECTOR" if socket_name in {"Position", "Normal"} else "RGBA"
            output_item = node.file_output_items.new(socket_type, name)
            input_socket = node.inputs[output_item.name]
        node.format.file_format = "OPEN_EXR"
        node.format.color_depth = "32"
        node.format.color_mode = color_mode
        node.location = (320, -index * 180)
        node.save_as_render = False
        tree.links.new(input_socket, render_layers.outputs[socket_name])


def render_pass_set(
    bpy: Any,
    scene: Any,
    output_root: Path,
    pass_name: str,
    spp: int,
    seed: int,
    outputs: list[tuple[str, str, str]],
) -> Path:
    output_folder = output_root / pass_name
    output_folder.mkdir(parents=True, exist_ok=True)
    create_output_nodes(bpy, scene, output_folder, outputs)
    scene.cycles.samples = spp
    scene.cycles.seed = seed
    scene.cycles.use_denoising = False
    bpy.ops.render.render()
    return output_folder


def _world_to_view_rotation(camera: Any) -> np.ndarray:
    rotation = camera.matrix_world.to_quaternion().inverted().to_matrix()
    return np.asarray(
        [[float(rotation[row][column]) for column in range(3)] for row in range(3)],
        dtype=np.float32,
    )


def convert_world_normals_to_view_space(camera: Any, normals: np.ndarray) -> np.ndarray:
    """Convert Cycles world-space normals into the camera's local view basis."""
    world_to_view = _world_to_view_rotation(camera)
    view = normals.reshape(-1, 3) @ world_to_view.T
    lengths = np.linalg.norm(view, axis=1, keepdims=True)
    invalid = lengths[:, 0] < 1e-8
    safe_lengths = np.maximum(lengths, 1e-8)
    view = view / safe_lengths
    # Background pixels have no surface normal; use the neutral forward guide.
    view[invalid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return view.reshape(normals.shape).astype(np.float32, copy=False)


def convert_world_positions_to_view_depth(
    camera: Any, positions: np.ndarray, depth_far: float
) -> np.ndarray:
    """Convert world-space surface positions into positive camera-space Z depth."""
    world_to_view = _world_to_view_rotation(camera)
    camera_translation = np.asarray(camera.matrix_world.translation, dtype=np.float32).reshape(1, 1, 3)
    has_surface = np.linalg.norm(positions, axis=2, keepdims=True) > 1e-8
    camera_relative_positions = positions - camera_translation
    view_positions = camera_relative_positions.reshape(-1, 3) @ world_to_view.T
    depth = -view_positions[:, 2].reshape(positions.shape[0], positions.shape[1], 1)
    depth = np.where(has_surface, np.maximum(depth, 0.0), depth_far)
    return (np.clip(depth, 0.0, depth_far) / depth_far).astype(np.float32, copy=False)


def read_and_prepare_passes(
    bpy: Any,
    scene: Any,
    raw_root: Path,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    camera = scene.camera
    if camera is None:
        raise RuntimeError("The .blend file has no active camera.")
    noisy_dir = render_pass_set(
        bpy, scene, raw_root, "noisy", args.noisy_spp, args.seed,
        [
            ("noisy_color", "Image", "RGB"),
            ("world_positions", "Position", "RGB"),
            ("world_normals", "Normal", "RGB"),
            ("diffuse_albedo", "DiffCol", "RGB"),
        ],
    )
    clean_dir = render_pass_set(
        bpy, scene, raw_root, "clean", args.reference_spp, args.seed,
        [("clean_color", "Image", "RGB")],
    )

    noisy = read_blender_exr(bpy, find_output(noisy_dir / "noisy_color", "noisy_color_"), 3)
    world_positions = read_blender_exr(
        bpy, find_output(noisy_dir / "world_positions", "world_positions_"), 3
    )
    world_normals = read_blender_exr(bpy, find_output(noisy_dir / "world_normals", "world_normals_"), 3)
    albedo = read_blender_exr(bpy, find_output(noisy_dir / "diffuse_albedo", "diffuse_albedo_"), 3)
    clean = read_blender_exr(bpy, find_output(clean_dir / "clean_color", "clean_color_"), 3)

    arrays = (noisy, world_positions, world_normals, albedo, clean)
    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        raise RuntimeError(f"Render pass dimensions do not match: {[array.shape for array in arrays]}")
    if noisy.shape[0] != args.resolution_y or noisy.shape[1] != args.resolution_x:
        raise RuntimeError(
            f"Rendered dimensions are {noisy.shape[1]}x{noisy.shape[0]}, "
            f"expected {args.resolution_x}x{args.resolution_y}."
        )

    if float(noisy.min()) < -1e-5 or float(clean.min()) < -1e-5:
        raise RuntimeError("Negative radiance values were found; check the render/compositor color pipeline.")
    if float(noisy.max()) > args.radiance_peak or float(clean.max()) > args.radiance_peak:
        raise RuntimeError(
            "Rendered radiance exceeds radiance-peak. Increase --radiance-peak; the exporter will not clamp HDR values."
        )
    if any(not np.isfinite(array).all() for array in (noisy, clean, world_normals, albedo)):
        raise RuntimeError("A color, normal or albedo render pass contains non-finite values.")

    depth = convert_world_positions_to_view_depth(camera, world_positions, args.depth_far)
    normals = convert_world_normals_to_view_space(camera, world_normals)
    albedo = np.clip(albedo, 0.0, 1.0)
    return (
        noisy.astype(np.float32, copy=False),
        clean.astype(np.float32, copy=False),
        depth.astype(np.float32, copy=False),
        normals.astype(np.float32, copy=False),
        albedo.astype(np.float32, copy=False),
    )


def load_or_create_manifest(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    expected = {
        "schema_version": 1,
        "pipeline": "PULSE_RTX_NEURAL_DENOISE",
        "tile_size": TILE_SIZE,
        "radiance_encoding": "linear_rgb_float32",
        "radiance_peak": float(args.radiance_peak),
        "depth_far": float(args.depth_far),
        "guide_order": GUIDE_ORDER,
    }
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise RuntimeError(
                    f"Existing manifest {key}={manifest.get(key)!r} does not match requested {value!r}."
                )
    else:
        manifest = {**expected, "scenes": []}
    if any(scene.get("scene_id") == args.scene_id for scene in manifest["scenes"]):
        raise RuntimeError(f"Scene ID {args.scene_id!r} already exists in this dataset.")
    for scene in manifest["scenes"]:
        if scene.get("source_group_id") == args.source_group_id and scene.get("split") != args.split:
            raise RuntimeError("A source_group_id cannot be added to a second split.")
    return manifest


def export_tiles(
    output_root: Path,
    args: argparse.Namespace,
    source_path: Path,
    render_version: str,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    noisy, clean, depth, normals, albedo = arrays
    scene_tiles: list[dict[str, str]] = []
    height, width = noisy.shape[:2]
    scene_root = output_root / args.split / args.scene_id
    scene_root.mkdir(parents=True, exist_ok=True)

    index = 0
    for top in range(0, height, TILE_SIZE):
        for left in range(0, width, TILE_SIZE):
            tile_id = f"tile-{index:06d}"
            relative = Path(args.split) / args.scene_id / f"{tile_id}.npz"
            tile_path = output_root / relative
            tile_path.parent.mkdir(parents=True, exist_ok=True)
            tile_slices = (slice(top, top + TILE_SIZE), slice(left, left + TILE_SIZE))
            np.savez_compressed(
                tile_path,
                noisy_color=np.ascontiguousarray(noisy[tile_slices], dtype=np.float32),
                clean_color=np.ascontiguousarray(clean[tile_slices], dtype=np.float32),
                linear_depth=np.ascontiguousarray(depth[tile_slices], dtype=np.float32),
                view_normals=np.ascontiguousarray(normals[tile_slices], dtype=np.float32),
                diffuse_albedo=np.ascontiguousarray(albedo[tile_slices], dtype=np.float32),
            )
            scene_tiles.append({
                "tile_id": tile_id,
                "file": relative.as_posix(),
                "sha256": file_sha256(tile_path),
            })
            index += 1

    return {
        "scene_id": args.scene_id,
        "source_group_id": args.source_group_id,
        "split": args.split,
        "source_sha256": file_sha256(source_path),
        "source_url": args.source_url,
        "attribution": args.attribution,
        "license": args.license,
        "commercial_use_allowed": bool(args.commercial_use_allowed),
        "training_use_confirmed": bool(args.training_use_confirmed),
        "render_engine": "Blender Cycles",
        "render_engine_version": render_version,
        "clean_reference_method": (
            f"Cycles path-traced reference at {args.reference_spp} SPP; "
            f"same seed {args.seed} as the low-SPP render."
        ),
        "noisy_spp": args.noisy_spp,
        "reference_spp": args.reference_spp,
        "tiles": scene_tiles,
    }


def main() -> None:
    import bpy

    args = parse_arguments()
    source_path = Path(bpy.data.filepath).resolve()
    if not source_path.is_file():
        raise RuntimeError("Save the .blend file before rendering so its source hash can be recorded.")
    scene = bpy.context.scene
    if scene.render.engine != "CYCLES":
        scene.render.engine = "CYCLES"
    if not hasattr(scene, "cycles"):
        raise RuntimeError("This Blender build does not expose Cycles settings.")

    view_layer = bpy.context.view_layer
    view_layer.use_pass_combined = True
    view_layer.use_pass_position = True
    view_layer.use_pass_normal = True
    view_layer.use_pass_diffuse_color = True

    scene.render.resolution_x = args.resolution_x
    scene.render.resolution_y = args.resolution_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False
    scene.render.use_compositing = True
    if not hasattr(scene, "compositing_node_group"):
        scene.use_nodes = True

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / MANIFEST_NAME
    manifest = load_or_create_manifest(manifest_path, args)

    temp_root = Path(tempfile.mkdtemp(prefix=f"pulse-{args.scene_id}-", dir=str(args.output)))
    try:
        print(
            f"PULSE RTX capture: {args.scene_id} | {args.resolution_x}x{args.resolution_y} | "
            f"{args.noisy_spp}->{args.reference_spp} SPP",
            flush=True,
        )
        arrays = read_and_prepare_passes(bpy, scene, temp_root, args)
        record = export_tiles(
            args.output,
            args,
            source_path,
            bpy.app.version_string,
            arrays,
        )
        manifest["scenes"].append(record)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        if args.keep_exr:
            print(f"Retained raw EXR passes at {temp_root}", flush=True)
        else:
            shutil.rmtree(temp_root, ignore_errors=True)

    print(
        f"Exported {len(record['tiles'])} tiles for {args.scene_id}. "
        f"Run audit_rt_denoise_dataset.py before training.",
        flush=True,
    )


if __name__ == "__main__":
    main()
