"""Build a source-isolated Blender Cycles HDR denoising corpus for PULSE V6.

Run inside Blender:
  blender --background --python generate_v6_cycles_dataset.py -- \
    --output /tmp/pulse-v6-rtx-cycles --train-scenes 140 \
    --validation-scenes 30 --test-scenes 100 --resolution 128 \
    --noisy-spp 4 --reference-spp 32

Every sample is a real Cycles path-traced noisy/clean pair with aligned
position-derived depth, view-space normals and diffuse-albedo guides. The
procedural scenes are original CC0 research scenes, not captured game frames.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from typing import Any


RENDERER_VERSION = "PULSE-V6-Cycles-procedural/1.0"
REPOSITORY = (
    "https://github.com/brawlstarsssss4567-crypto/pulse-hud/"
    "blob/pulse-v6-ai-development/payload/part4/v6/generate_v6_cycles_dataset.py"
)
LICENSE = "CC0-1.0"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"


def assign_split(index: int, train_scenes: int, validation_scenes: int, test_scenes: int) -> str:
    """Assign each unique generated scene to exactly one deterministic split."""
    if min(train_scenes, validation_scenes, test_scenes) < 1:
        raise ValueError("Train, validation and test scene counts must all be positive.")
    if index < 0 or index >= train_scenes + validation_scenes + test_scenes:
        raise ValueError("Scene index is outside the configured corpus.")
    if index < train_scenes:
        return "train"
    if index < train_scenes + validation_scenes:
        return "validation"
    return "test"


def validate_scene_counts(train_scenes: int, validation_scenes: int, test_scenes: int) -> int:
    if min(train_scenes, validation_scenes, test_scenes) < 1:
        raise ValueError("Each split must contain at least one independently generated scene.")
    return train_scenes + validation_scenes + test_scenes


def parse_arguments() -> argparse.Namespace:
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-scenes", type=int, default=140)
    parser.add_argument("--validation-scenes", type=int, default=30)
    parser.add_argument("--test-scenes", type=int, default=100)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--noisy-spp", type=int, default=4)
    parser.add_argument("--reference-spp", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--radiance-peak", type=float, default=64.0)
    parser.add_argument("--depth-far", type=float, default=100.0)
    args = parser.parse_args(arguments)
    try:
        args.total_scenes = validate_scene_counts(
            args.train_scenes, args.validation_scenes, args.test_scenes
        )
    except ValueError as error:
        parser.error(str(error))
    if args.resolution < 64 or args.resolution % 64:
        parser.error("--resolution must be at least 64 and divisible by 64.")
    if args.noisy_spp < 1 or args.reference_spp <= args.noisy_spp:
        parser.error("--reference-spp must be higher than --noisy-spp.")
    if args.seed < 0 or args.radiance_peak <= 0 or args.depth_far <= 0:
        parser.error("Seed, radiance peak and far depth must be non-negative/positive.")
    return args


def _material(bpy: Any, rng: random.Random, name: str):
    material = bpy.data.materials.new(name=name)
    material.diffuse_color = (
        rng.uniform(0.08, 0.9),
        rng.uniform(0.08, 0.9),
        rng.uniform(0.08, 0.9),
        1.0,
    )
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader is not None:
        shader.inputs["Base Color"].default_value = material.diffuse_color
        shader.inputs["Metallic"].default_value = rng.uniform(0.0, 0.85)
        shader.inputs["Roughness"].default_value = rng.uniform(0.08, 0.92)
        if "IOR" in shader.inputs:
            shader.inputs["IOR"].default_value = rng.uniform(1.1, 1.6)
    return material


def _point_camera(camera: Any, target: tuple[float, float, float]) -> None:
    from mathutils import Vector

    direction = Vector(target) - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def build_scene(bpy: Any, seed: int, resolution: int) -> None:
    """Create a deterministic scene with varied geometry, BRDFs and lighting."""
    rng = random.Random(seed)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False
    scene.render.use_compositing = True
    scene.render.use_file_extension = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.cycles.use_denoising = False
    scene.cycles.samples = 4

    view_layer = bpy.context.view_layer
    view_layer.use_pass_combined = True
    view_layer.use_pass_position = True
    view_layer.use_pass_normal = True
    view_layer.use_pass_diffuse_color = True

    # Ground plane and randomized object family.
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.object
    floor.name = "PULSE_Ground"
    floor.data.materials.append(_material(bpy, rng, f"Floor_{seed}"))

    shape_builders = (
        lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12),
        lambda: bpy.ops.mesh.primitive_cube_add(),
        lambda: bpy.ops.mesh.primitive_cone_add(vertices=24),
        lambda: bpy.ops.mesh.primitive_cylinder_add(vertices=24),
        lambda: bpy.ops.mesh.primitive_torus_add(major_segments=32, minor_segments=12),
        lambda: bpy.ops.mesh.primitive_monkey_add(),
    )
    object_count = rng.randint(5, 9)
    for object_index in range(object_count):
        shape_builders[rng.randrange(len(shape_builders))]()
        obj = bpy.context.object
        obj.name = f"PULSE_Object_{seed}_{object_index}"
        size = rng.uniform(0.38, 1.05)
        obj.scale = (size, size * rng.uniform(0.65, 1.2), size * rng.uniform(0.65, 1.25))
        obj.location = (
            rng.uniform(-3.2, 3.2),
            rng.uniform(-2.8, 2.8),
            size * 0.9,
        )
        obj.rotation_euler = (
            rng.uniform(-0.45, 0.45),
            rng.uniform(-0.45, 0.45),
            rng.uniform(-3.14, 3.14),
        )
        obj.data.materials.append(_material(bpy, rng, f"Material_{seed}_{object_index}"))
        if hasattr(obj.data, "polygons"):
            for polygon in obj.data.polygons:
                polygon.use_smooth = polygon.area < 1.0

    # Occasional small high-frequency detail geometry.
    for detail_index in range(rng.randint(3, 8)):
        detail_size = rng.uniform(0.08, 0.22)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        detail = bpy.context.object
        detail.name = f"PULSE_Detail_{seed}_{detail_index}"
        detail.scale = (detail_size, detail_size, detail_size)
        detail.location = (
            rng.uniform(-3.7, 3.7),
            rng.uniform(-3.1, 3.1),
            detail_size,
        )
        detail.data.materials.append(_material(bpy, rng, f"DetailMaterial_{seed}_{detail_index}"))

    # Camera.
    camera_data = bpy.data.cameras.new(f"PULSE_CameraData_{seed}")
    camera = bpy.data.objects.new(f"PULSE_Camera_{seed}", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (
        rng.uniform(5.2, 7.4),
        rng.uniform(-7.6, -5.2),
        rng.uniform(4.0, 6.5),
    )
    camera_data.lens = rng.uniform(38.0, 58.0)
    _point_camera(camera, (0.0, 0.0, 0.8))
    scene.camera = camera

    # Large area lights produce soft shadows; a small point light adds highlights.
    for light_index, location in enumerate((
        (4.0, -4.0, 7.0),
        (-4.5, 2.5, 5.5),
        (0.0, 4.5, 4.0),
    )):
        light_data = bpy.data.lights.new(f"PULSE_Area_{seed}_{light_index}", type="AREA")
        light_data.energy = rng.uniform(450.0, 950.0)
        light_data.shape = "DISK"
        light_data.size = rng.uniform(2.0, 5.0)
        light = bpy.data.objects.new(light_data.name, light_data)
        scene.collection.objects.link(light)
        light.location = location
        _point_camera(light, (0.0, 0.0, 0.7))

    world = bpy.data.worlds.new(f"PULSE_World_{seed}") if scene.world is None else scene.world
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (
            rng.uniform(0.12, 0.55),
            rng.uniform(0.12, 0.55),
            rng.uniform(0.12, 0.55),
            1.0,
        )
        background.inputs["Strength"].default_value = rng.uniform(0.15, 0.7)


def main() -> None:
    import bpy
    training_root = Path(__file__).resolve().parents[1] / "training"
    if str(training_root) not in sys.path:
        sys.path.insert(0, str(training_root))
    import render_blender_rt_denoise as renderer

    args = parse_arguments()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing Cycles corpus: {output}")
    output.mkdir(parents=True, exist_ok=False)
    scene_files = output / "source_scenes"
    scene_files.mkdir(parents=True, exist_ok=True)

    for index in range(args.total_scenes):
        split = assign_split(
            index, args.train_scenes, args.validation_scenes, args.test_scenes
        )
        scene_seed = args.seed + index * 7919
        scene_id = f"cycles_scene_{index + 1:04d}"
        scene_path = scene_files / f"{scene_id}.blend"
        build_scene(bpy, scene_seed, args.resolution)
        bpy.ops.wm.save_as_mainfile(filepath=str(scene_path))
        scene = bpy.context.scene
        view_layer = bpy.context.view_layer
        view_layer.use_pass_combined = True
        view_layer.use_pass_position = True
        view_layer.use_pass_normal = True
        view_layer.use_pass_diffuse_color = True

        render_args = Namespace(
            output=output,
            scene_id=scene_id,
            source_group_id=scene_id,
            split=split,
            source_url=REPOSITORY,
            attribution=(
                "Original procedural 3D scene generated by the PULSE V6 research pipeline. "
                "No third-party models, textures, HDRIs or image assets are used."
            ),
            license=LICENSE,
            license_url=LICENSE_URL,
            commercial_use_allowed=True,
            training_use_confirmed=True,
            noisy_spp=args.noisy_spp,
            reference_spp=args.reference_spp,
            seed=scene_seed,
            resolution_x=args.resolution,
            resolution_y=args.resolution,
            radiance_peak=args.radiance_peak,
            depth_far=args.depth_far,
            keep_exr=False,
        )
        manifest_path = output / renderer.MANIFEST_NAME
        manifest = renderer.load_or_create_manifest(manifest_path, render_args)
        manifest["dataset_kind"] = "procedural_cycles_research"
        manifest["corpus_generator"] = RENDERER_VERSION
        manifest["scene_source_policy"] = "deterministic_original_procedural_blend_scene; CC0-1.0"
        temp_root = Path(tempfile.mkdtemp(prefix=f"pulse-{scene_id}-", dir=str(output)))
        try:
            arrays = renderer.read_and_prepare_passes(bpy, scene, temp_root, render_args)
            record = renderer.export_tiles(
                output, render_args, scene_path, bpy.app.version_string, arrays
            )
            manifest["scenes"].append(record)
            manifest_path.write_text(
                __import__("json").dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)
            scene_path.unlink(missing_ok=True)

        print(
            f"[{index + 1}/{args.total_scenes}] {split} {scene_id} "
            f"{args.resolution}x{args.resolution} {args.noisy_spp}->{args.reference_spp} SPP",
            flush=True,
        )


if __name__ == "__main__":
    main()
