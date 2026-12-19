#!/usr/bin/env python3
"""Create an original procedural Blender scene for PULSE paired-render data.

Run with Blender's Python: blender --background --factory-startup --python generate_pulse_rt_scene.py -- --output scene.blend --seed 1001 --style studio
No external meshes, textures, fonts, HDRIs or image assets are loaded.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def arguments() -> argparse.Namespace:
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--style", choices=("studio", "warm", "cool", "neon", "industrial"), default="studio")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--objects", type=int, default=16)
    parser.add_argument("--cycles-device", choices=("CPU", "GPU"), default="CPU")
    args = parser.parse_args(raw)
    if args.resolution < 64 or args.resolution % 64:
        parser.error("resolution must be a multiple of 64.")
    if not 4 <= args.objects <= 36:
        parser.error("objects must be between 4 and 36.")
    return args


def set_input(node, names, value):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            socket.default_value = value
            return


def material(name, color, metallic, roughness, textured=False, transmission=0.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    set_input(bsdf, ("Base Color",), color)
    set_input(bsdf, ("Metallic",), metallic)
    set_input(bsdf, ("Roughness",), roughness)
    set_input(bsdf, ("Transmission Weight", "Transmission"), transmission)
    if textured:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 28.0
        noise.inputs["Detail"].default_value = 3.0
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.16
        bump.inputs["Distance"].default_value = 0.025
        links.new(bump.inputs["Height"], noise.outputs["Fac"])
        links.new(bsdf.inputs["Normal"], bump.outputs["Normal"])
    return mat


def area_light(name, location, energy, color, size, target=(0.0, 0.0, 0.6)):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.color = color
    data.shape = "DISK"
    data.size = size
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def build(args):
    random.seed(args.seed)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights, bpy.data.worlds):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)

    looks = {
        "studio": ((0.055, 0.065, 0.085), (1.0, 0.78, 0.60), (0.42, 0.62, 1.0), (0.12, 0.62, 0.95)),
        "warm": ((0.12, 0.055, 0.025), (1.0, 0.58, 0.28), (1.0, 0.86, 0.58), (0.9, 0.22, 0.08)),
        "cool": ((0.025, 0.065, 0.12), (0.30, 0.68, 1.0), (0.62, 0.82, 1.0), (0.08, 0.32, 0.95)),
        "neon": ((0.025, 0.018, 0.055), (0.3, 0.95, 0.85), (0.92, 0.22, 0.68), (0.55, 0.12, 0.95)),
        "industrial": ((0.065, 0.07, 0.075), (1.0, 0.58, 0.22), (0.62, 0.68, 0.72), (0.82, 0.28, 0.06)),
    }
    background, key_color, fill_color, accent = looks[args.style]
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = args.cycles_device
    scene.cycles.samples = 64
    scene.cycles.use_denoising = False
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = False
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False
    scene.render.use_compositing = True
    if not hasattr(scene, "compositing_node_group"):
        scene.use_nodes = True

    world = bpy.data.worlds.new("PULSE Procedural World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*background, 1.0)
    bg.inputs["Strength"].default_value = 0.22

    mats = [
        material("PULSE ceramic", (0.72, 0.76, 0.82, 1), 0.05, 0.25, True),
        material("PULSE dark metal", (0.12, 0.16, 0.21, 1), 0.82, 0.22, True),
        material("PULSE accent metal", (*accent, 1), 0.68, 0.19),
        material("PULSE rubber", (0.025, 0.03, 0.04, 1), 0.0, 0.88, True),
        material("PULSE glass", (0.62, 0.82, 0.95, 1), 0.02, 0.12, False, 0.55),
        material("PULSE warm diffuse", (0.82, 0.28, 0.075, 1), 0.12, 0.42, True),
        material("PULSE floor", (0.075, 0.085, 0.10, 1), 0.15, 0.72, True),
    ]

    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0, 0, -0.035))
    bpy.context.object.name = "PULSE ground plane"
    bpy.context.object.data.materials.append(mats[-1])

    columns, spacing = 4, 1.42
    rows = (args.objects + columns - 1) // columns
    start_x = -((columns - 1) * spacing) / 2.0
    start_y = -((rows - 1) * spacing) / 2.0
    kinds = ("cube", "sphere", "cylinder", "torus", "monkey")
    for index in range(args.objects):
        row, col = divmod(index, columns)
        x = start_x + col * spacing + random.uniform(-0.18, 0.18)
        y = start_y + row * spacing + random.uniform(-0.18, 0.18)
        size = random.uniform(0.34, 0.62)
        kind = kinds[index % len(kinds)]
        if kind == "cube":
            bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, size))
            obj = bpy.context.object
            bevel = obj.modifiers.new("Soft edges", "BEVEL")
            bevel.width, bevel.segments = 0.075, 3
            obj.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
        elif kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=size, location=(x, y, size))
            obj = bpy.context.object
            for poly in obj.data.polygons:
                poly.use_smooth = True
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=size * 0.75, depth=size * 2, location=(x, y, size))
            obj = bpy.context.object
            bevel = obj.modifiers.new("Rounded rims", "BEVEL")
            bevel.width, bevel.segments = 0.06, 3
            obj.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
        elif kind == "torus":
            bpy.ops.mesh.primitive_torus_add(major_radius=size * 0.72, minor_radius=size * 0.24, major_segments=48, minor_segments=16, location=(x, y, size * 1.05))
            obj = bpy.context.object
            for poly in obj.data.polygons:
                poly.use_smooth = True
        else:
            bpy.ops.mesh.primitive_monkey_add(location=(x, y, size * 0.9))
            obj = bpy.context.object
            obj.scale = (size * 0.75,) * 3
            obj.modifiers.new("Smooth subdivision", "SUBSURF").levels = 1
            for poly in obj.data.polygons:
                poly.use_smooth = True
        obj.name = f"PULSE prop {index + 1:02d} {kind}"
        obj.rotation_euler = (
            random.uniform(-0.20, 0.20),
            random.uniform(-0.25, 0.25),
            random.uniform(-0.55, 0.55),
        )
        obj.data.materials.append(random.choice(mats[:-1]))

    area_light("PULSE key light", (1.5, -4.5, 7), 950, key_color, 5)
    area_light("PULSE fill light", (-5, -0.5, 4), 520, fill_color, 4)
    area_light("PULSE rim light", (2.5, 5, 5.5), 680, accent, 3)

    camera_data = bpy.data.cameras.new("PULSE procedural camera")
    camera = bpy.data.objects.new("PULSE camera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (7.5, -10.5, 8.5)
    target = Vector((0, 0, 0.7))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera_data.lens = 48
    camera_data.dof.use_dof = False
    scene.camera = camera

    scene["pulse_scene_generator"] = "PULSE Procedural Scene Generator v1"
    scene["pulse_scene_seed"] = int(args.seed)
    scene["pulse_scene_style"] = args.style
    scene["pulse_scene_external_assets"] = False
    scene["pulse_scene_license_note"] = "Procedural primitives and materials only; user must confirm use rights before manifest attestation."

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()))
    print(f"Generated {args.output.resolve()} | seed={args.seed} | style={args.style}", flush=True)


if __name__ == "__main__":
    build(arguments())
