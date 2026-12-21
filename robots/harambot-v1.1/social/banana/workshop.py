"""Miniature workshop, soft window light and the finished Harambot assembly."""

import json
from math import cos, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out_social/banana"
scene = bpy.context.scene


def linear(rgb):
    if isinstance(rgb, str):
        rgb = tuple(int(rgb[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (*(max(0.002, v**2.2) for v in rgb), 1)


def material(name, color, rough=0.42, metal=0, grain=0, bump=0.0001):
    m = bpy.data.materials.new(name)
    m.diffuse_color = linear(color)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    shader = nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = m.diffuse_color
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Metallic"].default_value = metal
    if grain:
        texture = nodes.new("ShaderNodeTexNoise")
        texture.inputs["Scale"].default_value = grain
        texture.inputs["Detail"].default_value = 2.0
        tc = nodes.new("ShaderNodeTexCoord")
        relief = nodes.new("ShaderNodeBump")
        relief.inputs["Strength"].default_value = 0.25
        relief.inputs["Distance"].default_value = bump
        link = m.node_tree.links.new
        link(tc.outputs["Object"], texture.inputs["Vector"])
        link(texture.outputs["Fac"], relief.inputs["Height"])
        link(relief.outputs[0], shader.inputs["Normal"])
    return m


def mesh(name, v, f, mats, indices=None, smooth=True):
    geo = bpy.data.meshes.new(name)
    geo.from_pydata(np.asarray(v).tolist(), [], np.asarray(f).tolist())
    for m in mats:
        geo.materials.append(m)
    if indices is not None:
        geo.polygons.foreach_set("material_index", np.asarray(indices, dtype=np.int32).ravel())
    if smooth:
        geo.polygons.foreach_set("use_smooth", np.ones(len(geo.polygons), dtype=bool))
        geo.set_sharp_from_angle(angle=radians(37))
    geo.update()
    obj = bpy.data.objects.new(name, geo)
    scene.collection.objects.link(obj)
    return obj


def robot(path):
    source = ROOT / "mico-mujoco/cad"
    parts = json.loads((source / "parts.json").read_text())["parts"]
    binary = (source / "parts.bin").read_bytes()
    materials = {}
    objects = []
    for b, name in enumerate(path["bodies"]):
        if b == 0:
            continue
        vs, fs, indices, offset = [], [], [], 0
        for p in parts:
            if p["body"] != name:
                continue
            v = np.frombuffer(binary, "f", p["nvert"] * 3, p["offset"]).reshape(-1, 3)
            f = np.frombuffer(binary, "i", p["nface"] * 3, p["offset"] + v.size * 4).reshape(-1, 3)
            local = np.einsum("ij,jk->ik", v * 0.001 - path["rest"][b], path["basis"][b])
            assert np.all(np.isfinite(local)) and np.abs(local).max() < 1, p["name"]
            vs.append(local)
            fs.append(f + offset)
            offset += len(v)
            color = tuple(p["color"])
            metal = p["kind"] in {"nut", "screw", "insert"} or (
                0.5 < color[0] < 0.85 and p["kind"] != "printed"
            )
            eye = p["name"].startswith("Eye")
            key = color, metal, eye
            if key not in materials:
                surface = "Steel" if metal else "Eyes" if eye else "Shell"
                materials[key] = material(
                    surface, color, 0.24 if eye else 0.29 if metal else 0.39, 0.8 if metal else 0
                )
            indices.append(np.full(len(f), list(materials).index(key), dtype=np.int32))
        obj = mesh(str(name), np.vstack(vs), np.vstack(fs), list(materials.values()), np.concatenate(indices))
        obj.rotation_mode = "QUATERNION"
        objects.append((b, obj))
    for b, obj in objects:
        last = None
        for i, (tr, rotation) in enumerate(zip(path["xyz"][:, b], path["rot"][:, b])):
            obj.location = tr
            q = Matrix(rotation).to_quaternion()
            if last is not None:
                q.make_compatible(last)
            obj.rotation_quaternion = last = q
            obj.keyframe_insert(data_path="location", frame=i)
            obj.keyframe_insert(data_path="rotation_quaternion", frame=i)


def box(name, p, size, mat, radius=0.003, angle=0):
    v = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]
    ) * (0.5 * np.asarray(size))
    f = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    obj = mesh(name, v, f, [mat], smooth=False)
    obj.location = p
    obj.rotation_euler.z = angle
    if radius:
        bevel = obj.modifiers.new("Soft edges", "BEVEL")
        bevel.width = radius
        bevel.segments = 3
        bevel.harden_normals = True
    return obj


def plant(x, y, z, s):
    clay = material("Clay", "c76242")
    green = [material("Leaf", c) for c in ("27624a", "45905d", "6e9a47")]
    for h, top, bottom, depth in ((0.42, 0.42, 0.32, 0.84), (0.76, 0.46, 0.46, 0.14)):
        bpy.ops.mesh.primitive_cone_add(
            vertices=48, radius1=s * bottom, radius2=s * top, depth=depth * s, location=(x, y, z + s * h)
        )
        bpy.context.object.data.materials.append(clay)
    for k in range(19):
        az = k * 2.4
        reach = 0.55 + 0.5 * sin(k * 3.68)
        point = np.array([x, y, z + 0.75 * s])
        direction = np.array([cos(az), sin(az), 0])
        t = np.linspace(0, 1, 18)
        mid = point + s * (
            direction * (t**1.5 * (reach + 0.25))[:, None]
            + np.outer((1.85 - reach * 0.65) * t + 0.45 * np.sin(np.pi * t), [0, 0, 1])
        )
        side = s * np.outer(0.18 * np.sin(np.pi * t) ** 0.86, [-sin(az), cos(az), 0])
        verts = np.stack([mid - side, mid + [0, 0, 0.03 * s], mid + side], axis=1)
        mesh("Leaf", verts.reshape(-1, 3), grid(18, 3), [green[k % 3]])


def grid(n, w):
    idx = np.arange(n * w).reshape(n, w)[:-1, :-1].reshape(-1, 1)
    return idx + np.array([0, w, w + 1, 1])


def area(name, xyz, target, wh, energy, color):
    light = bpy.data.lights.new(name, type="AREA")
    light.energy, light.color = energy, color
    light.shape = "RECTANGLE"
    light.size, light.size_y = wh
    obj = bpy.data.objects.new(name, light)
    scene.collection.objects.link(obj)
    obj.location = xyz
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    return obj


def workshop():
    rng = np.random.default_rng(42)
    mat = material("Ink blue foam", "214d6b", 0.67, grain=700, bump=0.00022)
    wood = material("Oak", "c5824e", 0.48)
    stain = material("Walnut", "633d2c")
    wall = material("Blue plaster", "709795", 0.85)
    cream = material("Canvas", "f1dcc1")
    brass = material("Brass", "d4a557", 0.28, 0.63)
    deep = material("Ink", "173448")
    box("Floor", (0, 0, -0.045), (8, 8, 0.06), wood, 0)
    box("Mat", (0.33, -0.17, -0.008), (2.65, 2.1, 0.016), mat, 0.006)
    box("Wall", (0, 1.57, 1.55), (8, 0.05, 3.2), wall)
    box("Left wall", (-2.0, -0.3, 1.55), (0.05, 4.0, 3.2), wall)
    box("Baseboard", (0, 1.525, 0.038), (8, 0.045, 0.112), cream)
    box("Side trim", (-1.955, 0, 0.038), (0.04, 3.1, 0.112), cream)
    # Low sideboard. Coloured book spines and plant silhouettes stay out of focus.
    for cx in (-0.64, 0.90):
        for off in (-0.65, 0.65):
            box("Feet", (cx + off, 1.26, 0.051), (0.06, 0.08, 0.14), stain, 0.01)
        box("Rear", (cx, 1.485, 0.334), (1.5, 0.04, 0.48), stain)
        for z in (0.115, 0.556):
            box("Oak", (cx, 1.298, z), (1.50, 0.436, 0.045), wood, 0.008)
        for off in (-0.72, -0.245, 0.245, 0.72):
            box("Divider", (cx + off, 1.298, 0.335), (0.04, 0.41, 0.42), wood)
        box("Door", (cx + 0.48, 1.088, 0.336), (0.426, 0.032, 0.386), wall, 0.014)
        box("Pull", (cx + 0.48, 1.06, 0.39), (0.116, 0.021, 0.015), brass, 0.006)
        box("Bin", (cx, 1.27, 0.259), (0.392, 0.303, 0.246), deep, 0.014)
        box("Lid", (cx, 1.27, 0.385), (0.408, 0.316, 0.025), cream, 0.005)
        box("Label", (cx, 1.116, 0.28), (0.11, 0.005, 0.041), brass)
        box("Slot", (cx, 1.112, 0.28), (0.083, 0.005, 0.015), stain)
        x = cx - 0.693
        for color in (
            "ecb75d",
            "ce4b39",
            "eddac1",
            "236474",
            "788b68",
            "b65334",
            "eeb56a",
            "346587",
            "95965a",
        ):
            w = rng.uniform(0.033, 0.051)
            h = rng.uniform(0.223, 0.355)
            book = material("Cloth", color)
            box("Book", (x + w / 2, 1.271, 0.14 + h / 2), (w, 0.29, h), book)
            for d in (0.04, h - 0.026):
                box("Band", (x + w / 2, 1.125, 0.14 + d), (w, 0.004, 0.006), cream)
            x += w + 0.003
    for i, (x, z) in enumerate(((0.04, 0.615), (0.04, 0.671), (0.075, 0.73))):
        box("Albums", (x, 1.25, z), (0.39, 0.29, 0.054), [deep, cream, stain][i], 0.006, 0.08 * i)
    plant(-1.54, 0.72, -0.015, 0.405)
    plant(-0.84, 1.25, 0.58, 0.23)
    plant(1.33, 1.24, 0.58, 0.247)
    # A small luminous panel and a wide softbox act like one window.
    glass = material("Daylight", "ffedd5")
    shader = glass.node_tree.nodes["Principled BSDF"]
    shader.inputs["Emission Color"].default_value = linear("ffedda")
    shader.inputs["Emission Strength"].default_value = 2.3
    box("Window", (-1.962, 0.5, 1.354), (0.018, 1.64, 1.85), glass)
    for y in (-0.32, 0.09, 0.5, 0.91, 1.32):
        box("Frame", (-1.937, y, 1.35), (0.034, 0.033, 1.86), cream)
    for z in (0.42, 1.32, 2.28):
        box("Sill", (-1.93, 0.5, z), (0.065, 1.75, 0.048), cream)
    scene.world.color = (0.12, 0.16, 0.23)
    area("Daylight", (-1.4, -0.78, 1.53), (0.22, 0.04, 0.12), (1.6, 1.28), 63, (1, 0.87, 0.71))
    area("Sky fill", (1.66, -1.7, 1.1), (0.1, 0, 0.2), (1.35, 0.93), 39, (0.71, 0.85, 1.0))
    area("Sunlit edge", (1.15, 0.85, 1.53), (0.46, -0.29, 0), (0.68, 0.48), 70, (1.0, 0.79, 0.52))
    area("Window glint", (-1.0, 0.62, 0.9), (0.34, 0, 0.3), (0.52, 0.92), 29, (0.68, 0.88, 1.0))
    area("Bounce", (-0.4, 0.15, 1.57), (0, 1.31, 0.45), (2.0, 0.57), 33, (1, 0.72, 0.54))
