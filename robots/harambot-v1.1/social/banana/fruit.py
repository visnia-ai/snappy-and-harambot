"""An original banana prop. The locked-off insert works like replacement animation."""

from math import cos, radians, sin

import bpy
import numpy as np
from workshop import grid, linear, material, mesh, scene

OPEN = 278
BITES = (288, 297, 306)


def skin():
    m = material("Ripe peel", "ffcc0a", 0.39, grain=950, bump=0.0001)
    nodes = m.node_tree.nodes
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 160
    noise.inputs["Detail"].default_value = 2.0
    coord = nodes.new("ShaderNodeTexCoord")
    ramp = nodes.new("ShaderNodeValToRGB")
    colors = ramp.color_ramp.elements
    colors[0].position = 0.235
    colors[0].color = linear("8b4e17")
    colors[1].position = 0.72
    colors[1].color = linear("ffdb0c")
    colors.new(0.29).color = linear("ffba03")
    link = m.node_tree.links.new
    link(coord.outputs["Object"], noise.inputs["Vector"])
    link(noise.outputs["Fac"], ramp.inputs["Fac"])
    link(ramp.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    return m


def exposure(obj, start=0, stop=360):
    for frame, visible in [(start - 1, False), (start, True), (stop - 1, True), (stop, False)]:
        obj.hide_render = obj.hide_viewport = not visible
        obj.keyframe_insert(data_path="hide_render", frame=frame)
        obj.keyframe_insert(data_path="hide_viewport", frame=frame)
    return obj


def sweep(name, center, radii, mats, colors, flute=0.032, bite=False):
    # Closed, gently five-sided cross section carried along an arc in the XZ plane.
    count = 60
    theta = np.linspace(0, 2 * np.pi, count, endpoint=False)
    tangent = np.gradient(center, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.cross(tangent, [0, 1, 0])
    ring = normal[:, None, :] * np.cos(theta)[None, :, None] + np.outer(np.sin(theta), [0, 1, 0])
    ring *= radii[:, None, None] * (1 + flute * np.cos(5 * theta))[None, :, None]
    verts = center[:, None, :] + ring
    if bite:
        tooth = 0.003 * np.sin(3 * theta + 0.6) + 0.002 * np.cos(7 * theta) - 0.002 * np.sin(2 * theta)
        verts[-4:, :, :] += np.linspace(0.1, 1, 4)[:, None, None] * tooth[None, :, None] * tangent[-1]
    ids = np.arange(len(center) * count).reshape(-1, count)
    nxt = np.roll(ids, -1, axis=1)
    quads = np.stack((ids[:-1], ids[1:], nxt[1:], nxt[:-1]), axis=2).reshape(-1, 4)
    return mesh(name, verts.reshape(-1, 3), quads, mats, np.repeat(colors[:-1], count))


def whole(peel, stalk, brown):
    # A shallow crescent, pinched at the blossom and tapering into a green neck.
    t = np.linspace(-1, 1, 137)
    r = np.interp(
        t,
        [-1, -0.988, -0.95, -0.91, -0.8, -0.52, 0, 0.53, 0.73, 0.81, 0.88, 0.94, 0.98, 1],
        [0, 0.005, 0.006, 0.012, 0.017, 0.021, 0.022, 0.021, 0.017, 0.012, 0.006, 0.006, 0.007, 0],
    )
    c = np.stack((0.102 * t, 0 * t, 0.0215 + 0.047 * t**2 + 0.023 * np.maximum(t, 0) ** 8), axis=1)
    colors = np.select([t < -0.95, t > 0.965, t > 0.87], [2, 2, 1], 0)
    return exposure(sweep("Whole banana", c, r, [peel, stalk, brown], colors), stop=OPEN)


def pulp(length, skin_color, cut_face):
    # Each replacement leaves a new scalloped cross-section in exactly the same place.
    u = np.linspace(0, 1, 78)
    t = length * u
    c = np.stack((0.028 - 0.016 * t - 0.025 * t * t, -0.013 * t, 0.022 + 0.112 * t - 0.019 * t * t), axis=1)
    r = 0.017 + 0.0015 * np.sin(np.pi * t)
    r *= (
        np.interp(u, [0, 0.015, 0.08, 0.92, 0.975, 1], [0, 0.72, 1, 1, 0.76, 0])
        if length == 1
        else np.interp(u, [0, 0.02, 0.1, 0.964, 0.98, 1], [0, 0.8, 1, 1, 0.85, 0])
    )
    colors = (u > 0.958).astype(int)
    return sweep("Fruit", c, r, [skin_color, cut_face], colors, 0.018, bite=length != 1)


def strip(angle, length, lift, yellow, pith):
    # Solid ribbons with a pale concave lining, rolled yellow lips and pointed ends.
    t = np.linspace(0, 1, 66)[:, None]
    w = np.linspace(-1, 1, 21)[None, :]
    along = np.array([cos(angle), sin(angle), 0])
    across = np.array([-sin(angle), cos(angle), 0])
    reach = 0.006 + length * t**0.94
    height = (
        0.0046 + 0.024 * (1 - t) ** 5 + lift * np.sin(np.pi * np.minimum(1, t * 1.35)) ** 2 + 0.011 * t**20
    )
    width = 0.020 * np.interp(t, [0, 0.13, 0.48, 0.8, 0.91, 0.98, 1], [0.6, 0.88, 1, 0.88, 0.62, 0.27, 0.055])
    base = (
        [0.028, 0, 0]
        + (reach[..., None] * along)
        + (w * width + 0.008 * t * t)[..., None] * across
        + (height + 0.007 * w * w * (1 - t**6))[..., None] * [0, 0, 1]
    )
    other = base - 0.0045 * np.array([0, 0, 1])
    vertices = np.concatenate((base, other[:, ::-1]), axis=1)
    vertices = np.concatenate((vertices, vertices[:, :1]), axis=1)
    lining = np.zeros((65, 42), dtype=np.int32)
    lining[1:61, 2:18] = 1
    return mesh("Loose peel", vertices.reshape(-1, 3), grid(66, 43), [yellow, pith], lining)


def banana(origin):
    parent = bpy.data.objects.new("Banana", None)
    scene.collection.objects.link(parent)
    parent.location = origin
    parent.rotation_euler.z = radians(16)
    yellow = skin()
    green = material("Stem", "b8ab32", 0.56, grain=410)
    dark = material("Blossom", "542912", 0.65)
    ivory = material("Flesh", "ffe7a7", 0.48, grain=580)
    lining = material("Pith", "e7c35d", 0.56, grain=520)
    bitten = material("Bite", "fff3cf")
    whole(yellow, green, dark).parent = parent
    blossom = bpy.data.objects.new("Opened peel", None)
    scene.collection.objects.link(blossom)
    blossom.parent = parent
    for theta, length, lift in (
        (-148, 0.142, 0.017),
        (-64, 0.099, 0.012),
        (18, 0.102, 0.016),
        (143, 0.147, 0.024),
    ):
        obj = strip(radians(theta), length, lift, yellow, lining)
        exposure(obj, OPEN).parent = blossom
    t = np.linspace(0, 1, 66)
    stem = np.stack((0.027 + 0.031 * t**2, 0.008 * t, 0.005 + 0.077 * t), axis=1)
    radius = np.interp(
        t, [0, 0.08, 0.28, 0.46, 0.74, 0.92, 0.98, 1], [0, 0.018, 0.021, 0.016, 0.006, 0.0065, 0.007, 0]
    )
    neck = sweep("Stem", stem, radius, [yellow, green, dark], np.select([t > 0.93, t > 0.72], [2, 1], 0))
    exposure(neck, OPEN).parent = blossom
    for begin, end, size, lift in zip(
        (OPEN, *BITES),
        BITES,
        (1, 0.69, 0.36),
        [(0, 0, -0.007), (-0.013, 0.003, 0.008), (-0.030, 0.006, 0.035)],
    ):
        piece = exposure(pulp(size, ivory, bitten), begin, end)
        piece.parent = blossom
        # A tiny squash on first contact. The two shorter pieces jump up into the close-up.
        piece.keyframe_insert(data_path="location", frame=end - 4)
        piece.location = lift
        piece.keyframe_insert(data_path="location", frame=end - 1)
    for frame, squash in [(OPEN, 0.78), (OPEN + 3, 1.08), (OPEN + 7, 1.0)] + [
        pair for beat in BITES for pair in [(beat - 1, 1.0), (beat, 0.82), (beat + 2, 1.07), (beat + 5, 1.0)]
    ]:
        blossom.scale = (1 + 0.25 * (1 - squash), 1 + 0.25 * (1 - squash), squash)
        blossom.keyframe_insert(data_path="scale", frame=frame)
    # Bits leave the bite and land on the mat. Keep their paths short enough to read in the insert.
    rng = np.random.default_rng(26)
    for i, frame in enumerate(BITES):
        for j in range(5):
            r = rng.uniform(0.0015, 0.0031)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r)
            crumb = bpy.context.object
            crumb.name = "Crumb"
            crumb.parent = parent
            crumb.data.materials.append(ivory)
            exposure(crumb, frame)
            v = np.array([rng.uniform(-0.28, 0.24), rng.uniform(-0.31, -0.1), rng.uniform(0.22, 0.48)])
            o = np.array([-0.018 + i * 0.016, 0, 0.092 - 0.022 * i])
            for k in range(13):
                time = k / 30
                p = o + v * time - np.array([0, 0, 4.905 * time * time])
                p[2] = max(p[2], r)
                crumb.location = p
                crumb.keyframe_insert(data_path="location", frame=frame + k)
                if p[2] <= r:
                    break
