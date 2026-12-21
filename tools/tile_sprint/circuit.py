"""Tiled room and a single strip of finish tape. Metres, race along +X."""

from math import pi

import numpy as np
from mathutils import Matrix
from workshop import area, box, linear, material, mesh, scene

palette = {}


def paint(hexcode, glow=0):
    key = (hexcode, glow)
    if key not in palette:
        m = material(hexcode, hexcode, 0.51)
        if glow:
            sh = m.node_tree.nodes["Principled BSDF"]
            sh.inputs["Emission Color"].default_value = linear(hexcode)
            sh.inputs["Emission Strength"].default_value = glow
        palette[key] = m
    return palette[key]


def brick(p, d, c, r=0.002, angle=0):
    return box("Set", p, d, paint(c) if isinstance(c, str) else c, r, angle)


def lathe(name, p, z, r, mat, count=24):
    a = 2 * pi * np.arange(count) / count
    x = np.outer(r, np.cos(a))
    y = np.outer(r, np.sin(a))
    verts = np.stack(
        [x, y, np.broadcast_to(np.array(z)[:, None], x.shape)], -1
    ).reshape(-1, 3)
    idx = np.arange(len(verts)).reshape(-1, count)
    nxt = np.roll(idx, -1, axis=1)
    f = np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1, 4)
    ob = mesh(name, verts, f, [paint(mat) if isinstance(mat, str) else mat])
    ob.location = p
    return ob


def pole(p, h, r, mat, top=None, n=18):
    a = r if top is None else top
    return lathe("Post", p, [0, 0, h, h], [0.00001, r, a, 0.00001], mat, n)


def ball(p, d, mat, n=18):
    a = np.linspace(-pi / 2, pi / 2, 13)
    ob = lathe("Round", p, np.sin(a), np.cos(a), mat, n)
    ob.scale = d
    return ob


def slate():
    m = material("Charcoal stone", "333638", 0.37)
    nd = m.node_tree.nodes
    link = m.node_tree.links.new
    shader = nd["Principled BSDF"]
    tc = nd.new("ShaderNodeTexCoord")

    def grain(freq, detail):
        node = nd.new("ShaderNodeTexNoise")
        node.inputs["Scale"].default_value = freq
        node.inputs["Detail"].default_value = detail
        node.inputs["Roughness"].default_value = 0.58
        link(tc.outputs["Object"], node.inputs["Vector"])
        return node.outputs["Fac"]

    def colour(inp, a, b):
        ramp = nd.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = a
        ramp.color_ramp.elements[1].position = 0.76
        ramp.color_ramp.elements[1].color = b
        link(inp, ramp.inputs["Fac"])
        return ramp.outputs[0]

    mineral = grain(5.5, 6)
    grit = grain(125, 3)
    link(
        colour(mineral, linear("272a2a"), linear("414444")), shader.inputs["Base Color"]
    )
    link(
        colour(grit, (0.27, 0.27, 0.27, 1), (0.48, 0.48, 0.48, 1)),
        shader.inputs["Roughness"],
    )
    b = nd.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.26
    b.inputs["Distance"].default_value = 0.00052
    link(grit, b.inputs["Height"])
    link(b.outputs[0], shader.inputs["Normal"])
    return m


def room():
    # A continuous 60 cm grid and one 48 mm strip of tape. No lane markings.
    tile = slate()
    brick((0.6, 0, -0.024), (9, 7, 0.044), "17191b", 0)
    for k in range(-4, 8):
        for j in range(-5, 5):
            ob = brick(
                (k * 0.60 + 0.30, (j + 0.5) * 0.60, -0.010),
                (0.5978, 0.5978, 0.020),
                tile,
                0.0009,
            )
            # Fixed texture coordinates so the tile grain continues through the frame.
            ob.data.transform(Matrix.Translation(ob.location))
            ob.location = (0, 0, 0)
    brick((2.024, 0, 0.00013), (0.048, 1.42, 0.00026), "fff7d9", 0.00011)
    # Opposite the camera, low media cabinet on a recessed white plinth.
    white = material("Cabinet", "eeeae0", 0.38)
    paintwall = material("Warm plaster", "e8e4dc", 0.83)
    brick((1.05, 1.985, 1.34), (7.2, 0.085, 2.7), paintwall)
    brick((0.99, 1.925, 0.048), (7, 0.025, 0.096), white, 0.002)
    brick((0.60, 1.68, 0.041), (2.28, 0.33, 0.080), "c5c1b6", 0.002)
    brick((0.60, 1.675, 0.358), (2.42, 0.477, 0.565), white, 0.004)
    brick((0.60, 1.644, 0.667), (2.49, 0.562, 0.055), white, 0.004)
    brick((0.60, 1.423, 0.363), (2.411, 0.033, 0.541), "55534f", 0.002)
    for x in [-0.304, 0.30, 0.90, 1.505]:
        if x == 1.505 or x == -0.304:
            for j in range(3):
                brick((x, 1.395, 0.180 + j * 0.18), (0.594, 0.032, 0.176), white, 0.002)
        else:
            brick((x, 1.395, 0.36), (0.598, 0.032, 0.537), white, 0.002)
    brick((0.58, 1.55, 0.751), (1.57, 0.14, 0.112), "282934", 0.01)
    brick((0.58, 1.715, 1.274), (1.984, 0.061, 1.117), "15181e", 0.016)
    brick(
        (0.58, 1.682, 1.274),
        (1.949, 0.01, 1.075),
        material("Screen", "1b1d21", 0.19),
        0.008,
    )
    brick((-0.78, 1.69, 0.351), (0.231, 0.406, 0.663), "222427", 0.018)
    brick((-0.78, 1.483, 0.349), (0.208, 0.018, 0.593), "11141a", 0.008)
    # Warm-white door, metal hinges, floor gap. The open part of the room is on the left.
    brick((-1.87, 0.78, 1.38), (0.10, 3.8, 2.77), paintwall, 0.003)
    brick((-1.794, 0.29, 1.084), (0.056, 1.094, 2.177), "aea999", 0.002)
    brick((-1.751, 0.29, 1.079), (0.050, 1.089, 2.127), white, 0.003)
    for y in [-0.276, 0.855]:
        brick((-1.788, y, 1.092), (0.107, 0.037, 2.18), white, 0.003)
    for h in [0.18, 0.98, 1.87]:
        pole((-1.713, 0.827, h), 0.086, 0.008, material("Hinge", "989485", 0.3, 0.55))
    brick((-1.692, -0.182, 0.974), (0.023, 0.026, 0.172), "bbb8ad", 0.008)
    brick((-1.636, -0.135, 1.003), (0.057, 0.141, 0.02), "868681", 0.009)
    brick((-1.799, -0.692, 0.051), (0.049, 0.774, 0.102), white)
    brick((-1.803, 1.395, 0.051), (0.046, 1.057, 0.102), white)
    brick((-2.75, -1.89, 1.28), (0.06, 1.76, 2.57), paint("fff8e6", 2.2))
    for y in (-2.67, -1.85, -1.06):
        brick((-2.68, y, 1.26), (0.08, 0.042, 2.52), white)
    # Soft day light from the side; the card, window and high bounce stay outside the run.
    scene.world.use_nodes = False
    scene.world.color = (0.205, 0.231, 0.265)
    area(
        "Daylight",
        (-1.28, -1.68, 1.32),
        (0.46, 0, 0.14),
        (1.85, 1.92),
        113,
        (0.85, 0.94, 1),
    )
    area(
        "Ceiling", (0.74, 0.37, 2.54), (0.8, 0, 0.15), (3.1, 1.54), 38, (1, 0.90, 0.77)
    )
    area(
        "Window",
        (3.7, -0.71, 1.64),
        (1.6, 0.47, 0.21),
        (1.68, 1.94),
        108,
        (1, 0.935, 0.85),
    )
    area("Edge", (0.6, 1.14, 1.97), (0.58, -0.8, 0.0), (2.4, 0.51), 26, (1, 0.95, 0.9))
