"""Draw a robot in its design's own colours.

A model file made for simulation usually has one plain mesh per link. The CAD that
produced it often also exports the same links as glTF files with every part in its
own colour. A manifest can point at a folder of those::

    visuals = "path/to/glb"      # one <body name>.glb per body, in that body's frame

and clips are then drawn with them. Only the picture changes: this builds a second
model for the renderer, with the same joints and the same state layout as the one
that is simulated, so nothing about the physics or the design fingerprint moves.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mujoco
import numpy as np

from .robot import PREFIX, Robot

_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_Y_UP_TO_Z_UP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])     # glTF is y-up, MuJoCo z-up


def _srgb(linear) -> list[float]:
    """glTF stores colours as linear light; a renderer wants them as displayed."""
    c = np.clip(np.asarray(linear[:3], float), 0, 1)
    return [*np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055), float(linear[3]) if len(linear) > 3 else 1.0]


def read_glb(path: Path) -> list[tuple[list[float], np.ndarray, np.ndarray]]:
    """A binary glTF file as (colour, vertices, triangles) per material, in the file's root frame, z up."""
    doc, parts = _glb_meshes(path, by_node=False)
    out = []
    for material, (verts, faces) in parts.items():
        pbr = doc["materials"][material].get("pbrMetallicRoughness", {}) if material >= 0 else {}
        out.append((_srgb(pbr.get("baseColorFactor", [0.6, 0.6, 0.6, 1.0])), verts, faces))
    return out


def read_glb_parts(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A binary glTF file as {node name: (vertices, triangles)}, in the file's root frame, z up: the design's parts one
    by one (the CAD names each part's node: palm_shell, grip_strip, J4_servo, ...)."""
    return _glb_meshes(path, by_node=True)[1]


def _glb_meshes(path: Path, by_node: bool) -> tuple[dict, dict]:
    """The glTF document and its triangles grouped by material (or by node name), as {group: (vertices, faces)}."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"{path} is not a binary glTF file")
    size, _ = struct.unpack_from("<I4s", raw, 12)
    doc, blob = json.loads(raw[20:20 + size]), raw[20 + size + 8:]

    def accessor(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        dtype, width = np.dtype(_DTYPE[a["componentType"]]), _WIDTH[a["type"]]
        start, stride = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride") or dtype.itemsize * width
        flat = np.frombuffer(blob, np.uint8, stride * (a["count"] - 1) + dtype.itemsize * width, start)
        rows = np.lib.stride_tricks.as_strided(flat, (a["count"], dtype.itemsize * width), (stride, 1))
        return np.ascontiguousarray(rows).view(dtype).reshape(a["count"], width)

    def local(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * node.get("scale", [1, 1, 1])
        m[:3, 3] = node.get("translation", [0, 0, 0])
        return m

    parts: dict = {}                                                    # group -> vertices, triangles, count

    def walk(i: int, parent: np.ndarray) -> None:
        node = doc["nodes"][i]
        world = parent @ local(node)
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue                                            # triangles only
                v = accessor(prim["attributes"]["POSITION"]).astype(float)
                v = (v @ world[:3, :3].T + world[:3, 3]) @ _Y_UP_TO_Z_UP.T
                f = accessor(prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim else np.arange(len(v)).reshape(-1, 3)
                group = node.get("name", f"node {i}") if by_node else prim.get("material", -1)
                verts, faces, n = parts.setdefault(group, ([], [], 0))
                verts.append(v), faces.append(f + n)
                parts[group] = (verts, faces, n + len(v))
        for child in node.get("children", []):
            walk(child, world)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    return doc, {g: (np.concatenate(v), np.concatenate(f)) for g, (v, f, _) in parts.items()}


def visual_model(robot: Robot) -> mujoco.MjModel:
    """The model to hand a renderer: the design's coloured parts if the manifest names them,
    otherwise the simulated model itself. A state from one draws directly on the other."""
    if "visual_model" in robot.extras:
        return robot.extras["visual_model"]
    model, folder = robot.model, robot.extras.get("visuals")
    if folder and Path(folder).is_dir():
        spec = robot.extras["build_spec"]()
        G, swapped = mujoco.mjtGeom, 0
        for body in spec.bodies:
            file = Path(folder) / f"{body.name}.glb"
            if not file.is_file():
                continue
            for geom in body.geoms:                                     # the plain mesh this replaces
                if geom.type == G.mjGEOM_MESH:                          # (colliding or not: this model is only drawn)
                    geom.group = 4                                      # groups 3-5 are not drawn
            for k, (rgba, verts, faces) in enumerate(read_glb(file)):
                name = f"{PREFIX}skin_{body.name}_{k}"
                spec.add_mesh(name=name, uservert=verts.ravel(), userface=faces.ravel().astype(np.int32),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                body.add_geom(name=name, type=G.mjGEOM_MESH, meshname=name, rgba=rgba, contype=0, conaffinity=0,
                              group=2, mass=0.0)
            swapped += 1
        if swapped:
            model = spec.compile()
            if (model.nq, model.nv, model.nbody) != (robot.model.nq, robot.model.nv, robot.model.nbody):
                raise RuntimeError("coloured model does not line up with the simulated one")
    robot.extras["visual_model"] = model
    return model
