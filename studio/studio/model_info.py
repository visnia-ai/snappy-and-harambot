"""The compiled MuJoCo model as the browser needs it: body tree, joints, geoms, keyframes and meshes.

The browser does its own forward kinematics from these numbers (same maths as mj_kinematics), so every
stream only has to carry qpos. `reference` holds MuJoCo's own body poses for each keyframe; the client
checks its kinematics against them when it loads. One ModelInfo per robot (studio/registry.py).
"""

from __future__ import annotations

import json
import threading

import mujoco
import numpy as np


def _floats(a) -> list[float]:
    return [round(float(x), 9) for x in np.ravel(a)]


CREASE_DEG = 35.0  # edges sharper than this stay sharp, flatter ones are smoothed


def crease_normals(V: np.ndarray, F: np.ndarray, crease_deg: float = CREASE_DEG):
    """Per-corner normals that smooth across curved surfaces but keep sharp CAD edges sharp.

    MuJoCo's own vertex normals average every face around a vertex, so a vertex on a hole rim or a plate edge
    gets a normal halfway between the two faces; on long thin CAD triangles that shows as dark smears.
    Here each corner averages (area-weighted) only the faces around its vertex within `crease_deg` of its own
    face. Vertices are split where their corners disagree. Returns (vertices, normals, faces).
    """
    nv, nf = len(V), len(F)
    area = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # length = 2 x triangle area
    length = np.linalg.norm(area, axis=1, keepdims=True)
    unit = np.divide(area, length, out=np.zeros_like(area), where=length > 0)

    corner_vert = F.ravel()
    corner_face = np.repeat(np.arange(nf), 3)
    order = np.argsort(corner_vert, kind="stable")
    sv, sf = corner_vert[order], corner_face[order]
    counts = np.bincount(corner_vert, minlength=nv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    # Every (corner, other face around the same vertex) pair, in sorted-corner indices.
    k = counts[sv]
    pair_corner = np.repeat(np.arange(len(sv)), k)
    pair_other = np.repeat(starts[sv], k) + (np.arange(len(pair_corner)) - np.repeat(np.cumsum(k) - k, k))
    fc, fg = sf[pair_corner], sf[pair_other]
    keep = np.einsum("ij,ij->i", unit[fc], unit[fg]) > np.cos(np.radians(crease_deg))
    pc, pg = pair_corner[keep], fg[keep]
    acc = np.stack([np.bincount(pc, weights=area[pg, j], minlength=len(sv)) for j in range(3)], axis=1)
    norm = np.linalg.norm(acc, axis=1, keepdims=True)
    sorted_normals = np.where(norm > 0, acc / np.maximum(norm, 1e-30), unit[sf])
    normals = np.empty_like(sorted_normals)
    normals[order] = sorted_normals

    # One output vertex per distinct (vertex, normal).
    quant = np.round(normals * 4096).astype(np.int64)
    keys = np.column_stack([corner_vert.astype(np.int64), quant])
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return V[corner_vert[first]], normals[first], inverse.reshape(-1, 3)


class ModelInfo:
    """One robot's compiled model (Robot.load_model), its JSON, mesh blob and per-part CAD meshes, each built once
    and kept until reload()."""

    def __init__(self, robot):
        self.robot = robot
        self._lock = threading.RLock()
        self._cache: dict[str, object] = {}

    def _cached(self, key: str, build):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = build()
            return self._cache[key]

    def reload(self) -> None:
        """Forget the compiled model, so the next request recompiles it from the files on disk."""
        with self._lock:
            self._cache.clear()
        getattr(self.robot, "reload", lambda: None)()   # (an adapter's own caches of those files)

    def load_model(self) -> mujoco.MjModel:
        return self._cached("model", self.robot.load_model)

    def model_json(self) -> dict:
        return self._cached("json", self._model_json)

    def render_meshes(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """(vertices, normals, faces) of every compiled MuJoCo mesh, with crease-angle normals."""
        return self._cached("meshes", self._render_meshes)

    def mesh_blob(self) -> bytes:
        return self._cached("blob", self._mesh_blob)

    def parts_json(self) -> dict | None:
        p = self._cached("parts", self._parts)
        return p[0] if p else None

    def parts_blob(self) -> bytes | None:
        p = self._cached("parts", self._parts)
        return p[1] if p else None

    # ------------------------------------------------------------------------------------------ builders
    def _model_json(self) -> dict:
        m = self.load_model()
        robot = self.robot
        joint_groups = {j: group for group, joints in robot.joint_groups.items() for j in joints}
        cad_export = robot.cad_export
        cad = json.loads(cad_export.read_text())["links"] if cad_export and cad_export.exists() else {}

        bodies = []
        for b in range(m.nbody):
            name = m.body(b).name
            link = cad.get(name, {})
            bodies.append({
                "id": b,
                "name": name,
                "parent": int(m.body_parentid[b]),
                "pos": _floats(m.body_pos[b]),
                "quat": _floats(m.body_quat[b]),
                "jntadr": int(m.body_jntadr[b]),
                "jntnum": int(m.body_jntnum[b]),
                "mass": float(m.body_mass[b]),
                "ipos": _floats(m.body_ipos[b]),
                "inertia": _floats(m.body_inertia[b]),
                "cad": {"group": link.get("group"), "parts": link.get("parts", [])} if link else None,
            })

        actuated = {m.joint(int(m.actuator_trnid[a, 0])).name: m.actuator(a).name for a in range(m.nu)
                    if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        joints = []
        for j in range(m.njnt):
            name = m.joint(j).name
            joints.append({
                "id": j,
                "name": name,
                "type": int(m.jnt_type[j]),  # 0 free, 1 ball, 2 slide, 3 hinge
                "body": int(m.jnt_bodyid[j]),
                "qposadr": int(m.jnt_qposadr[j]),
                "pos": _floats(m.jnt_pos[j]),
                "axis": _floats(m.jnt_axis[j]),
                "limited": bool(m.jnt_limited[j]),
                "range": _floats(m.jnt_range[j]),
                "group": joint_groups.get(name, "root" if m.jnt_type[j] == 0 else "other"),
                "actuator": actuated.get(name),
            })

        geoms = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0:
                continue  # the floor: the browser draws its own
            geoms.append({
                "id": g,
                "name": m.geom(g).name,
                "body": int(m.geom_bodyid[g]),
                "type": int(m.geom_type[g]),  # 2 sphere, 3 capsule, 4 ellipsoid, 5 cylinder, 6 box, 7 mesh
                "size": _floats(m.geom_size[g]),
                "pos": _floats(m.geom_pos[g]),
                "quat": _floats(m.geom_quat[g]),
                "rgba": _floats(m.geom_rgba[g]),
                "mesh": int(m.geom_dataid[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1,
                "collision": bool(m.geom_contype[g] or m.geom_conaffinity[g]),
            })

        # Mesh layout inside /meshes.bin: positions f32[3n], normals f32[3n], indices u32[3f] per mesh.
        meshes, offset = [], 0
        for i, (V, _, F) in enumerate(self.render_meshes()):
            nv, nf = len(V), len(F)
            meshes.append({"name": m.mesh(i).name, "nvert": nv, "nface": nf, "offset": offset})
            offset += (nv * 3 * 2 + nf * 3) * 4

        keyframes, reference = [], {}
        d = mujoco.MjData(m)
        for k in range(m.nkey):
            name = m.key(k).name
            keyframes.append({"name": name, "qpos": _floats(m.key_qpos[k])})
            d.qpos[:] = m.key_qpos[k]
            mujoco.mj_kinematics(m, d)
            reference[name] = {"xpos": _floats(d.xpos), "xquat": _floats(d.xquat)}

        return {
            "nq": int(m.nq),
            "nbody": int(m.nbody),
            "qpos0": _floats(m.qpos0),
            "timestep": float(m.opt.timestep),
            "total_mass": float(sum(m.body_mass)),
            "bodies": bodies,
            "joints": joints,
            "geoms": geoms,
            "meshes": meshes,
            "meshes_bytes": offset,
            "keyframes": keyframes,
            "reference": reference,
        }

    def _render_meshes(self):
        m = self.load_model()
        out = []
        for i in range(m.nmesh):
            v0, nv = m.mesh_vertadr[i], m.mesh_vertnum[i]
            f0, nf = m.mesh_faceadr[i], m.mesh_facenum[i]
            out.append(crease_normals(m.mesh_vert[v0 : v0 + nv].astype(np.float64), m.mesh_face[f0 : f0 + nf]))
        return out

    def _mesh_blob(self) -> bytes:
        chunks = []
        for V, N, F in self.render_meshes():
            chunks += [
                np.ascontiguousarray(V, dtype=np.float32).tobytes(),
                np.ascontiguousarray(N, dtype=np.float32).tobytes(),
                np.ascontiguousarray(F, dtype=np.uint32).tobytes(),
            ]
        return b"".join(chunks)

    def _parts(self) -> tuple[dict, bytes] | None:
        """Every CAD part (Robot.parts_json/parts_bin) in its MuJoCo body's frame, in metres, with crease-angle normals.

        The CAD is exported in the design pose, which is qpos0 (all joints at zero), so a part moves into its body
        frame with the inverse of that body's qpos0 pose. Directions (`dir`) are in the part's body frame too.
        """
        robot = self.robot
        if not (robot.parts_json and robot.parts_bin and robot.parts_json.exists() and robot.parts_bin.exists()):
            return None
        m = self.load_model()
        d = mujoco.MjData(m)
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        spec = json.loads(robot.parts_json.read_text())
        raw = robot.parts_bin.read_bytes()
        index = {p["name"]: i for i, p in enumerate(spec["parts"])}
        parts, chunks, offset = [], [], 0
        for p in spec["parts"]:
            b = m.body(p["body"]).id
            pos, R = d.xpos[b], d.xmat[b].reshape(3, 3)
            o = p["offset"]
            V = np.frombuffer(raw, dtype=np.float32, count=p["nvert"] * 3, offset=o).reshape(-1, 3) * 1e-3
            F = np.frombuffer(raw, dtype=np.uint32, count=p["nface"] * 3, offset=o + p["nvert"] * 12).reshape(-1, 3)
            V, N, F = crease_normals((V - pos) @ R, F)
            chunks += [V.astype(np.float32).tobytes(), N.astype(np.float32).tobytes(), F.astype(np.uint32).tobytes()]
            parts.append({
                "name": p["name"],
                "kind": p["kind"],
                "category": p["category"],
                "body": b,
                "color": p["color"],
                "center": _floats((np.array(p["center"]) * 1e-3 - pos) @ R),
                "host": index.get(p["host"], -1) if p["host"] else -1,
                "dir": _floats(np.array(p["dir"]) @ R) if p["dir"] else None,
                "length": p["length"] * 1e-3 if p["length"] else None,
                "nvert": len(V),
                "nface": len(F),
                "offset": offset,
            })
            offset += (len(V) * 6 + len(F) * 3) * 4
        return {"parts": parts, "bytes": offset}, b"".join(chunks)
