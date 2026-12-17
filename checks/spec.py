"""Check 1, spec: parts measure what they should, and the MuJoCo model is the CAD, 1:1.

Dimensions. Each spec item names a part, what to measure and the intended value with a
tolerance: "box" is the part's three extents (smallest oriented box, sorted), "diameter" its
largest round face, "mass" its mass, "distance" the length between two joints.

MuJoCo replica. The compiled MJCF is compared with the CAD it was generated from:
- the same bodies, joined in the same tree, with joints at the same place, on the same axis,
  over the same range;
- each body's mass, centre of mass and inertia;
- each body's mesh against the CAD solids of that link, in both directions (nothing extra,
  nothing missing);
- every collision shape against the CAD part it stands for (a foot sphere against the printed
  foot, the body's collision shape against the body);
- the pose of every body at several joint configurations.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import trimesh

from .common import Finding, Result, to_mesh


@dataclass
class SpecItem:
    part: str
    measure: str                 # box | diameter | mass | distance
    expected: object             # float, or (a, b, c) for box
    tol: float
    source: str = ""             # where the intended value comes from


def measure(solid, how: str, mass: float | None = None):
    if how == "box":
        m = to_mesh(solid, 0.05, 0.2)
        return tuple(sorted(float(x) for x in m.bounding_box_oriented.primitive.extents))
    if how == "diameter":
        from .common import cylinders
        cs = cylinders(solid)
        return max((2 * c.radius for c in cs), default=float("nan"))
    if how == "mass":
        return mass
    raise ValueError(how)


def check_dimensions(parts: dict, items: list[SpecItem], masses: dict | None = None,
                     distances: dict | None = None) -> Result:
    res = Result("spec")
    rows = []
    for it in items:
        if it.measure == "distance":
            got = (distances or {}).get(it.part)
        elif it.part not in parts:
            res.findings.append(Finding("spec", it.part, "spec names a part the design does not have"))
            continue
        else:
            got = measure(parts[it.part], it.measure, (masses or {}).get(it.part))
        exp = it.expected
        if isinstance(exp, (tuple, list)):
            exp = tuple(sorted(exp))
            off = max(abs(a - b) for a, b in zip(got, exp))
        else:
            off = abs(got - exp)
        rows.append((it.part, it.measure, exp, got, round(off, 3)))
        if off > it.tol:
            fmt = (lambda v: "x".join(f"{x:.2f}" for x in v)) if isinstance(exp, tuple) else (lambda v: f"{v:.2f}")
            res.findings.append(Finding("spec", it.part, f"{it.measure} is {fmt(got)}, intended {fmt(exp)} "
                                        f"(+/- {it.tol}){' per ' + it.source if it.source else ''}", value=off))
    res.summary = {"items": len(items), "rows": rows}
    return res


def _body_mesh(m, body: int) -> trimesh.Trimesh | None:
    """All visual mesh geoms of a MuJoCo body, in the body's frame, in mm."""
    parts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g]:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        parts.append(trimesh.Trimesh((v @ R.reshape(3, 3).T + m.geom_pos[g]) * 1000, f, process=False))
    return trimesh.util.concatenate(parts) if parts else None


def _primitive_points(m, g: int, n: int = 400) -> np.ndarray:
    """Points on the surface of a sphere, capsule or box collision geom, in its body's frame, mm."""
    t, size = m.geom_type[g], m.geom_size[g]
    rng = np.random.default_rng(g)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        p = u * size[0]
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r, h = size[0], size[1]
        side = rng.random(n) < 0.5                            # half on the straight part, half on the two caps
        a = rng.uniform(0, 2 * np.pi, n)
        cyl = np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(-h, h, n)], 1)
        caps = u * r
        caps[:, 2] += np.sign(u[:, 2]) * h
        p = np.where(side[:, None], cyl, caps)
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        p = rng.uniform(-1, 1, (n, 3)) * size
        k = rng.integers(0, 3, n)
        p[np.arange(n), k] = np.sign(rng.uniform(-1, 1, n)) * size[k]
    else:
        return np.zeros((0, 3))
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return (p @ R.reshape(3, 3).T + m.geom_pos[g]) * 1000


def surface_gap(a: trimesh.Trimesh, b_pts: np.ndarray) -> np.ndarray:
    """Distance from each point to the surface of mesh a (exact; common.surface_distance, as trimesh's closest_point)."""
    from .common import surface_distance

    return surface_distance(a, b_pts)


def mesh_gaps(mesh: trimesh.Trimesh, ref: trimesh.Trimesh, samples: int = 3000) -> tuple[float, tuple, float, tuple]:
    """How far the MJCF's mesh of a body strays from the CAD's (and the CAD's from it): (largest gap of the MJCF's
    surface from the CAD's, mm, where on the MJCF's; largest gap of the CAD's from the MJCF's, where on the CAD's),
    each from `samples` points spread over the surface, in the body's frame."""
    pts_m, _ = trimesh.sample.sample_surface(mesh, samples, seed=2)
    pts_c, _ = trimesh.sample.sample_surface(ref, samples, seed=3)
    gm, gc = surface_gap(ref, pts_m), surface_gap(mesh, pts_c)
    return (float(gm.max()), tuple(map(float, pts_m[int(gm.argmax())])),
            float(gc.max()), tuple(map(float, pts_c[int(gc.argmax())])))


def body_meshes(mjcf: str) -> dict:
    """body name -> its visual meshes in the body's frame, mm (None: it has none), from the compiled MJCF."""
    m = mujoco.MjModel.from_xml_path(str(mjcf))
    return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): _body_mesh(m, b) for b in range(1, m.nbody)}


def check_mjcf(mjcf: str, links: list[dict], meshes: dict, collision_parts: dict, poses: list[dict],
               mesh_tol: float = 0.15, shape_tol: float = 0.3, gaps=None) -> Result:
    """links: [{name, parent, joint, origin (mm, in parent frame), axis, range, mass (kg), com (m), inertia (kg m2)}]
    meshes: link -> CAD mesh of that link in its frame (mm); read only for the links `gaps` does not answer.
    collision_parts: MJCF geom name -> (link, CAD mesh in the link frame, mm) of the part the collision shape stands
    for; a collision geom with no entry is a failure. gaps: optional (link, MJCF body mesh) -> mesh_gaps() for it, or
    None to measure it here (checks.run passes one that remembers them)."""
    res = Result("spec-mjcf")
    m = mujoco.MjModel.from_xml_path(mjcf)
    d = mujoco.MjData(m)

    def bad(part, msg, v=None, point=None):
        res.findings.append(Finding("spec-mjcf", part, msg, value=v, point=point))
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(1, m.nbody)}
    cad = {lk["name"]: lk for lk in links}
    for n in set(cad) - set(names):
        bad(n, "is in the CAD but not in the MJCF")
    for n in set(names) - set(cad):
        bad(n, "is in the MJCF but not in the CAD")
    for n, lk in cad.items():
        if n not in names:
            continue
        b = names[n]
        parent = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.body_parentid[b])
        if lk["parent"] and parent != lk["parent"]:
            bad(n, f"hangs from {parent} in the MJCF, from {lk['parent']} in the CAD")
        if lk["joint"]:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, lk["joint"])
            if j < 0:
                bad(n, f"joint {lk['joint']} missing from the MJCF")
            else:
                dp = np.linalg.norm(m.body_pos[b] * 1000 - np.asarray(lk["origin"]))
                if dp > 0.01:
                    bad(n, f"joint {lk['joint']} is {dp:.3f} mm from where the CAD puts it", dp, (0.0, 0.0, 0.0))
                if np.degrees(np.arccos(np.clip(m.jnt_axis[j] @ np.asarray(lk["axis"]), -1, 1))) > 0.01:
                    bad(n, f"joint {lk['joint']} axis {m.jnt_axis[j]} differs from the CAD's {lk['axis']}")
                if np.abs(m.jnt_range[j] - np.asarray(lk["range"])).max() > 1e-3:
                    bad(n, f"joint {lk['joint']} range {m.jnt_range[j].round(3)} differs from the declared "
                        f"{np.round(lk['range'], 3)}")
        dm = abs(m.body_mass[b] - lk["mass"]) * 1000
        if dm > 0.1:
            bad(n, f"mass {m.body_mass[b] * 1000:.1f} g in the MJCF, {lk['mass'] * 1000:.1f} g in the CAD", dm)
        if np.linalg.norm(m.body_ipos[b] - np.asarray(lk["com"])) * 1000 > 0.05:
            bad(n, f"centre of mass {np.linalg.norm(m.body_ipos[b] - lk['com']) * 1000:.2f} mm from the CAD's")
        I = np.zeros(9)
        mujoco.mju_quat2Mat(I, m.body_iquat[b])
        R = I.reshape(3, 3)
        Im = R @ np.diag(m.body_inertia[b]) @ R.T
        Ic = np.asarray(lk["inertia"])
        if np.abs(Im - Ic).max() > 0.01 * np.abs(Ic).max() + 1e-12:
            bad(n, f"inertia differs from the CAD's by {np.abs(Im - Ic).max() / np.abs(Ic).max():.1%}")
        mesh = _body_mesh(m, b)
        g = gaps(n, mesh) if gaps is not None and mesh is not None else None
        if g is None:
            ref = meshes.get(n)
            if mesh is None or ref is None:
                bad(n, "has no visual mesh to compare" if mesh is None else "has no CAD mesh to compare")
                continue
            g = mesh_gaps(mesh, ref)
        out_m, at_m, out_c, at_c = g
        if out_m > mesh_tol:
            bad(n, f"MJCF mesh has surface up to {out_m:.2f} mm away from the CAD", out_m, at_m)
        if out_c > mesh_tol:
            bad(n, f"CAD has surface up to {out_c:.2f} mm away from the MJCF mesh (something missing)", out_c, at_c)
    # collision shapes
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_bodyid[g] == 0:
            continue
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom {g}"
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            continue                                  # a mesh collider is the visual mesh, already compared
        if gname not in collision_parts:
            bad(body, f"collision shape {gname} stands for no CAD part")
            continue
        link, part_mesh = collision_parts[gname]
        pts = _primitive_points(m, g)
        gap = surface_gap(part_mesh, pts)
        if gap.max() > shape_tol:
            bad(body, f"collision shape {gname} is up to {gap.max():.2f} mm off the CAD part it stands for", gap.max(),
                pts[int(gap.argmax())])
    # poses
    for q in poses:
        T = {}
        for lk in links:
            A = trimesh.transformations.rotation_matrix(q.get(lk["joint"], 0.0), lk["axis"]) if lk["joint"] else np.eye(4)
            A[:3, 3] = np.asarray(lk["origin"]) / 1000
            T[lk["name"]] = (T[lk["parent"]] @ A) if lk["parent"] else np.eye(4)
        d.qpos[:] = 0
        d.qpos[3] = 1
        for lk in links:
            if lk["joint"]:
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, lk["joint"])
                if j >= 0:
                    d.qpos[m.jnt_qposadr[j]] = q.get(lk["joint"], 0.0)
        mujoco.mj_kinematics(m, d)
        root = names.get(links[0]["name"])
        if root is None:
            break
        Tr = np.eye(4)
        Tr[:3, :3], Tr[:3, 3] = d.xmat[root].reshape(3, 3), d.xpos[root]
        for n, b in names.items():
            if n not in T:
                continue
            Tm = np.linalg.inv(Tr) @ np.block([[d.xmat[b].reshape(3, 3), d.xpos[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            if np.linalg.norm(Tm[:3, 3] - T[n][:3, 3]) * 1000 > 0.01:
                bad(n, f"at a test pose the MJCF puts it {np.linalg.norm(Tm[:3, 3] - T[n][:3, 3]) * 1000:.3f} mm from the CAD")
                break
    res.summary = {"bodies": len(names), "collision_geoms": int(sum(1 for g in range(m.ngeom) if m.geom_contype[g])),
                   "poses": len(poses)}
    return res
