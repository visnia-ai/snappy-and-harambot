"""Bring the Onshape design into the MuJoCo model through onshape-to-robot.

    uv run --group cad onshape-to-robot onshape     # Onshape assembly -> onshape/robot.xml + onshape/meshes/*.stl
    uv run python -m mico.model_builder             # rebuild mico/assets/mico.xml from that export

What comes from Onshape (the single source of truth for the design):
  - every visual mesh (one STL per part, merged here per link and colour),
  - every joint anchor and axis (assembly mates named dof_<joint name>),
  - every link's mass, centre of mass and inertia (part materials set by the FeatureScript).
What stays in model_builder.py (simulation-only): servo classes/actuators, joint ranges and sign
convention, simple collision shapes, IMU site/sensors, keyframes.

The export must be made with the assembly in its zero pose ("Standing", all mates at 0): the
design pose is the model's zero pose. `CadModel` checks that and refuses anything else.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

EXPORT_XML = Path(__file__).resolve().parent.parent / "onshape" / "robot.xml"

M = 1000.0  # m -> mm


@dataclass
class CadLink:
    joint: str | None  # parent joint name (None = root link)
    mass: float = 0.0  # kg
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))  # mm, world (design pose)
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # kg mm^2 about com, world axes
    meshes: list[tuple[np.ndarray, tuple]] = field(default_factory=list)  # (triangles mm world (n,3,3), rgba)


def read_stl(path: Path) -> np.ndarray:
    """Triangles (n, 3, 3) from a binary or ASCII STL."""
    raw = path.read_bytes()
    if len(raw) >= 84:
        n = struct.unpack_from("<I", raw, 80)[0]
        if 84 + 50 * n == len(raw):
            rec = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
            return rec["v"].astype(float)
    verts = [list(map(float, line.split()[1:4])) for line in raw.decode(errors="ignore").splitlines() if line.strip().startswith("vertex")]
    return np.array(verts, float).reshape(-1, 3, 3)


def write_if_changed(path: Path, data: bytes) -> bool:
    """Write data to path unless it already holds exactly it (an unchanged model keeps its files and their times,
    so Studio doesn't reload and nothing is missing while another process loads it). True if it wrote."""
    if path.exists() and path.read_bytes() == data:
        return False
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return True


def write_stl(path: Path, tris: np.ndarray) -> None:
    tris = np.asarray(tris, np.float32)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = nrm, tris
    write_if_changed(path, b"mico onshape export".ljust(80, b" ") + struct.pack("<I", len(tris)) + rec.tobytes())


def _T(pos, quat) -> np.ndarray:
    T = np.eye(4)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    T[:3, :3], T[:3, 3] = R.reshape(3, 3), pos
    return T


class CadModel:
    """The onshape-to-robot export, expressed in the design (zero) pose in world millimetres."""

    def __init__(self, xml_path: Path = EXPORT_XML):
        self.path = Path(xml_path)
        spec = mujoco.MjSpec.from_file(str(self.path))
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)

        self.joints: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # name -> (anchor mm, unit axis)
        for j in range(model.njnt):
            if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                self.joints[model.joint(j).name] = (data.xanchor[j] * M, data.xaxis[j].copy())

        self.relations = {}  # joint -> (master, ratio) from the assembly gear relations
        for e in spec.equalities:
            if e.type == mujoco.mjtEq.mjEQ_JOINT:
                self.relations[e.name1] = (e.name2, float(e.data[1]))

        materials = {m.name: tuple(m.rgba) for m in spec.materials}
        mesh_files = {m.name: self.path.parent / spec.meshdir / m.file for m in spec.meshes}

        self.links: dict[str | None, CadLink] = {}
        worst_mm, worst_rot = 0.0, 0.0
        for b in spec.bodies:
            if b.name == "world":
                continue
            bid = model.body(b.name).id
            jnt = model.body_jntadr[bid]
            jname = None if jnt < 0 or model.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE else model.joint(jnt).name
            link = self.links.setdefault(jname, CadLink(jname))
            T_wb = np.eye(4)
            T_wb[:3, :3], T_wb[:3, 3] = data.xmat[bid].reshape(3, 3), data.xpos[bid]
            # inertial
            Ri = data.ximat[bid].reshape(3, 3)
            link.mass = float(model.body_mass[bid])
            link.com = data.xipos[bid] * M
            link.inertia = Ri @ np.diag(model.body_inertia[bid]) @ Ri.T * M * M
            # visual meshes (the STL files are in Onshape part-studio coordinates)
            for g in b.geoms:
                if g.type != mujoco.mjtGeom.mjGEOM_MESH or g.contype != 0 or g.conaffinity != 0:
                    continue
                T = T_wb @ _T(g.pos, g.quat)
                worst_mm = max(worst_mm, np.abs(T[:3, 3]).max() * M)
                worst_rot = max(worst_rot, np.abs(T[:3, :3] - np.eye(3)).max())
                tris = read_stl(mesh_files[g.meshname])
                if np.abs(tris).max() < 2.0:  # metres -> mm
                    tris = tris * M
                tris = tris @ T[:3, :3].T + T[:3, 3] * M
                rgba = materials.get(g.material, tuple(g.rgba))
                link.meshes.append((tris, tuple(round(c, 4) for c in rgba)))
        if worst_mm > 0.5 or worst_rot > 1e-3:
            raise RuntimeError(
                f"{self.path}: the assembly was not exported in its zero pose (parts are up to {worst_mm:.1f} mm / "
                f"{np.degrees(worst_rot):.1f} deg away from their part-studio position). "
                "Set every mate to 0 (named position 'Standing') and re-export."
            )
        missing = {"neck_yaw"} - set(self.joints)
        if missing:
            raise RuntimeError(f"{self.path}: joints {missing} not found - are the mates named dof_<joint>?")
        self.report: list[str] = []

    # -- used by model_builder ----------------------------------------------------------------------

    def joint_frame(self, name: str, origin: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """CAD anchor and axis of a joint (axis sign follows the builder's servo convention)."""
        if name not in self.joints:
            self.report.append(f"  {name:22s} not in the CAD export, builder frame kept")
            return origin, axis
        anchor, cad_axis = self.joints[name]
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        if np.dot(cad_axis, a) < 0:
            cad_axis = -cad_axis
        d = np.linalg.norm(anchor - origin)
        ang = np.degrees(np.arccos(np.clip(np.dot(cad_axis, a), -1, 1)))
        flag = "  <-- differs" if d > 0.5 or ang > 0.5 else ""
        self.report.append(f"  {name:22s} anchor diff {d:6.2f} mm   axis diff {ang:5.2f} deg{flag}")
        return anchor, cad_axis

    def link_for(self, joint: str | None) -> CadLink | None:
        return self.links.get(joint)

    def write_meshes(self, link: CadLink, extra: list[CadLink], out_dir: Path, prefix: str) -> list[tuple[str, Path, tuple]]:
        """Merge a link's parts per colour into STL files; returns (mesh name, file, rgba)."""
        by_colour: dict[tuple, list[np.ndarray]] = {}
        for lk in [link, *extra]:
            for tris, rgba in lk.meshes:
                by_colour.setdefault(rgba, []).append(tris)
        out = []
        for k, (rgba, parts) in enumerate(sorted(by_colour.items())):
            name = f"{prefix}_{k}"
            path = out_dir / f"{name}.stl"
            write_stl(path, np.concatenate(parts) / M)  # metres, world frame
            out.append((name, path, rgba))
        return out
