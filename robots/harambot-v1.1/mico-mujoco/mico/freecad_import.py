"""Bring the CAD design (mico_robot.py; the file names still say "freecad", its first kernel) into the MuJoCo model: the simulation is a 1:1 replica of it.

    (cd .. && uv run python export_mujoco.py)   # the CAD (mico_robot.py) -> cad/freecad_export.json + cad/meshes/*.stl
    uv run python -m mico.model_builder       # rebuild mico/assets/mico.xml from that export

What comes from the CAD: every visual mesh (one per link and colour), every link's mass, centre of mass and
inertia (summed from the parts' solids and materials), every joint anchor, axis and limit, and the boxes the
simple collision shapes are made from, the torso's collision envelope, and the IMU's nominal chip position
and PCB mounting rotation. What stays in model_builder.py (simulation-only): servo classes / actuators,
collision primitive types and the head sphere, torso-aligned IMU outputs and sensor types, keyframes.

Same interface as onshape_import.CadModel, so model_builder uses either.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mico.onshape_import import CadLink, CadModel, read_stl

CAD_DIR = Path(__file__).resolve().parent.parent / "cad"
EXPORT_JSON = CAD_DIR / "freecad_export.json"


class FreeCadModel(CadModel):
    """The FreeCAD export, in the design (zero) pose in world millimetres, keyed by joint like CadModel."""

    def __init__(self, path: Path = EXPORT_JSON):  # noqa: D107 - CadModel.__init__ reads an MJCF; not used here
        self.path = Path(path)
        data = json.loads(self.path.read_text())
        self.data = data
        self.joints = {name: (np.array(j["anchor"], float), np.array(j["axis"], float) / np.linalg.norm(j["axis"]))
                       for name, j in data["joints"].items()}
        self.ranges = {name: tuple(j["range"]) for name, j in data["joints"].items()}
        self.relations = {}
        self.collisions = {k: np.array(v, float) for k, v in data["collisions"].items()}
        self.clearance = data.get("clearance")  # the clearance policy's guard boxes and link pairs (mico_robot.CLEARANCE_LIMBS)
        joint_of_body = {j["child"]: name for name, j in data["joints"].items()}
        self.links: dict[str | None, CadLink] = {}
        for body, ld in data["links"].items():
            jname = joint_of_body.get(body)  # None for the torso (root)
            link = CadLink(jname, ld["mass"], np.array(ld["com"], float), np.array(ld["inertia"], float))
            for m in ld["meshes"]:
                link.meshes.append((read_stl(self.path.parent / "meshes" / m["file"]), tuple(m["rgba"])))
            self.links[jname] = link
        self.body_of_joint = {j: b for b, j in joint_of_body.items()}
        self.report: list[str] = []

    def joint_range(self, name: str, default):
        if name not in self.ranges:
            self.report.append(f"  {name:22s} no CAD limits, builder range kept")
            return default
        return self.ranges[name]

    def collision_box(self, name: str):
        """(x1, x2, y1, y2, z1, z2) in mm of a collision shape's CAD parts, or None."""
        b = self.collisions.get(name)
        return None if b is None else tuple(b)
