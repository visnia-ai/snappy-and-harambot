"""A design without training in Robot Studio: its MuJoCo model and CAD parts for the Assembly view, nothing to train.
The adapter a robot.toml names with `adapter = "design"`:

    id = "my-design"
    name = "My design (reference)"
    [studio]
    adapter = "design"
    mjcf = "model/my_design.xml"                   # the design's generated MJCF (relative to the robot's folder)
    parts = "out/studio"                           # .venv/bin/python -m tools.export_parts robots/<name> (optional)
    home = { file = "out/tree.json", key = "home" }   # the design's standing pose as a "home" keyframe (optional;
                                                   # or an inline table of joint angles, as in a gym manifest)
    joint_groups = { legs = ["?[MR]_J[012]_joint"] }

The Checks and Build views need no adapter at all; this one adds the 3D model. A robot that trains uses robogym's
adapter (or its own) instead.
"""

from __future__ import annotations

import fnmatch
import json
import tomllib
from functools import cached_property
from pathlib import Path

from studio.robot import Robot

FRAME_AXES = {"+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0), "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0)}


class DesignRobot(Robot):
    tasks = []
    targets = []

    def __init__(self, toml_path: Path):
        cfg = tomllib.loads(Path(toml_path).read_text())
        here = Path(toml_path).resolve().parent
        st = cfg.get("studio", {})
        self.id = cfg.get("id") or here.name
        self.name = cfg.get("name") or self.id
        if not st.get("mjcf"):
            raise ValueError(f"{toml_path}: no model yet ([studio] mjcf names none): a concept, shown by its "
                             "electronics, documents and checks")
        self.scene_xml = (here / st["mjcf"]).resolve()
        if not self.scene_xml.exists():
            shown = self.scene_xml.relative_to(here) if self.scene_xml.is_relative_to(here) else self.scene_xml
            raise FileNotFoundError(f"{shown} is not built yet: build the design (its README says how)")
        self.root = here
        self.model_dir = self.scene_xml.parent
        if st.get("parts"):
            parts = here / st["parts"]
            self.parts_json, self.parts_bin = parts / "parts.json", parts / "parts.bin"
            self.cad_export = parts / st.get("cad_export", "cad_export.json")
        self._home = st.get("home")
        self._here = here
        if self._home:
            self.default_keyframe = "home"
        self.forward_axis = FRAME_AXES.get(cfg.get("frame", {}).get("forward", "+x"), (1.0, 0.0, 0.0))
        self._group_patterns = st.get("joint_groups", {})

    @cached_property
    def joint_groups(self) -> dict[str, list[str]]:
        import mujoco

        if not self._group_patterns:
            return {}
        m = mujoco.MjModel.from_xml_path(str(self.scene_xml))
        joints = [m.joint(j).name for j in range(m.njnt)]
        return {g: [j for j in joints if any(fnmatch.fnmatch(j, p) for p in pats)]
                for g, pats in self._group_patterns.items()}

    def home_pose(self) -> dict[str, float]:
        """Joint angles of the design's standing pose: [studio] home, inline or {file, key} into a JSON file."""
        h = self._home
        if not h:
            return {}
        if isinstance(h, dict) and "file" in h:
            data = json.loads((self._here / h["file"]).read_text())
            for part in str(h.get("key", "")).split("."):
                if part:
                    data = data[part]
            return {k: float(v) for k, v in data.items()}
        return {k: float(v) for k, v in dict(h).items()}

    def load_model(self):
        """The design's MJCF, with its standing pose as a "home" keyframe when robot.toml names one."""
        import mujoco

        spec = mujoco.MjSpec.from_file(str(self.scene_xml))
        model = spec.compile()
        pose = self.home_pose() if self._home else {}
        if pose:
            q = model.qpos0.copy()
            one_dof = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
            for j in range(model.njnt):
                name = model.joint(j).name
                if name in pose and int(model.jnt_type[j]) in one_dof:
                    q[model.jnt_qposadr[j]] = pose[name]
            spec.add_key(name="home", qpos=q)
            model = spec.compile()
        return model

    def make_env(self, task, seconds, randomize, command):
        raise NotImplementedError(f"{self.name} has no training environment (adapter 'design')")
