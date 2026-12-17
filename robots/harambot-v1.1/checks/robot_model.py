"""The robot as the checkers see it: parts with a category, links, and joints with their MuJoCo ranges.

    robot = load()            # builds mico_robot.MicoRobot headless (no document)
"""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MONKEY = os.path.dirname(HERE)
MJCF = os.path.join(MONKEY, "mico-mujoco", "mico", "assets", "mico.xml")
sys.path.insert(0, MONKEY)

# FreeCAD joint (mate name stem) -> MuJoCo joint
JOINTS = {
    "J14": "left_hip_yaw", "J24": "right_hip_yaw",
    "J10": "left_hip_roll", "J11": "left_hip_pitch", "J12": "left_knee", "J13": "left_ankle",
    "J20": "right_hip_roll", "J21": "right_hip_pitch", "J22": "right_knee", "J23": "right_ankle",
    "J30": "left_shoulder_pitch", "J31": "left_shoulder_roll", "J32": "left_elbow",
    "J40": "right_shoulder_pitch", "J41": "right_shoulder_roll", "J42": "right_elbow",
    "J50": "neck_yaw", "J51": "neck_pitch", "J52": "neck_roll",
}
# FreeCAD link (App::Part group) -> MuJoCo body
LINKS = {
    "Torso": "torso", "Neck 1": "neck_1", "Neck 2": "neck_2", "Head": "head",
}
for _s, _side in (("L", "left"), ("R", "right")):
    LINKS.update({f"Hip yaw {_s}": f"{_side}_hip_yaw", f"Hip yoke {_s}": f"{_side}_hip_yoke", f"Thigh {_s}": f"{_side}_thigh", f"Shin {_s}": f"{_side}_shin",
                  f"Foot {_s}": f"{_side}_foot", f"Shoulder {_s}": f"{_side}_shoulder",
                  f"Upper arm {_s}": f"{_side}_upper_arm", f"Forearm {_s}": f"{_side}_forearm"})

# Part categories (the same lists as mico_robot): bought parts and graphics are checked for fit only.
import mico_robot as _mr  # noqa: E402

BOUGHT, GRAPHIC = _mr.BOUGHT_PREFIXES, _mr.GRAPHIC_PREFIXES


def category(name):
    if name.startswith(GRAPHIC):
        return "graphic"
    if name.startswith(BOUGHT):
        return "bought"
    return "printed"


class Part_:
    def __init__(self, p):
        self.name = p["name"]
        self.group = p["group"]
        self.shape = p["body"].shape
        self.cat = category(self.name)
        self.meta = p.get("meta", {})
        self.multi = p.get("multi", False)  # an imported multi-solid compound: may have several solids
        self.inlay = self.meta.get("inlay", (None, None, 0))[2]  # its last solids: a multi-material inlay (spots)

    def __repr__(self):
        return f"<{self.cat} {self.name!r} in {self.group}>"


class Joint_:
    def __init__(self, name, anchor, axis_servo, servo_group, horn_group):
        self.name = name  # FreeCAD name, e.g. "J12"
        self.mj = JOINTS.get(name)
        self.anchor = np.asarray(anchor, float)
        self.axis_servo = np.asarray(axis_servo, float)  # horn axis (case -> horn positive rotation)
        self.servo_group, self.horn_group = servo_group, horn_group
        self.range = None
        self.mj_axis = None


class Robot:
    def __init__(self, mico):
        self.mico = mico
        self.parts = [Part_(p) for p in mico.parts if not p["body"].deleted]
        owner_group = {}
        for p in mico.parts:
            owner_group[id(p["body"])] = p["group"]
        mates = {}
        for m in mico.mates:
            mates[m["name"]] = (m["matrix"], owner_group.get(id(m["owner"])))
        self.joints = []
        for name, (mat, grp) in mates.items():
            if name.endswith(" servo"):
                stem = name[:-len(" servo")]
                other = mates[stem + " horn"]
                anchor = (mat.A[3], mat.A[7], mat.A[11])
                z = (mat.A[2], mat.A[6], mat.A[10])
                self.joints.append(Joint_(stem, anchor, z, grp, other[1]))
        # Recorded reasons for holes that hold no fastener: {"part", "tool" (the cutting solid), "reason"}.
        names = {id(p["body"]): p["name"] for p in mico.parts}
        self.reasons = [{"part": names.get(id(r["body"])), "tool": r["tool"], "reason": r["reason"]}
                        for r in getattr(mico, "reasons", [])]
        self.bonds = [(names.get(id(a)), names.get(id(b)), how) for a, b, how in getattr(mico, "bonds", [])]
        self.left_sharp = getattr(mico, "left_sharp", {})
        self.links = sorted({p.group for p in self.parts})
        self.clearance_pairs = _mr.clearance_pairs()  # links the clearance policy keeps apart (motion check)
        self._tree()
        self._mj_ranges()

    def _tree(self):
        """Parent/child links from the torso outward; child side = the side away from the torso."""
        adj = {}
        for j in self.joints:
            adj.setdefault(j.servo_group, []).append((j, j.horn_group))
            adj.setdefault(j.horn_group, []).append((j, j.servo_group))
        self.parent = {"Torso": None}
        self.child_of_joint = {}
        order = ["Torso"]
        while order:
            g = order.pop(0)
            for j, other in adj.get(g, []):
                if other in self.parent:
                    continue
                self.parent[other] = (g, j)
                self.child_of_joint[j.name] = other
                order.append(other)

    def subtree(self, link):
        out = [link]
        for g, pj in self.parent.items():
            if pj is not None and pj[0] == link:
                out += self.subtree(g)
        return out

    def _mj_ranges(self):
        """Joint limits from mico_robot.JOINT_LIMITS; axis in the same convention (+ turns the horn positively
        relative to the case: the child turns about the horn axis, or about its reverse when the case is on it)."""
        for j in self.joints:
            if j.mj in _mr.JOINT_LIMITS:
                child = self.child_of_joint[j.name]
                j.mj_axis = j.axis_servo if child == j.horn_group else -j.axis_servo
                j.range = tuple(_mr.JOINT_LIMITS[j.mj])

    def part(self, name):
        return next(p for p in self.parts if p.name == name)

    def printed(self):
        return [p for p in self.parts if p.cat == "printed"]


def load(clash=False):
    import mico_robot

    mico = mico_robot.build()
    mico_robot.delete_parts(mico, mico_robot.PART_STUDIO_DELETED)
    return Robot(mico)
