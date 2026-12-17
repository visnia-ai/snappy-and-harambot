"""Bring a supported Harambot from its measured limp pose to walk_ready.

Run from the Harambot workstation. The default checks the live pose with
torque off. Use --move with the torso supported and both feet clear.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import mujoco as mj
import numpy as np

HARDWARE = Path(__file__).resolve().parent
MICO = HARDWARE.parent / "mico-mujoco"
SCENE = MICO / "mico" / "assets" / "scene.xml"
CONTACT_TOLERANCE = .00055  # m, tolerance of the exported collision shapes
POSE_MOVED = 75


def branch(name):
    if name in ("head", "neck_1", "neck_2"):
        return "head"
    if name == "torso":
        return "torso"
    if name.startswith(("left_", "right_")):
        limb = "arm" if any(part in name for part in ("shoulder", "upper_arm", "forearm")) else "leg"
        return name.split("_")[0] + "_" + limb
    return None


class Clearance:
    """Check internal clearance of a supported pose, excluding floor contact."""

    def __init__(self, model, joints):
        self.model, self.data = model, mj.MjData(model)
        self.base = model.key("walk_ready").qpos.copy()
        self.qpos = [model.joint(joint["name"]).qposadr[0] for joint in joints]
        self.bodies = [model.body(i).name for i in model.geom_bodyid]
        geom = [int(i) for i in np.flatnonzero(model.geom_group == 2)
                if branch(self.bodies[i])]
        pairs = []
        for n, i in enumerate(geom):
            left = self.bodies[i]
            for j in geom[n + 1:]:
                right = self.bodies[j]
                if branch(left) == branch(right):
                    continue
                attached = right if left == "torso" else left
                if "torso" in (left, right) and (attached == "neck_1" or "hip" in attached or "shoulder" in attached):
                    continue
                pairs.append((i, j))
        self.left, self.right = map(np.asarray, zip(*pairs))
        self.radius = model.geom_rbound[self.left] + model.geom_rbound[self.right]

    def gaps(self, q):
        m, d = self.model, self.data
        d.qpos[:] = self.base
        d.qpos[self.qpos] = q
        mj.mj_kinematics(m, d)
        centers = d.geom_xpos[self.left] - d.geom_xpos[self.right]
        nearby = np.flatnonzero(np.linalg.norm(centers, axis=1) - self.radius < .02)
        gaps = {}
        for k in nearby:
            i, j = int(self.left[k]), int(self.right[k])
            pair = ("mesh", *sorted((self.bodies[i], self.bodies[j])))
            gap = mj.mj_geomDistance(m, d, i, j, .02, None)
            gaps[pair] = min(gaps.get(pair, .02), gap)
        mj.mj_collision(m, d)
        for contact in d.contact[:d.ncon]:
            names = self.bodies[contact.geom1], self.bodies[contact.geom2]
            if "world" not in names and contact.dist < 0:
                pair = ("contact", *sorted(names))
                gaps[pair] = min(gaps.get(pair, 0.), float(contact.dist))
        return gaps

    def check(self, path, initial):
        # Existing contact at the measured limp position can be relieved. Never
        # move any pair deeper into contact or introduce a new significant one.
        for a, b in pairwise(path):
            count = max(2, int(np.ceil(np.rad2deg(np.abs(a - b)).max())) + 1)
            for q in np.linspace(a, b, count):
                gaps = self.gaps(q)
                if any(value < min(0., initial.get(pair, 0.)) - CONTACT_TOLERANCE
                       for pair, value in gaps.items()):
                    return False
        return min(gaps.values(), default=.02) >= -CONTACT_TOLERANCE


def candidates(start, target, names, *, studio=False):
    yield "direct", [start, target]
    index = {name: i for i, name in enumerate(names)}
    head = [index[name] for name in ("neck_yaw", "neck_pitch", "neck_roll")]
    yaw, pitch, roll = head
    if studio and abs(start[pitch] - target[pitch]) > np.deg2rad(30.):
        # A deeply folded head can clear the chest by rolling before lifting.
        # Begin moving the arm away during that turn, then lift the head and unfold the body together.
        for arm, arm_sign in (("left", 1.), ("right", -1.)):
            shoulder = index[f"{arm}_shoulder_roll"]
            outside = np.deg2rad(20. * arm_sign)
            for side in (-1., 1.):
                first = start.copy()
                first[yaw], first[roll] = target[yaw], target[roll] + np.deg2rad(15. * side)
                first[shoulder] += .4 * (outside - start[shoulder])
                lift = target.copy()
                lift[head] = first[head]
                lift[pitch] = target[pitch] + .48 * (start[pitch] - target[pitch])
                lift[shoulder] = outside
                yield "clear the head and arm", [start, first, lift, target]
    centered = start.copy()
    centered[head] = target[head]
    yield "head first", [start, centered, target]
    for preferred in ("right", "left"):
        arms = start.copy()
        pitch, roll = (index[f"{preferred}_shoulder_{axis}"] for axis in ("pitch", "roll"))
        sign = -1. if preferred == "right" else 1.
        # An inverted shoulder can turn back while the upper arm is out to the side.
        sideways = abs(np.rad2deg(start[pitch])) > 90 or abs(np.rad2deg(start[roll])) > 90
        arms[roll] = np.deg2rad(sign * (105. if sideways else 20.))
        separated = arms.copy()
        for name in ("left_hip_yaw", "left_hip_roll", "right_hip_yaw", "right_hip_roll"):
            separated[index[name]] = target[index[name]]
        separated[head] = start[head] + .45 * (target[head] - start[head])
        body = target.copy()
        body[roll] = arms[roll]
        yield f"clear the {preferred} arm", [start, separated, body, target]
        yield f"clear the {preferred} arm first", [start, arms, separated, body, target]


def plan_pose(snapshot, model, *, studio=False):
    joints = snapshot["joints"]
    names = [j["name"] for j in joints]
    start = np.asarray(snapshot["q"], dtype=float)
    target = np.array([j["default"] for j in joints])
    lo, hi = (np.array([j[key] for j in joints]) for key in ("lo", "hi"))
    if start.shape != target.shape or not np.isfinite(start).all():
        raise ValueError("Invalid starting joint readings")
    if not np.all((target >= lo) & (target <= hi)):
        raise ValueError("Standing targets lie outside the installed joint limits")
    clearance = Clearance(model, joints)
    reference = clearance.gaps(start)
    lower, upper = np.minimum(start, lo), np.maximum(start, hi)
    for label, points in candidates(start, target, names, studio=studio):
        path = np.asarray(points)
        if not np.all((path >= lower - 1e-9) & (path <= upper + 1e-9)):
            continue
        if (np.any(np.diff(np.minimum(path, lo), axis=0) < -1e-9)
                or np.any(np.diff(np.maximum(path, hi), axis=0) > 1e-9)):
            continue
        if clearance.check(path, reference):
            return label, path
    raise RuntimeError("No checked return path from this pose. Keep torque off and reposition the supported robot")


def clearance_model():
    # Match the policy export in an isolated process when invoked by Studio.
    sys.path.insert(0, str(MICO))
    from mico.env import collision_options, model_hash

    model = mj.MjModel.from_xml_path(str(SCENE))
    collision_options(model)
    return model, model_hash(model)


def checked_path(snapshot, model, identity, *, studio=False):
    if identity != snapshot["model"]:
        raise RuntimeError("The workstation geometry differs from Harambot's installed model")
    return plan_pose(snapshot, model, studio=studio)


def worker(mode, plan=None):
    source = (HARDWARE / "pose_setup_pi.py").read_text()
    arguments = ["../.venv/bin/python", "-c", source, mode]
    if plan is not None:
        arguments.append(json.dumps(plan, separators=(",", ":")))
    return 'cd "$HOME/harambot/hardware" && exec ' + shlex.join(arguments)


def read_robot(ssh):
    result = subprocess.run([*ssh, worker("snapshot")], capture_output=True, text=True, timeout=18)
    report = next((json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")), None)
    if result.returncode or report is None or report.get("phase") != "snapshot":
        details = report.get("reason") if report else result.stderr.strip()
        raise RuntimeError(details or "Could not read Harambot's position")
    return report


def run_positioning(ssh, plan):
    say = shutil.which("say")
    cues = {
        "release_countdown": "Get ready to release on go.",
        "floor_interval_begin": "Go.",
        "floor_interval_end": "Support now.",
        "support_now": "Support now. Torque off in five seconds.",
        "torque_off_unverified": "Cut bench power.",
    }
    command = [ssh[0], "-tt", *ssh[1:], worker("move", plan)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if not say or not line.startswith("{"):
                continue
            try:
                phase = json.loads(line).get("phase")
            except ValueError:
                continue
            if phase in cues:
                subprocess.Popen([say, cues[phase]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="harambot@harambot.local",
                        help="SSH destination for the Pi. A current IP can be used with the known host key")
    parser.add_argument("--move", action="store_true", help="enable the supervised move, then hold for up to a minute")
    parser.add_argument("--stand", action="store_true",
                        help="with --move, wait for b after positioning before the four-second stand")
    parser.add_argument("--plan-stdin", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.plan_stdin:
        _, path = checked_path(json.load(sys.stdin), *clearance_model(), studio=True)
        print(json.dumps({"path": path.tolist()}))
        return 0
    if args.host.startswith("-") or any(c.isspace() for c in args.host):
        parser.error("Give a valid SSH destination")
    if args.move and not sys.stdin.isatty():
        parser.error("Run --move from an interactive terminal")
    if args.stand and not args.move:
        parser.error("--stand requires --move")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "HostKeyAlias=harambot.local", "-o", "ConnectTimeout=4",
           "-o", "ServerAliveInterval=1", "-o", "ServerAliveCountMax=2", args.host]

    model, identity = clearance_model()
    if args.move:
        input("Support the torso with both feet clear and hands away from the joints. Press Enter when ready. ")
    for _ in range(3 if args.move else 1):
        snapshot = read_robot(ssh)
        label, path = checked_path(snapshot, model, identity)
        print(f"Checked the {label} return from {snapshot['torque_off']} torque-off joints.", flush=True)
        if not args.move:
            return 0
        plan = {key: snapshot[key] for key in ("boot", "signature")}
        plan["path"] = path.tolist()
        plan["stand"] = args.stand
        print("Torque will come on after the final pose check. Press x or Ctrl-C to release.", flush=True)
        status = run_positioning(ssh, plan)
        if status != POSE_MOVED:
            return status
        print("The robot moved before arming. Taking a fresh reading.", flush=True)
    raise RuntimeError("The starting pose kept changing. Steady the supported torso and retry")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        sys.exit(str(exc))
