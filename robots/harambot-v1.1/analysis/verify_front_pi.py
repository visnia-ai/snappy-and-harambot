"""Focused measurements for the front Pi on shell posts and the camera on nose posts (2026-11-04); no design checks.

Measures the actual solids: validity, resting overlaps, fixings, screw heads inside the shell, clearance to the neck
over its yaw x roll range, the CSI ribbon, the camera in the nose, and the drivers' approach to every screw into the
shell: a straight 25 mm in front of each head (in the order the head is assembled), and whether the screw's axis
leaves the head through the neck opening (a straight driver from outside) or needs a flexible one.

    .venv/bin/python analysis/verify_front_pi.py [--quick]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr  # noqa: E402

sys.path.append(str(BASE.parents[1] / ".venv/lib/python3.12/site-packages"))
import fcl  # noqa: E402

OUT = BASE / "out_front_pi"
CARRIER = "Pi and bonnet carrier"
PI = "Compute board Raspberry Pi 3 Model A+"
BONNET = "Compute bonnet Adafruit Perma-Proto Bonnet Mini (on the Pi's header)"
CABLE = "Cable CSI ribbon (15-pin, %g mm)" % mr.CSI_LENGTH
TARGETS = (CARRIER, PI, BONNET, mr.CAMERA_NAME, CABLE, "Head frame")
LABELS = ("Pi lower ", "bonnet ", "Pi carrier ", "nose camera ", "head frame ")
SHELL_SCREWS = ("Pi carrier low L 1", "Pi carrier low R 1", "Pi carrier 1", "Pi carrier 2", "nose camera 1", "nose camera 2", "nose camera 3",
                "nose camera 4", "head frame 1", "head frame 2", "head frame 3")


def rotation(axis, angle):
    u = np.asarray(axis, float)
    skew = np.array(((0, -u[2], u[1]), (u[2], 0, -u[0]), (-u[1], u[0], 0)))
    return math.cos(angle) * np.eye(3) + (1 - math.cos(angle)) * np.outer(u, u) + math.sin(angle) * skew


def overlap(a, b):
    aa, bb = [(s, s.BoundBox) for s in a.Solids], [(s, s.BoundBox) for s in b.Solids]
    return sum(x.common(y).Volume for x, bx in aa for y, by in bb if bx.intersect(by))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted and p["name"] not in mr.PART_STUDIO_DELETED}
    shapes = {n: p["body"].shape for n, p in parts.items()}
    hc = np.array((0, -12, mr.HEAD_Z + mr.HIP_YAW_LIFT))
    report = {"build_key": mr.build_key(), "failures": []}

    def fail(*what):
        report["failures"].append([str(w) for w in what])
        print("FAIL", what, flush=True)

    for name in (CARRIER, "Head frame", "Head shell", "Nose camera surround (black PLA)", CABLE):
        s = shapes[name]
        if not s.isValid() or len(s.Solids) != 1 or s.Volume <= 0:
            fail("invalid solid", name)

    objects = {}

    def obj(name, shape=None):
        if name not in objects:
            vv, ff = (shape or shapes[name]).tessellate(.25)
            model = fcl.BVHModel()
            model.beginModel(len(ff), len(vv))
            model.addSubModel(np.array([tuple(q) for q in vv]) - hc, np.array(ff, dtype=np.int32))
            model.endModel()
            objects[name] = fcl.CollisionObject(model)
        return objects[name]

    pi_socket = mr.mk_box(42.9, 46.9, 0.0, 23.8, mr.PI_T, mr.PI_T + 6.0)
    mr.transform(pi_socket, robot.front_pi_mount)
    cam_socket = mr.mk_box(16.8, 24.5, 0.5, 24.5, 0, 2.8)
    mr.transform(cam_socket, robot.camera_mount)
    cable_free = shapes[CABLE].cut(pi_socket.shape).cut(cam_socket.shape)

    # 1. Resting fit against every part (inserts in their hosts excepted).
    pairs = []
    for name in TARGETS + ("Head shell",):
        for other, p in parts.items():
            if name == other or (other in TARGETS and TARGETS.index(other) < (TARGETS.index(name) if name in TARGETS else 99)):
                continue
            if name == "Head shell" and (other in TARGETS or p["group"] != "Head" or other.startswith("Insert ")):
                continue
            if name == "Head shell" and other.startswith("Eye "):
                continue  # the eyes' crush ribs bite the shell by design: measured below
            if other.startswith("Insert ") and p["meta"].get("host") == name:
                continue
            if not shapes[name].BoundBox.intersect(shapes[other].BoundBox):
                continue
            if fcl.distance(obj(name), obj(other), fcl.DistanceRequest(), fcl.DistanceResult()) > .1:
                continue
            a = cable_free if name == CABLE else shapes[name]
            b = cable_free if other == CABLE else shapes[other]
            vol = overlap(a, b)
            if vol > 1e-3:
                fail("resting overlap", name, other, round(vol, 4))
            pairs.append((name, other, float(vol)))
    report["resting_pairs_checked"] = len(pairs)
    print("resting pairs checked:", len(pairs), flush=True)

    # 2. Fixings.
    fixings = []
    for name, p in parts.items():
        if not name.startswith("Insert ") or not any(name[len("Insert "):].startswith(t) for t in LABELS):
            continue
        label = name[len("Insert "):name.index(" (")]
        screw = parts[next(n for n in parts if n.startswith("Screw %s (DIN 84 M2x" % label))]
        length = float(screw["name"].rsplit("x", 1)[1].rstrip(")"))
        meta = p["meta"]
        u = np.array(meta["u"])
        grip = np.dot(np.array(meta["top_at"]) - screw["meta"]["head_at"], u)
        depth = length - grip
        engagement, room = min(meta["insert_len"], depth), meta["pilot_depth"] - depth
        if engagement < 3.0 or room < .35:
            fail("fixing depth", label, round(engagement, 2), round(room, 2))
        host = shapes[meta["host"]]
        if overlap(shapes[screw["name"]], host) > 1e-3:
            fail("screw in printed material", label)
        fixings.append(dict(label=label, host=meta["host"], engagement_mm=round(float(engagement), 2),
                            tip_room_mm=round(float(room), 2)))
    report["fixings"] = fixings
    print("fixings:", [(f["label"], f["engagement_mm"]) for f in fixings], flush=True)

    # 3. Shell posts: none pokes out of the shell or into the eyes.
    # Eyes: each a separate print pressed in from outside along its axis. Only its crush ribs may bite the shell;
    # it must clear everything else inside, and slide out along its axis with nothing but the ribs touching.
    report["eyes"] = {}
    for side in ("L", "R"):
        eye = shapes["Eye " + side]
        axis = np.array(parts["Eye " + side]["meta"]["axis"])
        bite = overlap(eye, shapes["Head shell"])
        others = {n: overlap(eye, shapes[n]) for n, p in parts.items() if p["group"] == "Head" and n != "Head shell"
                  and not n.startswith("Eye ") and eye.BoundBox.intersect(shapes[n].BoundBox)}
        others = {n: v for n, v in others.items() if v > 1e-3}
        for n, v in others.items():
            fail("eye overlaps", side, n, round(v, 3))
        clear = min(fcl.distance(obj("Eye " + side), obj(n), fcl.DistanceRequest(), fcl.DistanceResult())
                    for n in (PI, BONNET, CARRIER, CABLE, mr.CAMERA_NAME))  # (meshes: exact queries on the eyes' splines report 0)
        path = []
        for t in (0.5, 1.0, 1.6, 3.0, 6.0):
            moved = eye.copy(); moved.translate(mr.v(*(axis * t)))
            path.append((t, round(overlap(moved, shapes["Head shell"]), 3)))
        report["eyes"][side] = dict(rib_bite_mm3=round(bite, 3), clearance_to_electronics_mm=round(clear, 2),
                                    pull_out_overlap_mm3=path, volume_mm3=round(float(eye.Volume), 1))
        print("eye", side, report["eyes"][side], flush=True)
        if bite > 3.0:
            fail("eye bites the shell beyond its ribs", side, bite)
        if path[-1][1] > 1e-3:
            fail("eye does not come out along its axis", side, path)

    # 4. Drivers into the shell posts. Order: camera (ribbon plugged into it, Pi absent), then the Pi assembly.
    profile = robot.neck_open_profile
    un = np.array((0, math.sin(math.radians(25)), -math.cos(math.radians(25))))
    e2 = np.cross(un, (1, 0, 0))

    def in_opening(direction):
        phi = math.degrees(math.atan2(direction @ e2, direction[0])) % 360
        theta = math.degrees(math.acos(np.clip(direction @ un, -1, 1)))
        k = phi / 15
        lo, hi = int(k) % 24, (int(k) + 1) % 24
        limit = profile[lo] + (profile[hi] - profile[lo]) * (k - int(k))
        return theta < limit - 2, theta, limit

    drivers = []
    for label in SHELL_SCREWS:
        screw = parts[next(n for n in parts if n.startswith("Screw %s (DIN 84 M2x" % label))]
        seat, u = np.array(screw["meta"]["head_at"]), np.array(screw["meta"]["u"])
        rod = mr.mk_cyl(mr.v(*(seat - u * 1.31)), mr.v(*(seat - u * 26.3)), 1.5).shape
        # The frame's screws go in last, with the head on the neck: everything present, the neck at rest.
        groups = ("Head", "Neck 1", "Neck 2") if label.startswith("head frame") else ("Head",)
        present = [n for n, p in parts.items() if p["group"] in groups and n != screw["name"]
                   and not n.startswith("Insert ") and n != CABLE
                   and not (label.startswith("nose camera") and (n in (CARRIER, PI, BONNET) or
                            n.startswith(("Screw Pi", "Screw bonnet"))))]
        blocked = [n for n in present if rod.BoundBox.intersect(shapes[n].BoundBox) and overlap(rod, shapes[n]) > 1e-3]
        # Where the screw's axis leaves the head, behind the head.
        p0 = seat - hc
        b = p0 @ (-u)
        t = -b + math.sqrt(b * b - (p0 @ p0 - mr.HEAD_R ** 2))
        exit_dir = (p0 - u * t) / mr.HEAD_R
        ok, theta, limit = in_opening(exit_dir)
        line = mr.mk_cyl(mr.v(*(seat - u * 1.31)), mr.v(*(seat - u * t + hc * 0)), 1.5).shape
        line_blocked = sorted({n for n in present if n != "Head shell" and line.BoundBox.intersect(shapes[n].BoundBox)
                               and overlap(line, shapes[n]) > 1e-3})
        row = dict(label=label, straight_25mm_blocked_by=blocked, axis_exits_through_neck_opening=bool(ok),
                   exit_angle_deg=round(theta, 1), opening_limit_deg=round(limit, 1),
                   axis_blocked_inside_head_by=line_blocked)
        drivers.append(row)
        print("driver", row, flush=True)
        if blocked:
            fail("driver blocked within 25 mm", label, blocked)
    report["drivers"] = drivers

    # 5. Neck yaw x roll.
    oy = np.array((0, 0, mr.NECK_YAW_Z - mr.HEAD_Z))
    ore = np.array((5, mr.NECK_ROLL_Y, 25))
    neck = [n for n, p in parts.items() if p["group"] in ("Neck 1", "Neck 2")]
    group = {n: parts[n]["group"] for n in neck}
    for sid in (50, 52):
        sv = robot.servos[sid]
        obj("servo %d" % sid, sv["body"].shape)
        neck.append("servo %d" % sid)
        group["servo %d" % sid] = sv["group"]
    motion = list(TARGETS) + [n for n in parts if n.startswith(("Screw Pi", "Screw bonnet", "Screw head frame", "Screw J52 drive"))]
    minima = {n: dict(mm=1e9) for n in motion}
    rolls = np.linspace(*mr.JOINT_LIMITS["neck_roll"], 7 if args.quick else 13)
    yaws = np.linspace(*mr.JOINT_LIMITS["neck_yaw"], 9 if args.quick else 25)
    for yaw in yaws:
        ry = rotation((0, 0, 1), -float(yaw))
        for roll in rolls:
            rr = rotation((0, -1, 0), float(roll))
            for other in neck:
                if group[other] == "Neck 1":
                    r, t = rr @ ry, rr @ (oy - ry @ oy - ore) + ore
                else:
                    r, t = rr, ore - rr @ ore
                ob = obj(other)
                ob.setTransform(fcl.Transform(r, t))
                for name in motion:
                    d = fcl.distance(obj(name), ob, fcl.DistanceRequest(), fcl.DistanceResult())
                    if d < minima[name]["mm"]:
                        minima[name] = dict(mm=float(d), part=other, yaw=float(yaw), roll=float(roll))
            for other in neck:
                obj(other).setTransform(fcl.Transform())
    report["neck_motion"] = dict(poses=len(rolls) * len(yaws), minimum_clearance=minima)
    for name, m in minima.items():
        print("neck clearance %-60s %.2f mm (%s)" % (name, m["mm"], m.get("part")), flush=True)
        # The J52 horn screws turn over their own servo's case: its designed 0.5 mm, the same in every frame version.
        if m["mm"] < (0.45 if name.startswith("Screw J52 drive") else 1.0):
            fail("neck clearance", name, m)

    # 6. Ribbon and camera.
    route = robot.csi_route
    report["ribbon"] = {k: route[k] for k in ("length_mm", "minimum_radius_mm", "twist_deg", "width_mm")}
    if route["minimum_radius_mm"] < 3:
        fail("ribbon bend radius", route["minimum_radius_mm"])
    report["camera"] = dict(
        to_nose_surround_mm=float(shapes[mr.CAMERA_NAME].distToShape(shapes["Nose camera surround (black PLA)"])[0]),
        ribbon_to_shell_mm=float(cable_free.distToShape(shapes["Head shell"])[0]),
        ribbon_to_pi_mm=float(cable_free.distToShape(shapes[PI])[0]),
        ribbon_to_camera_mm=float(cable_free.distToShape(shapes[mr.CAMERA_NAME])[0]))
    print("ribbon", report["ribbon"], "camera", report["camera"], flush=True)

    (OUT / "measurements.json").write_text(json.dumps(report, indent=1))
    print("FAILURES:", len(report["failures"]))
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
