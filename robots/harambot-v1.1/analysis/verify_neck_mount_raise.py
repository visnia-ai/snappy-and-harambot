"""Targeted check of the 15 mm taller neck mount and its two cable slits (2026-11-04).

    .venv/bin/python analysis/verify_neck_mount_raise.py

Measures the neck mount (one valid solid, arm height, slits through both arms, the eight case-screw seats kept),
pushes the nominal 8 x 4.6 mm bus plug end first through each slit from outside the arm to inside the U, and sweeps
the neck and shoulder joints (single joints, plus neck pitch x yaw extremes) for overlaps that are new against the
rest pose. Writes out_neck_mount_raise/results.json.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "out_neck_mount_raise"
MOUNT = "Neck mount (U bracket on the shoulder-pitch servos)"
SKIP = ("Screw ", "Insert ", "Washer ")


def corners(shape):
    b = shape.optimalBoundingBox(False, False)
    return np.array([(x, y, z) for x in (b.XMin, b.XMax) for y in (b.YMin, b.YMax) for z in (b.ZMin, b.ZMax)])


def rot(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array(((0, -a[2], a[1]), (a[2], 0, -a[0]), (-a[1], a[0], 0)))
    c, s = math.cos(angle), math.sin(angle)
    return c * np.eye(3) + (1 - c) * np.outer(a, a) + s * k


def main():
    import mico_robot as mr
    sys.path.insert(0, str(BASE / "checks"))
    import robot_model
    r = mr.build()
    L = mr.HIP_YAW_LIFT
    res = {"NECK_RAISE": mr.NECK_RAISE, "NECK_PITCH_Z": mr.NECK_PITCH_Z, "HEAD_Z": mr.HEAD_Z}
    parts = {p["name"]: p for p in r.parts if not p["body"].deleted}
    mount = parts[MOUNT]["body"].shape
    b = mount.optimalBoundingBox(False, False)
    z0 = mr.NECK_PITCH_Z + mr.SERVO_FAR_END
    res["mount"] = dict(valid=mount.isValid(), solids=len(mount.Solids), volume_cm3=mount.Volume / 1e3,
                        z_pre_lift=[b.ZMin - L, b.ZMax - L], arm_height_mm=z0 - mr.NECK_MOUNT_BOTTOM_Z)
    assert mount.isValid() and len(mount.Solids) == 1

    # Slits: the slit box is empty of material in both arms, and the arm keeps material all round it.
    zs, zh = mr.NECK_MOUNT_SLIT_Z + L, mr.NECK_MOUNT_SLIT_H
    y1, y2 = mr.NECK_MOUNT_SLIT_Y
    slits = []
    for s in (1, -1):
        xa, xb = sorted((s * 14.0, s * 17.0))
        hole = mr.mk_box(xa, xb, y1 + .05, y2 - .05, zs + .05, zs + zh - .05).shape
        ring = mr.mk_box(xa, xb, y1 - 1.5, y2 + 1.5, zs - 1.5, zs + zh + 1.5).shape.cut(
            mr.mk_box(xa - 1, xb + 1, y1, y2, zs, zs + zh).shape)
        slits.append(dict(side=s, material_in_slit_mm3=mount.common(hole).Volume,
                          frame_material_mm3=mount.common(ring).Volume))
        assert slits[-1]["material_in_slit_mm3"] < 2.0 and slits[-1]["frame_material_mm3"] > 100  # (R1 corners)
    res["slits"] = slits

    # Case-screw seats: every screw into the mount's holes is still there, and its distance to the slits.
    screws = [p for n, p in parts.items() if n.startswith("Screw J30") or n.startswith("Screw J40")
              or n.startswith("Screw J51")]
    slit_tools = [mr.mk_box(sx - 1.5, sx + 1.5, y1, y2, zs, zs + zh).shape for sx in (15.5, -15.5)]
    res["mount_screws"] = sorted(n for n in parts if n.startswith(("Screw J30 case", "Screw J40 case", "Screw J51 case"))
                                 and parts[n]["body"].shape.distToShape(mount)[0] < 0.5)
    res["screw_in_mount_mm3"] = {n: round(parts[n]["body"].shape.common(mount).Volume, 4) for n in res["mount_screws"]}
    print("mount screws", res["screw_in_mount_mm3"], flush=True)
    assert len(res["mount_screws"]) == 8 and max(res["screw_in_mount_mm3"].values()) < 1e-3
    res["screws"] = [(p["name"], round(min(p["body"].shape.distToShape(t)[0] for t in slit_tools), 2)) for p in screws]

    # Nominal plug (8 wide fore/aft, 4.6 high, latch included), end first along x from outside to inside.
    others = [(n, p["body"].shape) for n, p in parts.items() if n != MOUNT]
    plug_paths = []
    for s in (1, -1):
        yc, zc = (y1 + y2) / 2, zs + zh / 2
        x_out, x_in = s * 30.0, s * 2.0
        sweep = mr.mk_box(min(x_out, x_in), max(x_out, x_in), yc - 4, yc + 4, zc - 2.3, zc + 2.3).shape
        hits = [n for n, sh in others if sweep.BoundBox.intersect(sh.BoundBox) and sweep.common(sh).Volume > 1e-3]
        plug_paths.append(dict(side=s, mount_mm3=sweep.common(mount).Volume, hits=hits,
                               clear_mm=round(sweep.distToShape(mount)[0], 3)))
    res["plug_paths"] = plug_paths

    # Joint sweeps.
    model = robot_model.Robot(r)
    joints = {j.mj: j for j in model.joints}
    shapes = {n: p["body"].shape for n, p in parts.items() if not n.startswith(SKIP)}
    group = {n: parts[n]["group"] for n in shapes}
    cs = {n: corners(sh) for n, sh in shapes.items()}

    def subtree(j):
        return set(model.subtree(model.child_of_joint[j.name]))

    def place(name, moves):  # moves: [(joint, angle)] applied innermost first
        pts, sh = cs[name], None
        for j, a in moves:
            if group[name] in subtree(j):
                o, ax = np.asarray(j.anchor), np.asarray(j.mj_axis)
                pts = (pts - o) @ rot(ax, a).T + o
                sh = (sh or shapes[name].copy())
                sh.rotate(mr.v(*o), mr.v(*ax), math.degrees(a))
        return pts, sh

    rest = {}

    def clash(a, b):
        key = tuple(sorted((a[0], b[0])))
        v = a[1].common(b[1]).Volume
        return v - rest.get(key, 0.0)

    poses = []
    for name in ("neck_pitch", "neck_yaw", "neck_roll", "left_shoulder_pitch", "right_shoulder_pitch",
                 "left_shoulder_roll", "right_shoulder_roll"):
        j = joints.get(name) or next(x for x in model.joints if name in x.mj)
        poses += [[(j, float(a))] for a in np.linspace(*j.range, 9)]
    yaw, pitch = joints["neck_yaw"], joints["neck_pitch"]
    poses += [[(yaw, ya), (pitch, pa)] for ya, pa in itertools.product(yaw.range, pitch.range)]
    # Only pairs with a part this change moved (the neck subtree) or reshaped (the mount and its screws).
    neck = subtree(pitch)
    affected = {n for n in shapes if group[n] in neck or n == MOUNT}
    failures, queries = [], 0
    for pose in poses:
        moved = set().union(*(subtree(j) for j, _ in pose))
        mov = [n for n in shapes if group[n] in moved]
        fix = [n for n in shapes if group[n] not in moved]
        placed = {n: place(n, pose) for n in mov}
        fb = {n: (cs[n].min(0), cs[n].max(0)) for n in fix}
        for m in mov:
            pts, sh = placed[m]
            lo, hi = pts.min(0), pts.max(0)
            for f in fix:
                if m not in affected and f not in affected:
                    continue
                al, ah = fb[f]
                if np.any(hi < al - 1e-6) or np.any(lo > ah + 1e-6):
                    continue
                key = tuple(sorted((m, f)))
                if key not in rest:
                    rest[key] = shapes[m].common(shapes[f]).Volume
                v = sh.common(shapes[f]).Volume - rest[key]
                queries += 1
                if v > 1e-2:
                    failures.append(dict(pose=[(j.mj, round(a, 3)) for j, a in pose], moving=m, fixed=f,
                                         new_mm3=round(v, 3)))
                    print("  OVERLAP", failures[-1], flush=True)
        print("pose", [(j.mj, round(a, 2)) for j, a in pose], "failures so far", len(failures), flush=True)
    res["motion"] = dict(poses=len(poses), exact_queries=queries, new_overlaps=failures)

    # Head to torso rim at the neck-pitch extremes.
    head = shapes["Head shell"]
    gaps = {}
    for a in pitch.range:
        h = head.copy()
        h.rotate(mr.v(*pitch.anchor), mr.v(*pitch.mj_axis), math.degrees(a))
        gaps[round(a, 3)] = round(shapes["Torso shell"].distToShape(h)[0], 2)
    res["head_to_torso_mm"] = gaps
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "motion"}, indent=1, default=str))
    print("motion:", len(poses), "poses,", queries, "exact queries,", len(failures), "new overlaps")
    for f in failures[:20]:
        print(" ", f)


if __name__ == "__main__":
    main()
