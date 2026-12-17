"""What stops neck pitch: sweeps the neck-pitch subtree alone from the design pose, forward and back, and reports the
first angle at which each fixed part comes within GAP of it (exact OpenCascade distances, bounding boxes first).

    .venv/bin/python analysis/neck_pitch_limits.py [--step 0.02] [--max 2.0]

Writes out_neck_mount_raise/neck_pitch_limits.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "checks"))
GAP = 0.5  # mm


def box(sh, pad=0.0):
    b = sh.optimalBoundingBox(False, False)
    return (b.XMin - pad, b.YMin - pad, b.ZMin - pad, b.XMax + pad, b.YMax + pad, b.ZMax + pad)


def touch(a, b):
    return all(a[i] <= b[i + 3] and b[i] <= a[i + 3] for i in range(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--max", type=float, default=2.0)
    args = ap.parse_args()
    import mico_robot as mr
    import robot_model
    r = mr.build()
    mr.delete_parts(r, mr.PART_STUDIO_DELETED)
    R = robot_model.Robot(r)
    j = next(j for j in R.joints if j.name == "J51")
    sub = set(R.subtree(R.child_of_joint["J51"]))
    moving = [p for p in R.parts if p.group in sub]
    fixed = [p for p in R.parts if p.group not in sub and p.group in ("Torso",)]
    fboxes = [(p, box(p.shape, GAP)) for p in fixed]
    # Overlaps already present at rest (bought horn in its own case etc.) are not limits.
    rest = set()
    for m in moving:
        mb = box(m.shape)
        for f, fb in fboxes:
            if touch(mb, fb) and m.shape.distToShape(f.shape)[0] < 1e-6:
                rest.add((m.name, f.name))
    res = {"limits": mr.JOINT_LIMITS["neck_pitch"], "gap_mm": GAP, "rest_contacts": sorted(map(list, rest))}
    for sign in (1, -1):
        first = {}
        a = 0.0
        while a < args.max and len(first) < 3:
            a += args.step
            ang = sign * a
            for m in moving:
                sh = m.shape.copy()
                sh.rotate(mr.v(*j.anchor), mr.v(*j.mj_axis), math.degrees(ang))
                mb = box(sh)
                for f, fb in fboxes:
                    if f.name in first or (m.name, f.name) in rest or not touch(mb, fb):
                        continue
                    d = sh.distToShape(f.shape)[0]
                    if d < GAP:
                        first[f.name] = dict(angle=round(ang, 3), moving=m.name, gap=round(d, 3))
                        print("%+.3f  %s  vs  %s  gap %.3f" % (ang, m.name, f.name, d), flush=True)
        res["+" if sign > 0 else "-"] = first
    out = BASE / "out_neck_mount_raise"
    out.mkdir(exist_ok=True)
    (out / "neck_pitch_limits.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
