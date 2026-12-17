"""Focused measurements for the snap-in belly (2026-11-03), without a design-check runner.

The adapter posts and tie eyes moved from the cream belly to the shell, and the belly, now a separate print, pushes
straight in along +y onto three clips (mico_robot.BELLY_CLIPS). Measures: both solids valid and apart; every other
part unchanged against a baseline pickle; the adapter's four fixings now in the shell; the push-in path (along it
the belly meets only the clip arms, and the head ends past them); each clip's catch, arm deflection and strain;
the new shell material against every other part at rest and against moving parts over hip, shoulder and neck
ranges; STEP round trips of the two print files.

    .venv/bin/python analysis/verify_belly_clips.py --baseline <pickle of the robot before the change>
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
from export_print_steps import on_bed, stem, write_step
from verify_imu_chest import overlap

OUT = BASE / "out_belly_clips"
SHELL, BELLY, ADAPTER = "Torso shell", "Belly plate", "Waveshare Bus Servo Adapter (A)"
PLA_E = 2750.0  # MPa, bending modulus (root CLAUDE.md, Bambu PLA Basic TDS)
STRAIN_MAX = 0.015  # a one-time-per-assembly PLA snap; brittle, so kept well under its ~2-3 % elongation


def bounds(shape):
    b = shape.optimalBoundingBox(False, False)
    return np.array((b.XMin, b.YMin, b.ZMin)), np.array((b.XMax, b.YMax, b.ZMax))


def verify(baseline, motion=True):
    OUT.mkdir(exist_ok=True)
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    shapes = {n: p["body"].shape for n, p in parts.items()}
    with Path(baseline).open("rb") as f:
        before = pickle.load(f)
    old = {p["name"]: p["body"].shape for p in before.parts if not p["body"].deleted}
    assert set(old) == set(shapes), set(old) ^ set(shapes)
    shell, belly = shapes[SHELL], shapes[BELLY]
    for name in (SHELL, BELLY):
        assert shapes[name].isValid() and len(shapes[name].Solids) == 1, name
    assert overlap(shell, belly) < 1e-3, "shell/belly overlap"
    changed = []
    for name, shape in shapes.items():
        if name in (SHELL, BELLY):
            continue
        same = (np.isclose(shape.Volume, old[name].Volume, atol=1e-3, rtol=1e-8)
                and np.allclose(tuple(shape.CenterOfMass), tuple(old[name].CenterOfMass), atol=1e-6))
        if not same:
            changed.append(name)
    # Other sessions edit the same file: a changed part elsewhere is reported, one near the belly fails.
    for name in changed:
        assert bounds(shapes[name])[0][1] > -20, ("a part near the belly changed", name)
    if changed:
        print("NOTE: changed since the baseline, away from the belly:", changed, flush=True)
    outer = dict(shell=(old[SHELL].Volume, shell.Volume), belly=(old[BELLY].Volume, belly.Volume))
    print(f"PASS: valid, apart, every other part unchanged; volumes (mm3) {outer}", flush=True)

    # Adapter fixings: inserts and posts now belong to the shell.
    fixings = []
    for k in range(1, 5):
        screw = parts[f"Screw Waveshare {k} (DIN 84 M2x6)"]
        insert = next(p for n, p in parts.items() if n.startswith(f"Insert Waveshare {k} ("))
        assert insert["meta"]["host"] == SHELL
        head, top = mr.v(*screw["meta"]["head_at"]), mr.v(*insert["meta"]["top_at"])
        u = mr.v(*insert["meta"]["u"])
        depth = 6 - (top - head).dot(u)
        engagement, tip_room = min(insert["meta"]["insert_len"], depth), insert["meta"]["pilot_depth"] - depth
        assert engagement >= 3.999 and tip_room >= .599
        ring = mr.mk_cyl(top + u * .1, top + u * 4.9, 2.9).shape.cut(mr.mk_cyl(top + u * .09, top + u * 4.91, 1.6001).shape)
        roof = mr.mk_cyl(top + u * 5.01, top + u * 5.8, 1.6).shape
        assert ring.cut(shell).Volume < 1e-3 and roof.cut(shell).Volume < 1e-3, ("insert surround", k)
        assert overlap(screw["body"].shape, shell) < 1e-3 and overlap(screw["body"].shape, belly) < 1e-3
        # The post runs from the insert's face to the pocket floor: what is left behind the pilot.
        post_left = mr.mk_cyl(top + u * 5.81, top + u * 30, .5).shape.common(shell).Volume / (math.pi * .25)
        fixings.append(dict(index=k, engagement_mm=engagement, tip_clearance_mm=tip_room,
                            post_beyond_pilot_mm=round(post_left, 2)))
    print("PASS: four adapter fixings in the shell's posts", flush=True)

    lift = mr.HIP_YAW_LIFT
    clips = []
    for x0, zc, z_root, y_arm, y_head, y_tip in robot.belly_clip_planes:
        zc_l, zr_l = zc + lift, z_root + lift
        # The catch: arms' inner face against the head's step, over the overlap in x on each side.
        catch_x = mr.CLIP_HEAD_X - mr.CLIP_ARM_X[0]
        deflect = mr.CLIP_HEAD_X - mr.CLIP_ARM_X[0] + 0.05
        t = mr.CLIP_ARM_X[1] - mr.CLIP_ARM_X[0]
        L = zc - z_root  # free length to the line of contact
        strain = 3 * t * deflect / (2 * L * L)
        assert strain <= STRAIN_MAX, (x0, strain)
        # Arm sections as built (rounding included): measure the real arm depth at its tip and root.
        depth = {}
        for label, z in (("tip", zc_l), ("root", zr_l + 1)):
            probe = mr.mk_box(x0 + mr.CLIP_ARM_X[0] + .2, x0 + mr.CLIP_ARM_X[1] - .2, -80, y_arm + 1, z - .1, z + .1).shape
            got = probe.common(shell)
            lo, hi = bounds(got)
            assert abs(hi[1] - y_arm) < .05, ("arm face", x0, label, hi[1], y_arm)
            depth[label] = float(hi[1] - lo[1])
        width_mean = (depth["tip"] + depth["root"]) / 2
        force = 3 * PLA_E * (width_mean * t ** 3 / 12) * deflect / L ** 3  # N per arm, a straight beam
        # The step really faces the arms: the head's step face and arms' inner face 0.1 mm apart in y.
        widths = []
        for y0, y1 in ((y_head - .15, y_head - .03), (y_head + .03, y_head + .15)):
            hl, hh = bounds(mr.mk_box(x0 - 3, x0 + 3, y0, y1, zc_l - .1, zc_l + .1).shape.common(belly))
            widths.append(float(hh[0] - hl[0]))
        assert abs(widths[0] - 2 * mr.CLIP_SHAFT_X) < .05 and abs(widths[1] - 2 * mr.CLIP_HEAD_X) < .05, ("head", x0, widths)
        clips.append(dict(x_mm=x0, tooth_z_mm=zc_l, catch_per_side_mm=catch_x, arm_deflection_mm=deflect,
                          arm_free_length_mm=L, arm_thickness_mm=t, arm_depth_tip_mm=depth["tip"],
                          arm_depth_root_mm=depth["root"], bending_strain=strain,
                          push_force_per_clip_N_estimate=2 * force))
    print("PASS: clip catches and strains", clips, flush=True)

    # Push-in path: the belly drawn back out along -y meets only the clip arms, never the wall or the pocket.
    arm_boxes = []
    for x0, zc, z_root, y_arm, *_ in robot.belly_clip_planes:
        for s in (-1, 1):
            xa = sorted((x0 + s * (mr.CLIP_ARM_X[0] - .01), x0 + s * (mr.CLIP_ARM_X[1] + .01)))
            arm_boxes.append(mr.mk_box(*xa, -80, y_arm + .01, z_root + lift, zc + lift + mr.CLIP_TOOTH_Z + .01).shape)
    arms = arm_boxes[0].fuse(arm_boxes[1:])
    near = shell.common(mr.mk_box(-40, 40, -70, -25, 155 + lift, 225 + lift).shape)
    ctr = mr.v(*mr.TORSO_CENTER) + mr.v(0, 0, lift)
    teeth = belly.common(mr.mk_ell(ctr, *mr.torso_r(-1.3)).shape)  # all that reaches behind the pocket's floor
    assert len(teeth.Solids) == len(robot.belly_clip_planes)
    skin = belly.cut(teeth)
    path, free_at = [], None
    for d in np.arange(.25, 8.01, .25):
        moved = teeth.copy()
        moved.translate(mr.v(0, -d, 0))
        hit = overlap(moved, near)
        stray = overlap(moved, near.cut(arms)) if hit > 1e-3 else 0.0
        assert stray < 1e-3, ("a tooth meets more than the arms when drawn out by", d, stray)
        path.append(dict(out_mm=float(d), arm_overlap_mm3=hit))
        if hit < 1e-4 and free_at is None:
            free_at = float(d)
    for d in (.25, 1, 2, 4, 8):  # the skin leaves its pocket without touching the shell
        moved = skin.copy()
        moved.translate(mr.v(0, -d, 0))
        assert overlap(moved, near) < 1e-3, ("the belly's skin meets the pocket drawn out by", d)
    assert path[0]["arm_overlap_mm3"] > 1e-3, "the head should catch on the arms as soon as it is pulled"
    assert free_at is not None, "the head never clears the arms"
    print(f"PASS: push-in path meets only the arms; caught from the seat, free {free_at:.2f} mm out", flush=True)

    # New shell material against everything else at rest (inserts sit in their pilots by design).
    added = shell.cut(old[SHELL])
    lo, hi = bounds(added)
    rest = []
    for name, shape in shapes.items():
        if name in (SHELL, BELLY) or name.startswith("Insert "):
            continue
        bl, bh = bounds(shape)
        if np.all(bh >= lo) and np.all(bl <= hi):
            v = overlap(added, shape)
            rest.append((name, v))
            assert v < 1e-3, ("new shell material overlaps", name, v)
    gap_adapter = min(s.distToShape(shapes[ADAPTER])[0] for s in added.Solids)
    print(f"PASS: new shell material clear of {len(rest)} nearby parts; adapter {gap_adapter:.2f} mm", flush=True)

    motion_report = None
    if motion:
        sys.path.insert(0, str(BASE / "checks"))
        import robot_model
        model = robot_model.Robot(robot)
        signs = np.array(np.meshgrid((0, 1), (0, 1), (0, 1))).reshape(3, -1).T
        corners = {n: (lambda a, b: a + signs * (b - a))(*bounds(shapes[n]))
                   for n, p in parts.items() if p["group"] != "Torso"}
        queries, failures, joints = 0, [], []
        for joint in model.joints:
            if not any(t in joint.mj for t in ("hip_", "shoulder_pitch", "neck_")):
                continue
            groups = set(model.subtree(model.child_of_joint[joint.name]))
            origin, axis = np.asarray(joint.anchor), np.asarray(joint.mj_axis) / np.linalg.norm(joint.mj_axis)
            skew = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
            for angle in np.linspace(*joint.range, 9):
                c, s = math.cos(float(angle)), math.sin(float(angle))
                rot = c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * skew
                for name, p in parts.items():
                    if p["group"] not in groups or name not in corners:
                        continue
                    pts = (corners[name] - origin) @ rot.T + origin
                    if not (np.all(pts.max(0) >= lo) and np.all(pts.min(0) <= hi)):
                        continue
                    moved = shapes[name].copy()
                    moved.rotate(mr.v(*origin), mr.v(*axis), math.degrees(float(angle)))
                    v = overlap(added, moved); queries += 1
                    if v > 1e-3:
                        failures.append(dict(joint=joint.mj, angle=float(angle), part=name, mm3=v))
            joints.append(joint.mj)
        motion_report = dict(joints=joints, poses=9 * len(joints), exact_queries=queries, overlaps=failures)
        assert not failures, failures
        print(f"PASS: {9 * len(joints)} poses, {queries} exact queries, no overlap with new material", flush=True)

    (OUT / "step").mkdir(exist_ok=True)
    files = []
    for name in (SHELL, BELLY):
        printable, size = on_bed(shapes[name])
        step_path = OUT / "step" / f"{stem(name)}.step"
        write_step(step_path, printable)
        back = mr.Part.Shape(); back.read(str(step_path))
        assert back.isValid() and len(back.Solids) == 1
        if not np.isclose(back.Volume, printable.Volume, atol=1e-3, rtol=1e-7):
            assert printable.cut(back).Volume < 1e-3 and back.cut(printable).Volume < 1e-3, name
        files.append(dict(part=name, file=str(step_path.relative_to(OUT)), size_mm=list(size)))
    report = dict(source_build_key=mr.build_key(), volumes_mm3=outer, fixings=fixings, clips=clips,
                  push_path=path, free_after_mm=free_at, rest_checks=len(rest), new_material_to_adapter_mm=gap_adapter,
                  motion=motion_report, print_files=files,
                  estimates="push force: straight-beam estimate with PLA's bending modulus; strain at full deflection")
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print("PASS: belly clips; results in", OUT / "measurements.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--static-only", action="store_true")
    args = ap.parse_args()
    verify(args.baseline, not args.static_only)
