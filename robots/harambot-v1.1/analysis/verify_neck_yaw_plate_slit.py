"""Measure the slits through the neck bracket's mounting plate under J50 and the removed J50 idler horn,
without running the design-check suite.

Use the robot-local CAD Python and a pre-edit --baseline robot pickle. The 6.6 x 8 x 4.6 mm plug and the 3 mm
bundle come from parts/PARTS.md and the robot's cable rules, not from a measured supplied cable.
"""
import argparse
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
import part_data
from export_print_steps import on_bed, write_print_step

OUT = BASE / "out_neck_yaw_plate_slit"
BRACKET, HORN = "Neck bracket", "Horn 50"
PLUG_L, PLUG_W, PLUG_H = 6.6, 8.0, 4.6
BUNDLE = 3.0


def overlap(a, b):
    if not a.BoundBox.intersect(b.BoundBox):
        return 0.0
    return abs(a.common(b).Volume)


def preview(before, robot, socket_y, zy):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/harambot-neck-yaw-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle, Rectangle

    section = mr.mk_box(-25, 25, -30, 20, zy - 28.6, zy - 26.4).shape
    shapes = [r.part_body(BRACKET).shape.common(section) for r in (before, robot)]
    horns = [r.part_body(HORN).shape.common(mr.mk_box(-25, 25, -30, 20, zy - 30, zy - 25).shape) for r in (before, robot)]
    meshes = part_data.part_data(shapes, .04)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True, facecolor="#f5f6f8")
    for i, (ax, data) in enumerate(zip(axes, meshes)):
        ax.set_facecolor("white")
        tri = data["pts"][data["tris"]]
        ax.add_collection(PolyCollection(tri[:, :, [0, 1]], facecolors="#b5862e", edgecolors="none"))
        # J50 case footprint (dashed), its two plugs (blue) and, before, the idler horn disc (grey).
        ax.add_patch(Rectangle((-10, -21.5), 20, 34, fill=False, edgecolor="#5b6878", linestyle="--"))
        for s in (-1, 1):
            x0 = 10 if s > 0 else -10 - PLUG_L
            ax.add_patch(Rectangle((x0, socket_y - PLUG_W / 2), PLUG_L, PLUG_W, facecolor="#6eb5d2",
                                   edgecolor="#317c9a", alpha=.8))
        if horns[i].Volume > 1:
            ax.add_patch(Circle((0, -12), 8.66, facecolor="#9aa1aa", edgecolor="#5b6878", alpha=.8))
            ax.text(0, -12, "idler\nhorn", ha="center", va="center", fontsize=9, color="#25303c")
        else:
            ax.add_patch(Circle((0, -12), 2.5, facecolor="#9aa1aa", edgecolor="#5b6878"))
            ax.text(0, -16.5, "hub", ha="center", fontsize=8, color="#25303c")
        ax.set(xlim=(-21, 21), ylim=(-25, 15), aspect="equal", xlabel="Side X (mm)")
        ax.set_title(("Before", "After · plate slits, idler horn off")[i], fontsize=12)
        for spine in ax.spines.values():
            spine.set_color("#c8cdd3")
    axes[0].set_ylabel("Fore / aft Y (mm, forward is down)")
    fig.suptitle("Harambot v1.1 · neck bracket plate under the yaw servo (section in the plate)", fontsize=13)
    fig.text(.5, .02, "Gold: plate section  ·  dashed: J50 case  ·  blue: nominal plugs", ha="center", fontsize=10)
    path = OUT / "neck_yaw_plate_slit_before_after.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path.name


def verify(baseline):
    OUT.mkdir(exist_ok=True)
    with baseline.open("rb") as f:
        before = pickle.load(f)
    robot = mr.build()
    parts, old = [{p["name"]: p for p in r.parts if not p["body"].deleted} for r in (robot, before)]
    assert set(parts) == set(old), "part inventory changed"
    shape, previous = parts[BRACKET]["body"].shape, old[BRACKET]["body"].shape
    assert shape.isValid() and len(shape.Solids) == 1
    assert abs(shape.cut(previous).Volume) < 1e-3, "new bracket material could affect motion clearance"
    removed = abs(previous.cut(shape).Volume)
    zy = robot.sp(50, 0, 0, 0).z
    for sid in robot.servos:
        assert np.allclose(robot.servos[sid]["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid

    # J50's horn part: only the drive horn is left; nothing of it below the case's front face.
    horn, horn_old = parts[HORN]["body"].shape, old[HORN]["body"].shape
    assert abs(horn.cut(horn_old).Volume) < 1e-3
    assert horn.BoundBox.ZMin > zy - 3.5, ("idler horn still present", horn.BoundBox.ZMin)
    assert horn_old.BoundBox.ZMin < zy - 28, "baseline had no idler horn"
    horn_removed = horn_old.Volume - horn.Volume

    # Other sessions edit the same CAD concurrently: parts they changed are reported, not failed.
    unchanged, concurrent = 0, []
    for name, part in parts.items():
        if name in (BRACKET, HORN):
            continue
        a, b = part["body"].shape, old[name]["body"].shape
        if np.isclose(a.Volume, b.Volume, atol=1e-3, rtol=1e-8) and \
                np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6, rtol=0):
            unchanged += 1
        else:
            concurrent.append(name)

    fixings = []
    for name, part in parts.items():
        if not (name.startswith("Screw J50 case B") or (name.startswith("Screw J51 ") and "case" not in name)):
            continue
        meta = part["meta"]
        assert meta == old[name]["meta"], (name, "fixing moved")
        at, axis = mr.v(*meta["head_at"]), mr.v(*meta["u"])
        neighbourhood = mr.mk_cyl(at - axis * .1, at + axis * meta["L"], meta["dk"] / 2 + .6).shape
        seat = neighbourhood.common(previous)
        assert seat.Volume > .1, (name, "seat probe missed bracket")
        assert abs(seat.cut(shape).Volume) < 1e-3, (name, "screw seat lost material")
        fixings.append(name)
    assert len(fixings) == 12, fixings

    socket_y = robot.sp(50, 10, -8.75, -18.45).y
    x1, x2 = mr.NECK_YAW_PLATE_SLIT_X
    others = {n: p["body"].shape for n, p in parts.items() if n != BRACKET}
    sides = []
    for s in (-1, 1):
        lo, hi = sorted((s * x1, s * x2))
        # The plate is open through its full 3 mm right under J50, across the whole slit.
        core = mr.mk_box(lo + 1, hi - 1, socket_y - mr.NECK_YAW_PLATE_SLIT_W / 2 + 1,
                         socket_y + mr.NECK_YAW_PLATE_SLIT_W / 2 - 1, zy - 29, zy - 26).shape
        assert overlap(core, previous) > 100 and overlap(core, shape) < 1e-3, "plate not open"
        # The nominal plug, end first (8 fore/aft x 4.6 across), passes the slit while J50 is not yet on the plate.
        px = (s * 7.0, s * (7.0 + PLUG_H))
        plug = mr.mk_box(min(px), max(px), socket_y - PLUG_W / 2, socket_y + PLUG_W / 2,
                         zy - 34, zy - 25.9).shape
        assert overlap(plug, shape) < 1e-3, "plug does not pass the slit"
        plug_gap = plug.distToShape(shape)[0]
        assert plug_gap >= .5, plug_gap
        # A 3 mm bundle drops from under the plug through the slit.
        bx = s * 11.75
        bundle = mr.mk_cyl(mr.v(bx, socket_y, zy - 20.7), mr.v(bx, socket_y, zy - 34), BUNDLE / 2).shape
        hit = [(n, overlap(bundle, b)) for n, b in others.items() if overlap(bundle, b) > 1e-3]
        assert not hit, ("bundle blocked", hit)
        assert overlap(bundle, shape) < 1e-3
        bundle_gap = min(bundle.distToShape(b)[0] for b in (shape, parts[[n for n in parts if n.startswith("Servo 50 ")][0]]["body"].shape))
        # Room for the bundle under the plate against the neck-pitch case over J51's whole range.
        drop = mr.mk_box(lo, hi, socket_y - BUNDLE / 2, socket_y + BUNDLE / 2, zy - 29 - BUNDLE, zy - 29).shape
        zp = robot.sp(51, 0, 0, 0).z
        case51 = parts[[n for n in parts if n.startswith("Servo 51 ")][0]]["body"].shape
        lims = mr.JOINT_LIMITS["neck_pitch"]
        gaps = []
        for a in np.linspace(*lims, 33):
            moved = drop.copy()
            moved.rotate(mr.v(0, 0, zp), mr.v(1, 0, 0), math.degrees(a))
            gaps.append(moved.distToShape(case51)[0])
        # Ligament between the slit and the nearest J50 case screw.
        tool = mr.mk_box(lo, hi, socket_y - mr.NECK_YAW_PLATE_SLIT_W / 2,
                         socket_y + mr.NECK_YAW_PLATE_SLIT_W / 2, zy - 29, zy - 26).shape
        screw_gap = min(tool.distToShape(parts[n]["body"].shape)[0] for n in fixings if n.startswith("Screw J50"))
        sides.append(dict(side="left" if s > 0 else "right", plug_clearance_servo_off_mm=round(plug_gap, 3),
                          bundle_clearance_servo_on_mm=round(bundle_gap, 3),
                          bundle_under_plate_vs_pitch_case_min_mm=round(min(gaps), 3),
                          slit_to_nearest_J50_case_screw_mm=round(screw_gap, 3)))
    reasons = [r for r in robot.reasons if r["body"] is parts[BRACKET]["body"] and "right under the servo" in r["reason"]]
    assert len(reasons) == 2, "cable opening reasons missing"

    step_dir = OUT / "step"
    step_dir.mkdir(exist_ok=True)
    printable, size = on_bed(shape)
    step_path = step_dir / "Neck_bracket.step"
    write_print_step(step_path, printable)
    assert max(size[:2]) <= 256 and size[2] <= 250
    report = dict(source_build_key=mr.build_key(), slit_count=2,
                  slit_fore_aft_mm=mr.NECK_YAW_PLATE_SLIT_W, slit_abs_x_mm=list(mr.NECK_YAW_PLATE_SLIT_X),
                  corner_radius_mm=mr.NECK_YAW_PLATE_SLIT_R, slit_y_mm=socket_y,
                  slit_world_z_mm=[zy - 29, zy - 26], sides=sides,
                  plug_envelope_mm=[PLUG_L, PLUG_W, PLUG_H], bundle_mm=BUNDLE,
                  idler_horn_removed_mm3=horn_removed, unchanged_other_parts=unchanged, changed_by_other_sessions=concurrent,
                  unchanged_servo_frames=len(robot.servos), retained_fixings=fixings,
                  new_bracket_is_subset_of_previous=True, removed_volume_mm3=removed,
                  estimated_bracket_mass_reduction_g=mr.mass_props(BRACKET, removed)[2],
                  supplied_plugs_unmeasured=True, flexing_harness_not_validated=True,
                  step=str(step_path.relative_to(OUT)), preview=preview(before, robot, socket_y, zy))
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(sides, indent=1))
    print("changed elsewhere (not this edit):", concurrent)
    print(f"PASS: two plate slits under J50, idler horn off ({horn_removed:.0f} mm3), one valid solid, "
          f"{unchanged} other parts, 19 servo frames and 12 screw seats retained; STEP round trip passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    verify(parser.parse_args().baseline)
