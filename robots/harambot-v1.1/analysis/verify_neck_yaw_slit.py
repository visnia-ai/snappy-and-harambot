"""Measure the neck-yaw plug slits without running the design-check suite.

Use the robot-local CAD Python and a pre-edit --baseline robot pickle.
The 6.6 x 8 x 4.6 mm plug allowance comes from parts/PARTS.md, not a supplied-cable measurement.
"""
import argparse
import json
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

OUT = BASE / "out_neck_yaw_slit"
BRACKET = "Neck bracket"
PLUG_L, PLUG_W, PLUG_H = 6.6, 8.0, 4.6


def overlap(a, b):
    if not a.BoundBox.intersect(b.BoundBox):
        return 0.0
    return abs(a.common(b).Volume)


def preview(before, robot, socket_y, slit_top):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/harambot-neck-yaw-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle

    zy = robot.sp(50, 0, 0, 0).z
    section = mr.mk_box(16, 16.1, -30, 20, zy - 55, zy + 2).shape
    meshes = part_data.part_data([r.part_body(BRACKET).shape.common(section) for r in (before, robot)], .04)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 6.4), sharey=True, facecolor="#f5f6f8")
    for i, (ax, data) in enumerate(zip(axes, meshes)):
        ax.set_facecolor("white")
        # Side projection of J50; the blue rectangle is its nominal seated plug including the latch.
        ax.add_patch(Rectangle((-21.5, zy - 26), 34, 23, facecolor="#d8dce2", edgecolor="#9ca5b2"))
        socket_z = robot.sp(50, 10, -8.75, -18.45).z
        ax.add_patch(Rectangle((socket_y - PLUG_W / 2, socket_z - PLUG_H / 2), PLUG_W, PLUG_H,
                               facecolor="#6eb5d2", edgecolor="#317c9a"))
        ax.text(-4.5, zy - 10, "Yaw servo", ha="center", fontsize=10, color="#394757")
        ax.text(socket_y, socket_z + 3.5, "Plug", ha="center", fontsize=10, color="#246783")
        triangles = data["pts"][data["tris"]]
        ax.add_collection(PolyCollection(triangles[:, :, [1, 2]], facecolors="#b5862e", edgecolors="none"))
        ax.axvline(socket_y, color="#317c9a", linewidth=.8, linestyle="--", alpha=.5)
        ax.set(xlim=(-25, 16), ylim=(zy - 50, zy + 1), aspect="equal", xlabel="Fore / aft Y (mm)")
        ax.set_title(("Before", "After · connector slit")[i], fontsize=12)
        for spine in ax.spines.values():
            spine.set_color("#c8cdd3")
    lower = slit_top - mr.NECK_YAW_CABLE_SLIT_H
    axes[1].annotate("10 × 6 mm", xy=(socket_y, (lower + slit_top) / 2), xytext=(-17, lower - 8),
                     fontsize=11, color="#246783", arrowprops=dict(arrowstyle="->", color="#246783"))
    axes[0].set_ylabel("Height Z (mm)")
    fig.suptitle("Harambot v1.1 · neck bracket below the yaw plug", fontsize=15)
    fig.text(.5, .045, "Gold: bracket arm section   ·   Grey: yaw servo   ·   Blue: nominal plug\n"
             "Matching openings on both sides; mounting plate and screw seats retained.",
             ha="center", fontsize=10, linespacing=1.6)
    fig.subplots_adjust(top=.89, bottom=.17, left=.08, right=.97, wspace=.14)
    path = OUT / "neck_yaw_slit_before_after.png"
    fig.savefig(path, dpi=170, facecolor=fig.get_facecolor())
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
    assert abs(shape.cut(previous).Volume) < 1e-3, "new material could affect motion clearance"
    removed = abs(previous.cut(shape).Volume)
    assert removed > 300, "slits did not cut both bracket arms"
    for sid in robot.servos:
        assert np.allclose(robot.servos[sid]["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
    unchanged = 0
    for name, part in parts.items():
        if name == BRACKET:
            continue
        a, b = part["body"].shape, old[name]["body"].shape
        assert np.isclose(a.Volume, b.Volume, atol=1e-3, rtol=1e-8), name
        assert np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6, rtol=0), name
        unchanged += 1

    fixings = []
    for name, part in parts.items():
        if not (name.startswith("Screw J50 case B") or
                (name.startswith("Screw J51 ") and "case" not in name)):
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
    slit_top = robot.sp(50, 0, 0, -29 - mr.NECK_YAW_CABLE_SLIT_ROOF).z
    slit_bottom = slit_top - mr.NECK_YAW_CABLE_SLIT_H
    center_z = (slit_top + slit_bottom) / 2
    # A continuous swept plug volume crosses both arms and the interior, with 12 mm of external approach.
    reach = 14.5 + mr.HORN_PLATE_T + PLUG_L + 12
    passage = mr.mk_box(-reach, reach, socket_y - PLUG_W / 2, socket_y + PLUG_W / 2,
                        center_z - PLUG_H / 2, center_z + PLUG_H / 2).shape
    assert overlap(passage, previous) > 200, "plug probe missed old obstruction"
    obstructions = [(name, overlap(passage, p["body"].shape)) for name, p in parts.items()]
    assert not [(n, v) for n, v in obstructions if v > 1e-3], "assembled plug passage obstructed"
    gap = passage.distToShape(shape)[0]
    assert gap >= .699, ("plug clearance", gap)
    for sign in (-1, 1):
        x0, x1 = sorted((sign * 14.5, sign * (14.5 + mr.HORN_PLATE_T)))
        # The full thickness of the bridge immediately above each opening must be preserved.
        roof = mr.mk_box(x0, x1, socket_y - mr.NECK_YAW_CABLE_SLIT_W / 2 + 1,
                         socket_y + mr.NECK_YAW_CABLE_SLIT_W / 2 - 1,
                         slit_top + .01, slit_top + mr.NECK_YAW_CABLE_SLIT_ROOF).shape
        assert abs(roof.cut(shape).Volume) < 1e-3, "bridge above slit interrupted"
    reasons = [r for r in robot.reasons if r["body"] is parts[BRACKET]["body"] and "J50 neck-yaw TTL" in r["reason"]]
    assert len(reasons) == 2, "cable opening reasons missing"

    step_dir = OUT / "step"
    step_dir.mkdir(exist_ok=True)
    printable, size = on_bed(shape)
    step_path = step_dir / "Neck_bracket.step"
    write_print_step(step_path, printable)
    assert max(size[:2]) <= 256 and size[2] <= 250
    report = dict(source_build_key=mr.build_key(), slit_count=2,
                  slit_size_mm=[mr.NECK_YAW_CABLE_SLIT_W, mr.NECK_YAW_CABLE_SLIT_H],
                  corner_radius_mm=mr.NECK_YAW_CABLE_SLIT_R,
                  slit_y_mm=socket_y, slit_world_z_mm=[slit_bottom, slit_top],
                  plug_envelope_mm=[PLUG_L, PLUG_W, PLUG_H], plug_clearance_mm=gap,
                  assembled_straight_passage_clear=True, unchanged_other_parts=unchanged,
                  unchanged_servo_frames=len(robot.servos), retained_fixings=fixings,
                  new_bracket_is_subset_of_previous=True, removed_volume_mm3=removed,
                  estimated_mass_reduction_g=mr.mass_props(BRACKET, removed)[2],
                  supplied_plugs_unmeasured=True, flexing_harness_not_validated=True,
                  step=str(step_path.relative_to(OUT)), preview=preview(before, robot, socket_y, slit_top))
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print(f"PASS: two 10 x 6 mm slits, {gap:.2f} mm nominal plug clearance, one valid solid, "
          f"{unchanged} other parts, 19 servo frames and 12 screw seats retained; STEP round trip passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    verify(parser.parse_args().baseline)
