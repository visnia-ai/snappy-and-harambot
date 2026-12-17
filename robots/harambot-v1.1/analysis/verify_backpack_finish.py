"""Measure the flush torso edge and half-depth backpack floor openings against a saved robot.

Uses the robot-local CAD Python. This is a focused geometry script, not a design-check runner.
    robots/harambot-v1.1/.venv/bin/python robots/harambot-v1.1/analysis/verify_backpack_finish.py \
        --baseline robots/harambot-v1.1/out_backpack_flush/baseline.pkl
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
sys.path.insert(0, str(BASE / "analysis"))
import mico_robot as mr
import part_data
import verify_backpack as bp

OUT = BASE / "out_backpack_flush"
SHELL, BOX = "Torso shell", "Backpack"


def material_equal(a, b):
    return abs(a.cut(b).Volume) < 1e-3 and abs(b.cut(a).Volume) < 1e-3


def preview(old, current):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/harambot-backpack-finish-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    z0 = mr.BP_BOTTOM_Z + mr.HIP_YAW_LIFT
    floor_mask = mr.mk_box(-45, 45, mr.BP_PART_Y - 1, 67, z0 + .01, z0 + mr.BP_WALL - .01).shape
    shapes = [p[SHELL] for p in (old, current)]
    shapes += [p[BOX].common(floor_mask) for p in (old, current)]
    meshes = part_data.part_data(shapes, .06)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), gridspec_kw={"height_ratios": [1.6, 1]},
                             facecolor="#f5f6f8")
    for i, title in enumerate(("Before", "After")):
        ax = axes[0, i]
        ax.set_facecolor("#15171a")
        points = meshes[i]["pts"][meshes[i]["tris"]]
        ax.add_collection(PolyCollection(points[:, :, [1, 2]], facecolors="#e2ce87", edgecolors="none"))
        ax.axvline(mr.BP_PART_Y, color="#78909c", linewidth=1, linestyle="--")
        ax.set(xlim=(40, 50), ylim=(177, 207), xlabel="Rearward position Y (mm)", ylabel="Height Z (mm)")
        ax.set_title(title + (" · 2.29 mm overhang" if i == 0 else " · straight, flush edge"), fontsize=12)
        ax.tick_params(labelsize=9)
        ax = axes[1, i]
        ax.set_facecolor("#e4e7eb")
        points = meshes[i + 2]["pts"][meshes[i + 2]["tris"]]
        ax.add_collection(PolyCollection(points[:, :, [0, 1]], facecolors="#476ca9", edgecolors="none"))
        end = mr.BP_PART_Y + (16 if i == 0 else 9.5)
        ax.axhline(end, color="#526171", linewidth=.8, linestyle="--")
        ax.set(xlim=(-42, 42), ylim=(64, 43), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([44, 53.5, 63], ["Front", "Halfway", "Rear"])
        ax.tick_params(axis="y", labelsize=9, length=0)
        ax.set_title("Floor openings · " + ("16 mm" if i == 0 else "9.5 mm; rear half solid"), fontsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Harambot v1.1 · torso seam and backpack floor", fontsize=16, y=.98)
    fig.text(.5, .035, "Front-face notches keep their original widths and heights.", ha="center", fontsize=11)
    fig.subplots_adjust(left=.10, right=.97, top=.91, bottom=.12, wspace=.30, hspace=.55)
    path = OUT / "backpack_finish_before_after.png"
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("PREVIEW:", path, flush=True)


def verify(baseline, snapshot=None):
    OUT.mkdir(exist_ok=True)
    with baseline.open("rb") as f:
        before = pickle.load(f)
    if snapshot is None:
        robot = mr.build()
        source_key = mr.build_key()
    else:
        with snapshot.open("rb") as f:
            robot = pickle.load(f)
        source_key = snapshot.stem.removeprefix("robot-")
    old_parts = {p["name"]: p for p in before.parts if not p["body"].deleted}
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    assert set(old_parts) == set(parts), "parts added or removed"
    old = {n: p["body"].shape for n, p in old_parts.items()}
    current = {n: p["body"].shape for n, p in parts.items()}
    for name in (SHELL, BOX):
        assert current[name].isValid() and len(current[name].Solids) == 1, name

    trim = mr.mk_box(-200, 200, mr.BP_PART_Y, 120, 0, 600).shape
    previous_excess = abs(old[SHELL].common(trim).Volume)
    remaining_excess = abs(current[SHELL].common(trim).Volume)
    assert previous_excess > 70, previous_excess
    assert remaining_excess < 1e-3, remaining_excess
    # Upper mounts and head parts can change concurrently in this shared checkout. The overhang and the floor
    # occupy lower, disjoint regions; compare those regions exactly and report changes elsewhere separately.
    # Check the skin immediately beside the cut; concurrent internal upper-lug work is forward of this band.
    seam_band = mr.mk_box(-100, 100, mr.BP_PART_Y - .5, 120, 170, 210).shape
    assert material_equal(current[SHELL].common(seam_band), old[SHELL].cut(trim).common(seam_band)), \
        "shell change in the seam region extends beyond the overhang"
    bounds = current[SHELL].optimalBoundingBox(False, False)
    assert bounds.YMax <= mr.BP_PART_Y + 1e-6, bounds.YMax
    print(f"PASS: rear side bulges removed ({previous_excess:.3f} mm3); shell ends at y {bounds.YMax:.3f}.", flush=True)

    floor_z = mr.BP_BOTTOM_Z + mr.HIP_YAW_LIFT
    front_band = mr.mk_box(-50, 50, mr.BP_PART_Y - .01, mr.BP_PART_Y + mr.BP_PART_T + .01,
                          floor_z - 1, floor_z + mr.BP_WALL + mr.BP_FLOOR_SLIT_H + .1).shape
    assert material_equal(old[BOX].common(front_band), current[BOX].common(front_band)), "front-face notches changed"
    floor_band = mr.mk_box(-50, 50, mr.BP_PART_Y - 1, 67, floor_z - 1,
                          floor_z + mr.BP_WALL + .01).shape
    old_floor, new_floor = old[BOX].common(floor_band), current[BOX].common(floor_band)
    removed_from_box = abs(old_floor.cut(new_floor).Volume)
    assert removed_from_box < 1e-3, removed_from_box
    old_slots = [r for r in before.reasons if r["reason"].startswith("cable: open floor slot in the backpack")]
    slots = [r for r in robot.reasons if r["reason"].startswith("cable: open floor slot in the backpack")]
    assert len(old_slots) == len(slots) == 3
    floor_base_depth = mr.PB_Y + mr.PB_T + mr.BP_COMP_H + mr.BP_COMP_CLEAR - mr.BP_PART_Y
    expected_depth = floor_base_depth / 2
    restored = []
    slot_report = []
    for previous, reason, (xa, xb, what) in zip(old_slots, slots, mr.BP_FLOOR_SLITS):
        lo, hi = bp.bounds(reason["tool"])
        old_lo, old_hi = bp.bounds(previous["tool"])
        depth = float(hi[1] - mr.BP_PART_Y)
        assert abs(depth - expected_depth) < 1e-6, depth
        assert np.allclose(lo, old_lo, atol=1e-7) and np.allclose(hi[[0, 2]], old_hi[[0, 2]], atol=1e-7)
        back_floor = mr.mk_box(xa, xb, hi[1], old_hi[1], floor_z, floor_z + mr.BP_WALL).shape
        assert abs(back_floor.cut(current[BOX]).Volume) < 1e-3, (what, "rear floor not restored")
        restored.append(back_floor)
        slot_report.append(dict(harness=what, width_mm=xb-xa, depth_mm=depth,
                                base_depth_mm=floor_base_depth, front_notch_unchanged=True))
    restored_floor = mr.Part.makeCompound(restored)
    assert material_equal(new_floor.cut(old_floor), restored_floor), "floor changed outside the restored rear sections"
    print(f"PASS: all three slots are {expected_depth:.1f} mm deep, half the {floor_base_depth:.1f} mm base; front face unchanged.", flush=True)

    unchanged, concurrent_changes = 0, []
    for name in parts:
        if name in (SHELL, BOX):
            continue
        a, b = current[name], old[name]
        if not (np.isclose(a.Volume, b.Volume, rtol=1e-8, atol=1e-3)
                and np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6, rtol=0)):
            if not material_equal(a, b):
                assert parts[name]["group"] == "Head" or name == bp.NECK_MOUNT \
                    or name.startswith(("Screw backpack top ", "Insert backpack top ")), \
                    ("part changed outside scope", name)
                concurrent_changes.append(name)
                continue
        unchanged += 1
    for sid, servo in robot.servos.items():
        assert np.allclose(servo["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
    print(f"PASS: {unchanged} other parts and all servo frames unchanged.", flush=True)
    if concurrent_changes:
        print("NOTE: concurrent changes outside the seam/floor regions:", concurrent_changes, flush=True)
    # Restored floor material must clear the frame, modelled feeds, hardware and the rest of the robot.
    added_lo, added_hi = bp.bounds(restored_floor)
    boxes = {n: bp.bounds(s) for n, s in current.items()}
    overlaps = []
    for name, shape in current.items():
        if name == BOX:
            continue
        lo, hi = boxes[name]
        if np.all(hi >= added_lo) and np.all(lo <= added_hi):
            volume = abs(restored_floor.common(shape).Volume)
            if volume > 1e-3:
                overlaps.append((name, volume))
    assert not overlaps, overlaps
    # These eight fixing interfaces are unchanged by the concurrent upper-mount revision.
    for kind, host, radius, count in (("bottom", SHELL, 2.9, 2), ("board", BOX, 2.9, 2), ("lid", BOX, 2.5, 4)):
        for k in range(1, count + 1):
            bp.fixing(parts, kind, k, host, radius)
    motion = floor_motion(robot, parts, current, boxes, restored_floor, added_lo, added_hi)
    (OUT / "finish.json").write_text(json.dumps(dict(source_build_key=source_key,
        shell_overhang_removed_mm3=previous_excess, shell_overhang_remaining_mm3=remaining_excess,
        shell_rear_y_mm=bounds.YMax, floor_added_mm3=restored_floor.Volume,
        floor_slots=slot_report, unchanged_parts=unchanged, concurrent_changes=concurrent_changes,
        restored_floor_overlaps=overlaps, motion=motion), indent=2))
    preview(old, current)
    from export_print_steps import on_bed, write_print_step
    (OUT / "step").mkdir(exist_ok=True)
    for name, stem in ((SHELL, "Torso_shell"), (BOX, "Backpack")):
        printable, _ = on_bed(current[name])
        write_print_step(OUT / "step" / (stem + ".step"), printable)
    print("PASS: eight unchanged fixing interfaces, floor clearances, motion and both STEP round trips.", flush=True)


def floor_motion(robot, parts, shapes, boxes, added, added_lo, added_hi):
    sys.path.insert(0, str(BASE / "checks"))
    import robot_model
    model = robot_model.Robot(robot)
    signs = np.array(np.meshgrid((0, 1), (0, 1), (0, 1))).reshape(3, -1).T
    corners = {n: lo + signs * (hi - lo) for n, (lo, hi) in boxes.items() if parts[n]["group"] != "Torso"}
    failures, queries = [], 0
    for joint in model.joints:
        groups = set(model.subtree(model.child_of_joint[joint.name]))
        origin, axis = np.asarray(joint.anchor), np.asarray(joint.mj_axis)
        axis = axis / np.linalg.norm(axis)
        skew = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
        for angle in np.linspace(*joint.range, 9):
            c, s = np.cos(angle), np.sin(angle)
            rotation = c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * skew
            for name, points in corners.items():
                if parts[name]["group"] not in groups:
                    continue
                transformed = (points - origin) @ rotation.T + origin
                if not (np.all(transformed.max(0) >= added_lo) and np.all(transformed.min(0) <= added_hi)):
                    continue
                moved = shapes[name].copy()
                moved.rotate(mr.v(*origin), mr.v(*axis), float(np.degrees(angle)))
                volume = abs(added.common(moved).Volume)
                queries += 1
                if volume > 1e-3:
                    failures.append(dict(joint=joint.mj, angle=float(angle), part=name, mm3=volume))
    report = dict(poses=9 * len(model.joints), exact_queries=queries, overlaps=failures)
    assert not failures, failures
    print(f"PASS: {report['poses']} joint poses; restored rear floor introduces no overlap.", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="saved robot snapshot for a reproducible check during concurrent edits")
    args = parser.parse_args()
    verify(args.baseline, args.snapshot)
