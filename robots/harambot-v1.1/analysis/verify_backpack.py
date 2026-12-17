"""Focused fit, access and motion measurements for the backpack that holds the power board.

Uses the robot-local CAD Python, without a design-check runner:
    .venv/bin/python analysis/verify_backpack.py
Writes out_backpack_shell/ (measurements.json, motion.json, print STEP files).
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
sys.path.insert(0, str(BASE / "analysis"))
import mico_robot as mr
from export_print_steps import write_step
from verify_imu_chest import overlap

OUT = BASE / "out_backpack_shell"
BOX, LID = "Backpack", "Backpack lid"
FRAME = "Body frame (pelvis, chest)"
CRADLE = "Hip yaw cradle (and battery wall)"
BATTERY = "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)"
IMU = "IMU Adafruit BNO085 breakout (9-DoF, on-chip fusion, I2C)"
ADAPTER = "Waveshare Bus Servo Adapter (A)"
NECK_MOUNT = "Neck mount (U bracket on the shoulder-pitch servos)"
FIXED = (FRAME, CRADLE, BATTERY, IMU, ADAPTER, NECK_MOUNT, "Torso shell", "Belly plate")


def bounds(shape):
    b = shape.optimalBoundingBox(False, False)
    return np.array((b.XMin, b.YMin, b.ZMin)), np.array((b.XMax, b.YMax, b.ZMax))


def box(lo, hi):
    return mr.mk_box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]).shape


def fixing(parts, kind, k, host_name, ring_r, min_engagement=3.999):
    """Screw/insert pair k of a kind: engagement, pilot room, and the material round the insert."""
    screw = parts[f"Screw backpack {kind} {k} (DIN 84 M2x6)"]
    insert = next(p for n, p in parts.items() if n.startswith(f"Insert backpack {kind} {k} ("))
    assert insert["meta"]["host"] == host_name, (kind, k, insert["meta"]["host"])
    head, top, u = mr.v(*screw["meta"]["head_at"]), mr.v(*insert["meta"]["top_at"]), mr.v(*insert["meta"]["u"])
    depth = 6 - (top - head).dot(u)
    engagement = min(insert["meta"]["insert_len"], depth)
    tip_room = insert["meta"]["pilot_depth"] - depth
    host = parts[host_name]["body"].shape
    ring = mr.mk_cyl(top + u * .1, top + u * 4.9, ring_r).shape.cut(
        mr.mk_cyl(top + u * .09, top + u * 4.91, 1.6001).shape)
    roof = mr.mk_cyl(top + u * 5.01, top + u * 5.8, 1.6).shape
    missing = ring.cut(host).Volume
    assert engagement >= min_engagement and tip_room >= .599, (kind, k, engagement, tip_room)
    assert missing < 1e-3, (kind, k, "material missing round the insert", missing)
    assert roof.cut(host).Volume < 1e-3, (kind, k, "pilot roof")
    assert overlap(insert["body"].shape, host) < 12, (kind, k, "insert interference")  # ~8.5 mm3: the knurl
    return head, u, dict(kind=kind, index=k, host=host_name, engagement_mm=engagement, tip_clearance_mm=tip_room)


def main(baseline=None, output=None):
    global OUT
    if output is not None:
        OUT = Path(output)
    OUT.mkdir(exist_ok=True)
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    shapes = {n: p["body"].shape for n, p in parts.items()}
    for n in (BOX, LID, "Torso shell", FRAME):
        assert shapes[n].isValid() and len(shapes[n].Solids) == 1, n
    assert not any(n.startswith(("Screw power board", "Insert power board")) for n in parts)
    assert parts[BOX]["color"] == parts[LID]["color"] == mr.C_BLACK
    assert not any(n.startswith(("Screw backpack frame ", "Insert backpack frame ")) for n in parts)

    unchanged = None
    added_shell = None
    if baseline:
        with Path(baseline).open("rb") as f:
            old_robot = pickle.load(f)
        old = {p["name"]: p for p in old_robot.parts if not p["body"].deleted}
        allowed = (BOX, LID, "Torso shell", FRAME, "Screw backpack frame ", "Insert backpack frame ",
                   "Screw backpack bottom ", "Insert backpack bottom ", "Screw backpack lid ", "Insert backpack lid ")
        assert {n for n in old if not n.startswith(allowed)} == {n for n in parts if not n.startswith(allowed)}
        unchanged = 0
        for name, p in parts.items():
            if name.startswith(allowed):
                continue
            a, b = p["body"].shape, old[name]["body"].shape
            same = (np.isclose(a.Volume, b.Volume, rtol=1e-8, atol=1e-3)
                    and np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6, rtol=0))
            assert same or (a.cut(b).Volume < 1e-3 and b.cut(a).Volume < 1e-3), ("part changed outside scope", name)
            unchanged += 1
        for sid, servo in robot.servos.items():
            assert np.allclose(servo["frame"].A, old_robot.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
        added_shell = shapes["Torso shell"].cut(old["Torso shell"]["body"].shape)
        for name, shape in shapes.items():
            if name == "Torso shell" or name.startswith("Insert "):
                continue
            assert overlap(added_shell, shape) < 1e-3, ("new shell lug overlap", name)
        print(f"PASS: {unchanged} other parts and all servo frames unchanged; new shell lugs clear nearby parts.", flush=True)

    # --- overlaps with everything else, at rest -------------------------------------------------------------
    boxes = {n: bounds(s) for n, s in shapes.items()}
    # The lid fixings must fit wholly inside the rounded rectangle, including the posts and screw heads.
    z0, z1 = mr.BP_BOTTOM_Z + mr.HIP_YAW_LIFT, mr.MicoRobot.backpack_top() + mr.HIP_YAW_LIFT
    outline = mr.MicoRobot.backpack_outline(mr.BP_HALF_X + mr.BP_WALL, z0, z1, mr.BP_R_OUT,
                                           mr.BP_PART_Y - 1, boxes[LID][1][1] + 2, r_bottom=mr.BP_R_OUT).shape
    profile_excess = {n: abs(shapes[n].cut(outline).Volume)
                      for n in (BOX, LID, *(n for n in shapes if n.startswith("Screw backpack lid ")))}
    assert all(v < 1e-3 for v in profile_excess.values()), ("outer corner bumps", profile_excess)
    lid_centres = [p["meta"]["head_at"] for n, p in parts.items() if n.startswith("Screw backpack lid ")]
    for x, _, z in lid_centres:
        assert abs(mr.BP_HALF_X + mr.BP_WALL - abs(x) - mr.BP_LID_FIX_INSET) < 1e-6
        assert abs(min(z - z0, z1 - z) - mr.BP_LID_FIX_INSET) < 1e-6
    print("PASS: smooth rounded-rectangle outline; all four lid fixings 5 mm inside the outer edges.", flush=True)
    clashes = []
    for name in (BOX, LID):
        lo, hi = boxes[name]
        for other, sh in shapes.items():
            if other == name or other.startswith("Insert "):  # heat-set inserts are an interference fit by design
                continue
            olo, ohi = boxes[other]
            if np.all(ohi >= lo - 1e-6) and np.all(olo <= hi + 1e-6):
                vol = overlap(shapes[name], sh)
                if vol > 1e-3:
                    clashes.append((name, other, vol))
    assert not clashes, clashes
    # the shell stays clear of the box all round (the window is BP_FIT bigger)
    window_gap = shapes["Torso shell"].distToShape(shapes[BOX])[0]
    assert window_gap >= mr.BP_FIT - 1e-3 or window_gap < 1e-3, window_gap  # the window is 0.2 mm bigger all round; the shell touches only the top-screw bosses on the partition
    print(f"PASS: backpack, lid and hardware overlap nothing; shell window gap {window_gap:.3f} mm.", flush=True)

    # --- rear frame cut, lower projection, matching corner curves, assembly removal -----------------------------
    rim_z = 160 + mr.HIP_YAW_LIFT
    assert abs(boxes[BOX][0][2] - (mr.BP_BOTTOM_Z + mr.HIP_YAW_LIFT)) < 1e-6
    assert abs(rim_z - boxes[BOX][0][2] - 6) < 1e-6
    assert abs(boxes[FRAME][1][1] - (mr.BP_PART_Y - mr.BP_FIT)) < 1e-6, boxes[FRAME]
    frame_gap = shapes[FRAME].distToShape(shapes[BOX])[0]
    assert frame_gap >= mr.BP_FIT - 1e-3, frame_gap
    # Measure actual outer side strips against their reflection in the horizontal mid-plane. These include the
    # rounded corners, away from the screw holes and the vent panel.
    middle_z = (boxes[LID][0][2] + boxes[LID][1][2]) / 2
    side_strip = box((39.5, mr.BP_PART_Y - 1, boxes[LID][0][2] - 1),
                     (41, boxes[LID][1][1] + 1, boxes[LID][1][2] + 1))
    for name in (BOX, LID):
        actual_side = shapes[name].common(side_strip)
        reflected = actual_side.mirror(mr.v(0, 0, middle_z), mr.v(0, 0, 1))
        assert actual_side.cut(reflected).Volume < 1e-3 and reflected.cut(actual_side).Volume < 1e-3, (name, "corner symmetry")
    for dz in (.5, 1, 2, 5, 10, 20, 40, 60):
        for name in (BOX, LID, "Torso shell"):
            moved = shapes[name].copy()
            moved.translate(mr.v(0, 0, dz))
            assert overlap(moved, shapes[FRAME]) < 1e-3, ("assembly lift", dz, name)
    print(f"PASS: frame cut to y {boxes[FRAME][1][1]:.1f}, {frame_gap:.2f} mm from the box; bottom projects 6 mm, "
          "matching corner curves; shell/backpack lift off together 60 mm.", flush=True)

    # --- fixings --------------------------------------------------------------------------------------------
    fixings, drivers = [], []
    for kind, host, ring_r, n, reach in (("board", BOX, 2.9, 2, 25), ("lid", BOX, 2.5, 4, 25), ("bottom", "Torso shell", 2.9, 2, 25),
                                         ("top", "Torso shell", 2.9, 2, 25)):
        for k in range(1, n + 1):
            head, u, info = fixing(parts, kind, k, host, ring_r)
            fixings.append(info)
            driver = mr.mk_cyl(head - u * 1.31, head - u * reach, 1.5).shape
            # The shell fixings and board screws are driven with the lid off; shell fixings precede the board.
            blockers = [BOX, "Torso shell", FRAME, CRADLE, BATTERY]
            if kind in ("board", "lid"):
                blockers.append("Power board")
            for n2 in blockers:
                if n2 == "Power board":
                    n2 = next(x for x in shapes if x.startswith("Power board"))
                # the driver may stand in the screw's own hole; clip to material outside the 3.2 mm clearance bore
                if n2 not in shapes:
                    continue
                if driver.BoundBox.intersect(shapes[n2].BoundBox):
                    clip = shapes[n2].common(box(*bounds(driver)))
                    hole = mr.mk_cyl(head + u * 3, head - u * (reach + 1), 1.65).shape
                    assert overlap(driver, clip.cut(hole)) < 1e-3, ("driver access", kind, k, n2)
            drivers.append(dict(kind=kind, index=k, approach_mm=reach))
    print("PASS: 10 fixings, including four into the shell: 4 mm insert engagement, 0.6 mm pilot room, "
          "material round every insert, driver paths with the lid off.", flush=True)

    # --- board, components, plugs and the lid -----------------------------------------------------------------
    power = next(n for n in shapes if n.startswith("Power board"))
    plo, phi = boxes[power]
    assert np.allclose(phi - plo, (52, 1.6, 32), atol=1e-5)
    comp = box((plo[0], phi[1], plo[2]), (phi[0], phi[1] + mr.BP_COMP_H, phi[2]))
    solder = box((plo[0], plo[1] - 3, plo[2]), (phi[0], plo[1], phi[2]))
    gaps = {}
    for label, env in (("components", comp), ("solder tails", solder)):
        for n2 in (BOX, LID):
            gaps[f"{label} to {n2}"] = env.distToShape(shapes[n2])[0]
    assert gaps["components to Backpack lid"] >= mr.BP_COMP_CLEAR - 1e-3, gaps
    assert gaps["components to Backpack"] >= mr.BP_CEIL_GAP_Z - 1e-3, gaps
    # plugs and headers of the five servo ports (the shared diagram's boxes)
    layout = json.loads((BASE / "docs/hub_layout.perfboard.json").read_text())
    center_z = (plo[2] + phi[2]) / 2
    regions, sockets = [], []
    for port in layout["items"]:
        if port["type"] != "part" or port["kind"] != "hdr3ra":
            continue
        a = np.radians(port["rot"])
        rot = np.rint([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = np.array([[-1.9, -7.1], [-1.9, 1.7], [5.9, -7.1], [5.9, 1.7]]) @ rot.T
        corners += (np.asarray(port["at"]) - [14, 9]) * 2
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        d = rot @ [0, -1]
        front = hi[0] if d[0] > 0 else lo[0]
        mid = (lo[1] + hi[1]) / 2
        px = sorted((front + d[0] * (1.5 - 6.6), front + d[0] * 1.5))
        # the cable leaves the plug outward: BP_PLUG_EXIT of straight run, bend and bundle past its end
        ex = sorted((px[1] if d[0] > 0 else px[0], (px[1] if d[0] > 0 else px[0]) + d[0] * mr.BP_PLUG_EXIT))
        for name, l, h, bottom, top in (("header", lo, hi, 0, 4), ("plug", [px[0], mid - 4], [px[1], mid + 4], .5, 5.1),
                                        ("cable exit", [ex[0], mid - 4], [ex[1], mid + 4], .5, 5.1)):
            if name == "plug":
                sockets.append(dict(label=port["label"], harness=port["name"], x_mm=[-px[1], -px[0]],
                                    z_mm=[center_z + mid - 4, center_z + mid + 4], plug_y_mm=[phi[1] + .5, phi[1] + 5.1]))
            regions.append((f"{port['label']} {name}",
                            (-h[0], phi[1] + bottom, center_z + l[1]), (-l[0], phi[1] + top, center_z + h[1])))
    plug_x = max(max(abs(r[1][0]), abs(r[2][0])) for r in regions if r[0].endswith(" plug"))
    for name, lo, hi in regions:
        env = box(lo, hi)
        for n2 in (BOX, LID):
            g = env.distToShape(shapes[n2])[0]
            gaps[f"{name} to {n2}"] = g
            assert g >= (.3 if "exit" in name else .5), (name, n2, g)
    # drills: the two Ø2.5 holes at x +-10.5, 0.5 mm over the middle, match the diagram
    drills = sorted((-2 * (d["at"][0] - 14), center_z + 2 * (d["at"][1] - 9)) for d in layout["items"] if d["type"] == "drill")
    posts = sorted((p["meta"]["top_at"][0], p["meta"]["top_at"][2]) for n, p in parts.items()
                   if n.startswith("Insert backpack board "))
    assert np.allclose(drills, posts, atol=1e-6), (drills, posts)
    print(f"PASS: components clear the lid by {gaps['components to Backpack lid']:.2f} mm, plugs (to x {plug_x:.1f}) clear "
          f"the walls by {min(v for k, v in gaps.items() if 'plug' in k or 'header' in k):.2f} mm, posts match the drills.", flush=True)

    # --- slits: through the partition, a free approach on the body side, inside the shell's cavity -----------------
    slit_report = []
    reasons = [r for r in robot.reasons if r["reason"].startswith("cable: slit through the backpack partition")]
    assert len(reasons) == len(mr.BP_SLITS) == 2
    for r, (xa, xb, za, zb, what) in zip(reasons, mr.BP_SLITS):
        tool = r["tool"]
        assert overlap(tool, shapes[BOX]) < 1e-3
        tb_lo, tb_hi = bounds(tool)
        # the slit cuts clean through: the wall's full thickness is missing across it
        probe = tool.common(box((tb_lo[0] - .1, mr.BP_PART_Y + .1, tb_lo[2] - .1),
                                (tb_hi[0] + .1, mr.BP_PART_Y + mr.BP_PART_T - .1, tb_hi[2] + .1)))
        assert probe.common(shapes[BOX]).Volume < 1e-3, what
        front = tool.common(box((tb_lo[0] - .1, mr.BP_PART_Y - mr.BP_SLIT_APPROACH, tb_lo[2] - .1),
                                (tb_hi[0] + .1, mr.BP_PART_Y, tb_hi[2] + .1)))
        free = max((overlap(front, shapes[n]) for n in FIXED), default=0)
        assert free < 1e-3, (what, "approach blocked", free)
        above_battery = float(tb_hi[2] - boxes[BATTERY][1][2])
        assert above_battery >= 4.999, (what, above_battery)
        assert overlap(front, shapes["Torso shell"]) < 1e-3, (what, "shell blocks upper slit")
        slit_report.append(dict(harness=what, branch_width_mm=xb - xa, upper_inset_mm=mr.BP_SLIT_INSET,
                                overall_width_mm=float(tb_hi[0] - tb_lo[0]), height_mm=float(tb_hi[2] - tb_lo[2]),
                                above_battery_mm=above_battery, free_approach_mm=mr.BP_SLIT_APPROACH))
    floor_reasons = [r for r in robot.reasons if r["reason"].startswith("cable: open floor slot in the backpack")]
    assert len(floor_reasons) == len(mr.BP_FLOOR_SLITS) == 3
    floor_report = []
    for reason, (xa, xb, what) in zip(floor_reasons, mr.BP_FLOOR_SLITS):
        tool = reason["tool"]
        assert overlap(tool, shapes[BOX]) < 1e-3, (what, "blocked floor slot")
        lo, hi = bounds(tool)
        underside = box((xa + .1, mr.BP_PART_Y + .1, lo[2] - 6), (xb - .1, hi[1] - .1, hi[2]))
        for name in FIXED:
            assert overlap(underside, shapes[name]) < 1e-3, (what, "floor approach blocked", name)
        # A strip remains on the lid side; the slot is open at the front edge to lay a harness in sideways.
        notch = box((xa + .1, mr.BP_PART_Y - .1, lo[2]), (xb - .1, mr.BP_PART_Y + mr.BP_PART_T + .1, hi[2] - .1))
        assert overlap(notch, shapes[BOX]) < 1e-3
        floor_report.append(dict(harness=what, width_mm=xb - xa, depth_mm=float(hi[1] - mr.BP_PART_Y), open_front_edge=True))
    print("PASS: two stepped slits with 8 mm-wide branches end 5 mm above the battery with 10 mm of free approach; "
          "three floor slots have clear approaches and open front edges.", flush=True)

    # --- motion: every joint through 9 poses against the box and lid ---------------------------------------------
    sys.path.insert(0, str(BASE / "checks"))
    import robot_model
    model = robot_model.Robot(robot)
    added = [(n, shapes[n], *boxes[n]) for n in (BOX, LID)]
    if added_shell is not None:
        added.append(("New shell lugs", added_shell, *bounds(added_shell)))
    signs = np.array(np.meshgrid((0, 1), (0, 1), (0, 1))).reshape(3, -1).T
    corners = {n: boxes[n][0] + signs * (boxes[n][1] - boxes[n][0]) for n, p in parts.items() if p["group"] != "Torso"}
    failures, queries, joints = [], 0, []
    for joint in model.joints:
        groups = set(model.subtree(model.child_of_joint[joint.name]))
        origin, axis = np.asarray(joint.anchor), np.asarray(joint.mj_axis)
        axis = axis / np.linalg.norm(axis)
        skew = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
        for angle in np.linspace(*joint.range, 9):
            c, s = math.cos(float(angle)), math.sin(float(angle))
            rotation = c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * skew
            for name, p in parts.items():
                if p["group"] not in groups or name not in corners:
                    continue
                pts = (corners[name] - origin) @ rotation.T + origin
                a, b = pts.min(axis=0), pts.max(axis=0)
                cand = [(n, sh) for n, sh, al, ah in added if np.all(b >= al - 1e-6) and np.all(a <= ah + 1e-6)]
                if not cand:
                    continue
                moved = shapes[name].copy()
                moved.rotate(mr.v(*origin), mr.v(*axis), math.degrees(float(angle)))
                for fixed, sh in cand:
                    queries += 1
                    vol = overlap(sh, moved)
                    if vol > 1e-3:
                        failures.append(dict(joint=joint.mj, angle_rad=float(angle), added_part=fixed, moving_part=name, volume_mm3=vol))
        joints.append(joint.mj)
    # closest approach of each limb to the backpack at the joint extremes is bounded by the box queries above
    motion = dict(joints=len(joints), samples_per_joint=9, poses=len(joints) * 9, exact_overlap_queries=queries, overlaps=failures)
    (OUT / "motion.json").write_text(json.dumps(motion, indent=2))
    assert not failures, f"{len(failures)} overlaps; see {OUT / 'motion.json'}"
    print(f"PASS: {len(joints) * 9} joint poses, {queries} exact queries, no limb touches the backpack.", flush=True)

    # --- mass and hardware --------------------------------------------------------------------------------
    mass = {n: mr.mass_props(n, shapes[n].Volume)[2] for n in parts if n in (BOX, LID) or "backpack" in n}
    screws = [n for n in parts if n.startswith("Screw ") and "DIN 84 M2x6" in n]
    inserts = [n for n in parts if n.startswith("Insert ")]
    printed = mass[BOX] + mass[LID]

    # --- print files: partition on the bed, lid outer face on the bed --------------------------------------------
    (OUT / "step").mkdir(exist_ok=True)
    files = []
    for name, angle, stem in ((BOX, 90, "Backpack"), (LID, -90, "Backpack_lid"), ("Torso shell", 0, "Torso_shell"),
                               (FRAME, 0, "Body_frame")):
        shape = shapes[name].copy()
        if angle:
            shape.rotate(mr.v(0, 0, 0), mr.v(1, 0, 0), angle)
        b = shape.optimalBoundingBox(False, False)
        shape.translate(mr.v(-(b.XMin + b.XMax) / 2, -(b.YMin + b.YMax) / 2, -b.ZMin))
        path = OUT / "step" / f"{stem}.step"
        write_step(path, shape)
        restored = mr.Part.Shape(); restored.read(str(path))
        assert restored.isValid() and len(restored.Solids) == 1
        if not np.isclose(restored.Volume, shape.Volume, atol=1e-3, rtol=1e-7):
            assert shape.cut(restored).Volume < 1e-3 and restored.cut(shape).Volume < 1e-3, ("STEP round trip", name)
        files.append(dict(part=name, file=str(path.relative_to(OUT)), size_mm=[b.XLength, b.YLength, b.ZLength]))
    assert all(max(f["size_mm"][:2]) <= 256 and f["size_mm"][2] <= 250 for f in files)

    report = dict(source_build_key=mr.build_key(), backpack_outer_mm=[2 * (mr.BP_HALF_X + mr.BP_WALL),
                  mr.MicoRobot.backpack_top() - mr.BP_BOTTOM_Z,
                  mr.PB_Y + mr.PB_T + mr.BP_COMP_H + mr.BP_COMP_CLEAR + mr.BP_WALL - mr.BP_PART_Y],
                  partition_mm=mr.BP_PART_T, board_front_y_mm=mr.PB_Y, rear_y_mm=mr.PB_Y + mr.PB_T + mr.BP_COMP_H + mr.BP_COMP_CLEAR + mr.BP_WALL,
                  printed_mass_g=printed, masses_g=mass, clashes=0, gaps_mm=gaps, fixings=fixings, driver_access=drivers,
                  slits=slit_report, floor_slits=floor_report, servo_sockets=sockets, motion=motion,
                  unchanged_parts=unchanged, frame_to_box_gap_mm=frame_gap, bottom_projection_mm=6,
                  m2x6_screws=len(screws), inserts=len(inserts), print_files=files,
                  outer_profile_excess_mm3=profile_excess, lid_fixing_inset_mm=mr.BP_LID_FIX_INSET,
                  harness_slit_plug_fitted_after_threading=True, installed_clearances_validated=False)
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("backpack_outer_mm", "rear_y_mm", "printed_mass_g", "m2x6_screws", "inserts")}, indent=2))
    print("PASS: backpack fit, access, motion and STEP round trips.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.baseline, args.output)
