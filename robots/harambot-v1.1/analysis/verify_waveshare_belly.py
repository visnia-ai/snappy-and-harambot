"""Focused fit, assembly-access and motion measurements for the belly-mounted adapter.

Uses the robot-local CAD Python, without a design-check runner. The shell is
preassembled off the frame; the IMU is fastened and connected first. Head and
arm assemblies are fitted after closing the torso. Actual leads remain an
assembly-validation item; the CAD allocations use low-profile soldered pigtails.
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
import part_data
from export_print_steps import on_bed, stem, write_step
from verify_imu_chest import overlap

OUT = BASE / "out_waveshare_belly"
FRAME = "Body frame (pelvis, chest)"
CRADLE = "Hip yaw cradle (and battery wall)"
ADAPTER = "Waveshare Bus Servo Adapter (A)"
IMU = "IMU Adafruit BNO085 breakout (9-DoF, on-chip fusion, I2C)"
PRINTED = (FRAME, CRADLE, "Torso shell", "Belly plate")


def bounds(shape):
    b = shape.optimalBoundingBox(False, False)
    return np.array((b.XMin, b.YMin, b.ZMin)), np.array((b.XMax, b.YMax, b.ZMax))


def box(lo, hi, pad=0.0):
    return mr.mk_box(lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad,
                     lo[2] - pad, hi[2] + pad).shape


def verify(baseline, motion=True, output=None, compact_rear=False, extra_obstacles=()):
    out = Path(output).resolve() if output else OUT
    out.mkdir(exist_ok=True)
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    shapes = {name: p["body"].shape for name, p in parts.items()}
    with Path(baseline).open("rb") as stream:
        before = pickle.load(stream)
    old = {p["name"]: p for p in before.parts if not p["body"].deleted}
    power_name = next(n for n in parts if n.startswith("Power board"))
    if compact_rear:
        old_power_name = next(n for n in old if n.startswith("Power board"))
        if old_power_name != power_name:
            old[power_name] = old.pop(old_power_name)
    assert set(old) == set(parts)
    for name in PRINTED:
        assert shapes[name].isValid() and len(shapes[name].Solids) == 1, name
    assert mr.TORSO_NECK_FRONT_Y == -26
    assert np.allclose(mr.JOINT_LIMITS["neck_pitch"], (-.7, .89))
    assert np.allclose(mr.TORSO_CENTER, (0, 10, 180))
    assert np.allclose(mr.TORSO_R, (57.5, 66.5, 50))
    for sid, servo in robot.servos.items():
        assert np.allclose(servo["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
    unchanged = [IMU, ADAPTER, "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)",
                 "Compute board Raspberry Pi 3 Model A+", "Neck mount (U bracket on the shoulder-pitch servos)"]
    if not compact_rear:
        unchanged += [FRAME, power_name]
    for name in unchanged:
        a, b = shapes[name], old[name]["body"].shape
        assert np.isclose(a.Volume, b.Volume, atol=1e-3, rtol=1e-8), name
        assert np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6), name

    lo, hi = bounds(shapes[ADAPTER])
    assert np.allclose(hi - lo, (42.0242, 14.6, 33.8163), atol=.001)
    envelope = box(lo, hi)
    signs = np.array(np.meshgrid((0, 1), (0, 1), (0, 1))).reshape(3, -1).T
    corners = lo + signs * (hi - lo)
    center = np.asarray(mr.TORSO_CENTER) + (0, 0, mr.HIP_YAW_LIFT)
    radii = np.asarray(mr.torso_r(-2.5))
    radial = np.sqrt(np.max(np.sum(((corners - center) / radii) ** 2, axis=1)))
    # The ellipsoid norm is 1/min(radii)-Lipschitz. This is a conservative Euclidean clearance bound
    # for the entire box, including the STEP's longest pins, to the shell's curved inner surface.
    curved_wall_clearance = float(min(radii) * (1 - radial))
    assert curved_wall_clearance >= 1.0, curved_wall_clearance
    for name, shape in shapes.items():
        if name == ADAPTER or name.startswith(("Screw Waveshare ", "Insert Waveshare ")):
            continue
        if not envelope.BoundBox.intersect(shape.BoundBox):
            continue
        if name in ("Torso shell", "Belly plate"):
            # The wall is already excluded analytically. Clip to the board box to retain only posts,
            # tie eyes and lugs; avoid intersecting every tiny board solid with a full spline shell.
            local = shape.common(box(lo, hi, .01))
            assert overlap(shapes[ADAPTER], local) < 1e-3, ("adapter interference", name)
        else:
            assert overlap(envelope, shape) < 1e-3, ("adapter envelope interference", name)
    imu_lo, imu_hi = bounds(shapes[IMU])
    imu_gap = float(imu_lo[1] - hi[1])
    assert imu_gap >= 25, imu_gap
    front_lug_roof = 169 + mr.HIP_YAW_LIFT
    assert lo[2] - front_lug_roof >= 1.0

    rear_obstacles = []
    fixings, drivers = [], []
    for k in range(1, 5):
        screw = parts[f"Screw Waveshare {k} (DIN 84 M2x6)"]
        insert = next(p for n, p in parts.items() if n.startswith(f"Insert Waveshare {k} ("))
        assert insert["meta"]["host"] == "Belly plate"
        head, top = mr.v(*screw["meta"]["head_at"]), mr.v(*insert["meta"]["top_at"])
        u = mr.v(*insert["meta"]["u"])
        depth = 6 - (top - head).dot(u)
        engagement = min(insert["meta"]["insert_len"], depth)
        tip_room = insert["meta"]["pilot_depth"] - depth
        assert engagement >= 3.999 and tip_room >= .599
        ring = mr.mk_cyl(top + u * .1, top + u * 4.9, 2.9).shape.cut(
            mr.mk_cyl(top + u * .09, top + u * 4.91, 1.6001).shape)
        roof = mr.mk_cyl(top + u * 5.01, top + u * 5.8, 1.6).shape
        assert ring.cut(shapes["Belly plate"]).Volume < 1e-3, ("insert surround", k)
        assert roof.cut(shapes["Belly plate"]).Volume < 1e-3, ("pilot roof", k)
        assert overlap(screw["body"].shape, shapes[ADAPTER]) < 1e-3
        assert overlap(screw["body"].shape, shapes["Belly plate"]) < 1e-3
        # Slot-driver access with the shell off the robot, before connecting the pigtails.
        driver = mr.mk_cyl(head - u * 1.31, head - u * 25, 1.5).shape
        for name in (ADAPTER, "Belly plate", "Torso shell"):
            if driver.BoundBox.intersect(shapes[name].BoundBox):
                local = shapes[name].common(box(*bounds(driver), pad=.01))
                assert overlap(driver, local) < 1e-3, ("adapter driver access", k, name)
        drivers.append(dict(board="Waveshare", index=k, shaft_diameter_mm=3, approach_mm=25))
        fixings.append(dict(index=k, host="Belly plate", engagement_mm=engagement, tip_clearance_mm=tip_room))

    power_components_gap = None
    if compact_rear:
        pl, ph = bounds(shapes[power_name])
        components = mr.mk_box(-20, 20, mr.PB_Y + mr.PB_T, mr.PB_Y + mr.PB_T + 6,
                               pl[2] + 7, ph[2] - 7).shape
        solder = mr.mk_box(pl[0], ph[0], mr.PB_Y - 2, mr.PB_Y, pl[2], ph[2]).shape
        rear_obstacles = [(power_name, box(pl, ph)), ("Powerboard component allowance", components),
                          ("Powerboard solder allowance", solder)]
        rear_obstacles += [(n, shape) for n, shape in shapes.items()
                           if n.startswith(("Screw power board ", "Insert power board "))]
        for reserve in (components, solder):
            for name in ("Torso shell", "Belly plate", FRAME, CRADLE, IMU, ADAPTER,
                         "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)"):
                if reserve.BoundBox.intersect(shapes[name].BoundBox):
                    assert overlap(reserve, shapes[name]) < 1e-3, ("rear board allowance", name)
        power_components_gap = components.distToShape(shapes["Torso shell"])[0]
        assert power_components_gap >= .5, power_components_gap
        for k in range(1, 5):
            insert = next(p for n, p in parts.items() if n.startswith(f"Insert power board {k} ("))
            screw = parts[f"Screw power board {k} (DIN 84 M2x6)"]
            assert insert["meta"]["host"] == "Torso shell"
            top, u = mr.v(*insert["meta"]["top_at"]), mr.v(*insert["meta"]["u"])
            head = mr.v(*screw["meta"]["head_at"])
            depth = 6 - (top - head).dot(u)
            ring = mr.mk_cyl(top + u * .1, top + u * 4.9, 2.9).shape.cut(
                mr.mk_cyl(top + u * .09, top + u * 4.91, 1.6001).shape)
            roof = mr.mk_cyl(top + u * 5.01, top + u * 5.8, 1.6).shape
            assert ring.cut(shapes["Torso shell"]).Volume < 1e-3, ("powerboard insert surround", k)
            assert roof.cut(shapes["Torso shell"]).Volume < 1e-3, ("powerboard pilot roof", k)
            assert min(4, depth) >= 3.999 and insert["meta"]["pilot_depth"] - depth >= .599
            assert overlap(screw["body"].shape, shapes["Torso shell"]) < 1e-3
            fixings.append(dict(board="powerboard", index=k, host="Torso shell", engagement_mm=min(4, depth),
                                tip_clearance_mm=insert["meta"]["pilot_depth"] - depth))
        assert overlap(shapes[FRAME], shapes["Torso shell"]) < 1e-3, "frame/shell clearance"

    # The adapter leaves with the shell. It is absent while the harder-to-reach IMU is fastened to the frame.
    removable = {"Torso shell", "Belly plate", ADAPTER, power_name}
    removable.update(n for n in shapes if n.startswith(("Screw Waveshare ", "Insert Waveshare ",
                                                       "Screw power board ", "Insert power board ",
                                                       "Screw shell lug ", "Insert shell lug ")))
    for k in range(1, 5):
        screw = parts[f"Screw IMU {k} (DIN 84 M2x6)"]
        head, u = mr.v(*screw["meta"]["head_at"]), mr.v(*screw["meta"]["u"])
        driver = mr.mk_cyl(head - u * 1.31, head - u * 30, 1.5).shape
        for name, shape in shapes.items():
            if name in removable or not driver.BoundBox.intersect(shape.BoundBox):
                continue
            assert overlap(driver, shape) < 1e-3, ("IMU driver access with shell removed", k, name)
        drivers.append(dict(board="IMU", index=k, shaft_diameter_mm=3, approach_mm=30))

    ties = [r for r in robot.reasons if r["reason"].startswith("cable: side tie-eye tunnel for the belly")]
    assert len(ties) == 2
    for tie in ties:
        assert overlap(tie["tool"], shapes["Belly plate"]) < 1e-3
        # The transverse tunnels stay inside the cavity rather than piercing the outer skin.
        assert overlap(tie["tool"], shapes["Torso shell"]) < 1e-3
    vents = next(r["tool"] for r in robot.reasons if r["reason"].startswith("rear ventilation:"))
    assert len(vents.Solids) == 91
    assert overlap(vents, shapes["Torso shell"]) < 1e-3
    assert not any(r["reason"].startswith("cable: tie-point slot for the Waveshare") for r in robot.reasons)

    # Conservative swept boxes prove that the mounted adapter and its metalwork do not cross the fixed
    # frame/IMU as the shell is lowered from 60 mm above its seat. Head/arms follow the torso in assembly.
    installation = []
    mounted = [ADAPTER] + [n for n in shapes if n.startswith(("Screw Waveshare ", "Insert Waveshare "))]
    for name in mounted:
        a, b = bounds(shapes[name]); b = b + (0, 0, 60)
        swept = box(a, b)
        for fixed in (FRAME, IMU, CRADLE, "Neck mount (U bracket on the shoulder-pitch servos)",
                      "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)"):
            if swept.BoundBox.intersect(shapes[fixed].BoundBox):
                assert overlap(swept, shapes[fixed]) < 1e-3, ("shell/adapter installation path", name, fixed)
        installation.append(name)
    print(f"PASS: belly fixings, four adapter and four IMU driver paths; IMU separation >= {imu_gap:.2f} mm.", flush=True)

    motion_report = None
    if motion:
        sys.path.insert(0, str(BASE / "checks"))
        import robot_model
        model = robot_model.Robot(robot)
        # The two colour solids have coincident curved interfaces. Boolean differences against the old
        # version can produce overlapping solids (even a larger volume than the minuend) and false clashes.
        # Test the valid current solids directly. The frame is unchanged; the cradle only loses material.
        changed = [(name, shapes[name]) for name in ("Torso shell", "Belly plate")]
        changed += [(name, envelope if name == ADAPTER else shapes[name]) for name in mounted]
        changed += rear_obstacles + list(extra_obstacles)
        added = [(name, s, *bounds(s)) for name, s in changed if s.Solids]
        part_corners = {}
        for name, p in parts.items():
            if p["group"] != "Torso":
                a, b = bounds(shapes[name]); part_corners[name] = a + signs * (b - a)
        failures, queries, joints = [], 0, []
        for joint in model.joints:
            if not any(t in joint.mj for t in ("hip_", "shoulder_pitch", "neck_")):
                continue
            groups = set(model.subtree(model.child_of_joint[joint.name]))
            origin, axis = np.asarray(joint.anchor), np.asarray(joint.mj_axis)
            axis = axis / np.linalg.norm(axis)
            skew = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
            for angle in np.linspace(*joint.range, 9):
                c, s = math.cos(float(angle)), math.sin(float(angle))
                rotation = c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * skew
                for name, p in parts.items():
                    if p["group"] not in groups:
                        continue
                    pts = (part_corners[name] - origin) @ rotation.T + origin
                    a, b = pts.min(axis=0), pts.max(axis=0)
                    candidates = [(n, shape) for n, shape, al, ah in added
                                  if np.all(b >= al - 1e-6) and np.all(a <= ah + 1e-6)]
                    if not candidates:
                        continue
                    moved = shapes[name].copy()
                    moved.rotate(mr.v(*origin), mr.v(*axis), math.degrees(float(angle)))
                    for fixed, shape in candidates:
                        volume = overlap(shape, moved); queries += 1
                        if volume > 1e-3:
                            failures.append(dict(joint=joint.mj, angle_rad=float(angle), added_part=fixed,
                                                 moving_part=name, volume_mm3=volume))
            joints.append(joint.mj)
            print(f"Focused samples: {joint.mj}", flush=True)
        pitch = next(j for j in model.joints if j.mj == "neck_pitch")
        head = shapes["Head shell"].copy()
        head.rotate(mr.v(*pitch.anchor), mr.v(*pitch.mj_axis), math.degrees(pitch.range[1]))
        gap = min(shapes[n].distToShape(head)[0] for n in ("Torso shell", "Belly plate"))
        assert gap >= .5, ("forward neck pitch clearance", gap)
        motion_report = dict(joints=joints, samples_per_joint=9, poses=len(joints) * 9,
                             exact_overlap_queries=queries, new_overlaps=failures,
                             geometry="current shell/belly and adapter solids; no coincident-surface differences",
                             forward_neck_pitch_deg=math.degrees(pitch.range[1]), head_to_rim_mm=gap)
        (out / "motion.json").write_text(json.dumps(motion_report, indent=2))
        assert not failures, f"{len(failures)} new overlaps; see {out / 'motion.json'}"

    (out / "step").mkdir(exist_ok=True)
    files = []
    for name in PRINTED:
        printable, size = on_bed(shapes[name])
        path = out / "step" / f"{stem(name)}.step"
        write_step(path, printable)
        restored = mr.Part.Shape(); restored.read(str(path))
        assert restored.isValid() and len(restored.Solids) == 1
        if not np.isclose(restored.Volume, printable.Volume, atol=1e-3, rtol=1e-7):
            assert printable.cut(restored).Volume < 1e-3, ("missing STEP material", name)
            assert restored.cut(printable).Volume < 1e-3, ("added STEP material", name)
        files.append(dict(part=name, file=str(path.relative_to(out)), size_mm=list(size)))
    combined, _ = on_bed(mr.Part.makeCompound([shapes[n] for n in ("Torso shell", "Belly plate")]))
    write_step(out / "step/Torso_shell_with_belly.step", combined)
    report = dict(source_build_key=mr.build_key(), adapter_mount="inside front belly, landscape",
                  adapter_bounds_mm=[lo.tolist(), hi.tolist()], adapter_board_mass_estimate_g=mr.BUS_MASS_G,
                  minimum_curved_wall_clearance_bound_mm=curved_wall_clearance,
                  minimum_imu_separation_bound_mm=imu_gap, lower_edge_to_front_lug_mm=float(lo[2] - front_lug_roof),
                  belly_center_z_mm=mr.BELLY_CENTER_Z, closed_neck_front_y_mm=mr.TORSO_NECK_FRONT_Y,
                  neck_pitch_range_deg=list(map(math.degrees, mr.JOINT_LIMITS["neck_pitch"])),
                  unchanged_servo_frames=19, unchanged_imu_frame_and_powerboard=not compact_rear,
                  unchanged_imu_pose=True, powerboard_front_y_mm=mr.PB_Y,
                  powerboard_components_to_shell_mm=power_components_gap,
                  fixings=fixings, driver_access=drivers, installation_sweep_mm=60, installation_parts=installation,
                  tie_eyes=2, rear_vents=91, motion=motion_report, print_files=files,
                  actual_pigtails_and_flexing_neck_route_validated=False)
    (out / "measurements.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print("PASS: belly adapter, IMU assembly access, motion and STEP round trips.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=OUT / "baseline.pkl")
    ap.add_argument("--static-only", action="store_true")
    args = ap.parse_args()
    verify(args.baseline, not args.static_only)
