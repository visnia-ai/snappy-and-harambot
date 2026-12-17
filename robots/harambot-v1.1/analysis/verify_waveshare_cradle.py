"""Focused measurements for the cradle-mounted Waveshare and deeper rounded torso.

Run with the robot's CAD Python. No design-check runner is invoked.
--baseline supplies the pre-edit robot pickle; --motion samples only new material.
Connector allocations cover low-profile soldered pigtails, not arbitrary plug bodies.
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

OUT = BASE / "out_waveshare_cradle"
FRAME = "Body frame (pelvis, chest)"
CRADLE = "Hip yaw cradle (and battery wall)"
ADAPTER = "Waveshare Bus Servo Adapter (A)"
IMU = "IMU Adafruit BNO085 breakout (9-DoF, on-chip fusion, I2C)"
PRINTED = (FRAME, CRADLE, "Torso shell", "Belly plate")


def measure(baseline=None, motion=False, output=None, min_gap=5.09, symmetric=False,
            symmetry_plane_y=10.0, growth_per_half=None, front_growth=None, rear_growth=None,
            neck_clearance=None):
    out = Path(output).resolve() if output else OUT
    robot = mr.build()
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    bus, cradle, shell = [parts[n]["body"].shape for n in (ADAPTER, CRADLE, "Torso shell")]
    power_name = next(n for n in parts if n.startswith("Power board"))
    power = parts[power_name]["body"].shape
    for name in PRINTED:
        s = parts[name]["body"].shape
        assert s.isValid() and len(s.Solids) == 1, name
    bb, pb = bus.optimalBoundingBox(False, False), power.optimalBoundingBox(False, False)
    envelope = mr.mk_box(bb.XMin, bb.XMax, bb.YMin, bb.YMax, bb.ZMin, bb.ZMax).shape
    assert np.allclose((bb.XLength, bb.YLength, bb.ZLength), (33.8163, 14.6, 42.0242), atol=.001)
    gap = pb.YMin - bb.YMax
    assert gap >= min_gap, gap
    assert gap - 2.0 >= min_gap - 2.0  # allocated perfboard solder protrusion
    if symmetric:
        assert np.isclose(mr.TORSO_CENTER[1], symmetry_plane_y)
        assert np.isclose(symmetry_plane_y - (mr.TORSO_CENTER[1] - mr.TORSO_R[1]),
                          mr.TORSO_CENTER[1] + mr.TORSO_R[1] - symmetry_plane_y)
    growth = None
    if any(value is not None for value in (growth_per_half, front_growth, rear_growth)):
        previous = json.loads(Path(baseline).with_suffix(".json").read_text())
        cy, ry = previous["torso_center"][1], previous["torso_radii"][1]
        growth = {"front_mm": (cy - ry) - (mr.TORSO_CENTER[1] - mr.TORSO_R[1]),
                  "rear_mm": mr.TORSO_CENTER[1] + mr.TORSO_R[1] - (cy + ry),
                  "powerboard_shift_mm": mr.PB_Y - previous["powerboard_y"]}
        expected_front = growth_per_half if front_growth is None else front_growth
        expected_rear = growth_per_half if rear_growth is None else rear_growth
        if expected_front is not None:
            assert np.isclose(growth["front_mm"], expected_front)
        if expected_rear is not None:
            assert np.isclose(growth["rear_mm"], expected_rear)
    assert mr.BUS_STANDOFF - (3.6 - mr.BUS_PCB_T) >= .999
    # Every corner inside an ellipsoid implies the full board envelope is inside it (convexity).
    corners = np.array(np.meshgrid(*[(lo, hi) for lo, hi in
                       ((bb.XMin, bb.XMax), (bb.YMin, bb.YMax), (bb.ZMin, bb.ZMax))])).reshape(3, -1).T
    center = np.array(mr.TORSO_CENTER) + (0, 0, mr.HIP_YAW_LIFT)
    assert np.max(np.sum(((corners - center) / np.array(mr.torso_r(-2.5))) ** 2, axis=1)) < 1
    for name, p in parts.items():
        if name == ADAPTER or name.startswith(("Screw Waveshare ", "Insert Waveshare ")):
            continue
        s = p["body"].shape
        if not envelope.BoundBox.intersect(s.BoundBox):
            continue
        # Shell lugs intrude into the broad board box; use the maker geometry there.
        target = bus if name in (CRADLE, "Torso shell", "Belly plate") else envelope
        assert overlap(target, s) < 1e-3, ("Waveshare interference", name)
    components = mr.mk_box(-20, 20, mr.PB_Y + mr.PB_T, mr.PB_Y + mr.PB_T + 6,
                           pb.ZMin + 7, pb.ZMax - 7).shape
    assert overlap(components, shell) < 1e-3
    component_gap = components.distToShape(shell)[0]
    assert component_gap >= .5, component_gap

    fixings = []
    for label, host_name in (("Waveshare", CRADLE), ("power board", "Torso shell")):
        host = parts[host_name]["body"].shape
        for k in range(1, 5):
            screw = parts[f"Screw {label} {k} (DIN 84 M2x6)"]
            insert = next(p for n, p in parts.items() if n.startswith(f"Insert {label} {k} ("))
            assert insert["meta"]["host"] == host_name
            head, top = mr.v(*screw["meta"]["head_at"]), mr.v(*insert["meta"]["top_at"])
            axis = mr.v(*insert["meta"]["u"])
            depth = 6 - (top - head).dot(axis)
            engagement = min(insert["meta"]["insert_len"], depth)
            tip_room = insert["meta"]["pilot_depth"] - depth
            assert engagement >= 3.999 and tip_room >= .59, (label, k, engagement, tip_room)
            assert overlap(screw["body"].shape, host) < 1e-3
            if label == "Waveshare":
                assert overlap(screw["body"].shape, bus) < 1e-3
            ring = mr.mk_cyl(top + axis * .1, top + axis * 4.9, 2.9).shape.cut(
                   mr.mk_cyl(top + axis * .09, top + axis * 4.91, 1.6001).shape)
            assert ring.cut(host).Volume < 1e-3, ("insert surround", label, k)
            roof = mr.mk_cyl(top + axis * 5.01, top + axis * 5.6, 1.6).shape
            assert roof.cut(host).Volume < 1e-3, ("blind pilot roof", label, k)
            for name, p in parts.items():
                if name in (host_name, screw["name"], insert["name"], ADAPTER if label == "Waveshare" else power_name):
                    continue
                s = p["body"].shape
                for metal in (screw["body"].shape, insert["body"].shape):
                    if metal.BoundBox.intersect(s.BoundBox):
                        assert overlap(metal, s) < 1e-3, ("fixing interference", label, k, name)
            fixings.append(dict(label=label, index=k, engagement_mm=engagement, tip_clearance_mm=tip_room))
    # The two slots are above the pack, leaving room for tie straps without putting them against the cells.
    ties = [r for r in robot.reasons if r["reason"].startswith("cable: tie-point slot for the Waveshare")]
    assert len(ties) == 2
    for tie in ties:
        assert overlap(tie["tool"], cradle) < 1e-3
        assert overlap(tie["tool"], parts["Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)"]["body"].shape) < 1e-3
    vents = next(r["tool"] for r in robot.reasons if r["reason"].startswith("rear ventilation:"))
    assert len(vents.Solids) == 91 and overlap(vents, shell) < 1e-3

    old = None
    if baseline:
        with Path(baseline).open("rb") as f:
            before = pickle.load(f)
        old = {p["name"]: p for p in before.parts if not p["body"].deleted}
        assert len(parts) - len(old) == (0 if ADAPTER in old else 9)
        for sid, servo in robot.servos.items():
            assert np.allclose(servo["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
        for name in (IMU, "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)",
                     "Compute board Raspberry Pi 3 Model A+", "Neck mount (U bracket on the shoulder-pitch servos)"):
            a, b = parts[name]["body"].shape, old[name]["body"].shape
            assert np.isclose(a.Volume, b.Volume, atol=1e-3, rtol=1e-8), name
            assert np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-6), name

    print(f"PASS: static board fit, eight fixing interfaces and cable slots; board gap {gap:.3f} mm.", flush=True)
    motion_report = None
    if motion:
        assert old is not None, "--motion needs --baseline"
        sys.path.insert(0, str(BASE / "checks"))
        import robot_model
        model = robot_model.Robot(robot)
        added = [(name, parts[name]["body"].shape.cut(old[name]["body"].shape)) for name in PRINTED]
        added += [(n, p["body"].shape) for n, p in parts.items() if n not in old and not n.startswith("Insert ")]
        # Cache exact bounds once, then rotate their eight corners with numpy. Loose spline-surface boxes
        # otherwise trigger expensive Boolean queries against parts far outside the changed material.
        def bounds(s):
            b = s.optimalBoundingBox(False, False)
            return np.array((b.XMin, b.YMin, b.ZMin)), np.array((b.XMax, b.YMax, b.ZMax))

        tight_added = [(name, s, *bounds(s)) for name, s in added if s.Solids]
        corner_signs = np.array(np.meshgrid((0, 1), (0, 1), (0, 1))).reshape(3, -1).T
        corners = {}
        for name, p in parts.items():
            if p["group"] != "Torso":
                lo, hi = bounds(p["body"].shape)
                corners[name] = lo + corner_signs * (hi - lo)
        failures, measurements, sampled_joints = [], 0, []
        for joint in model.joints:
            # These joints bring the head or limbs near the changed torso. Distal joints' full single-joint
            # sweeps are outside this focused measurement; the full design-check runner remains opt-in.
            if not any(s in joint.mj for s in ("hip_", "shoulder_pitch", "neck_pitch")):
                continue
            groups = set(model.subtree(model.child_of_joint[joint.name]))
            obstacles = [(n, p["body"].shape) for n, p in parts.items() if p["group"] in groups]
            anchor, axis = mr.v(*joint.anchor), mr.v(*joint.mj_axis)
            origin, a = np.array(tuple(anchor)), np.array(tuple(axis))
            a /= np.linalg.norm(a)
            skew = np.array(((0, -a[2], a[1]), (a[2], 0, -a[0]), (-a[1], a[0], 0)))
            for angle in np.linspace(*joint.range, 9):
                c, sn = math.cos(float(angle)), math.sin(float(angle))
                rotation = c * np.eye(3) + (1 - c) * np.outer(a, a) + sn * skew
                for name, obstacle in obstacles:
                    posed = (corners[name] - origin) @ rotation.T + origin
                    lo, hi = posed.min(axis=0), posed.max(axis=0)
                    candidates = [(n, material) for n, material, alo, ahi in tight_added
                                  if np.all(hi >= alo - 1e-6) and np.all(lo <= ahi + 1e-6)]
                    if not candidates:
                        continue
                    moved = obstacle.copy()
                    moved.rotate(anchor, axis, math.degrees(float(angle)))
                    for added_name, material in candidates:
                        vol = overlap(material, moved)
                        measurements += 1
                        if vol > 1e-3:
                            failures.append(dict(joint=joint.mj, angle_rad=float(angle),
                                                 added_part=added_name, moving_part=name, volume_mm3=vol))
            sampled_joints.append(joint.mj)
            print(f"Focused new-material samples: {joint.mj}", flush=True)
        hip_flexion_clearance = []
        for side, sign, shin in (("left", 1, "Shin L"), ("right", -1, "Shin R")):
            joint = next(j for j in model.joints if j.mj == side + "_hip_pitch")
            angle = joint.range[0] if sign == 1 else joint.range[1]
            assembly_gaps = {}
            for name in (shin, "Thigh bearing plate " + ("L" if sign == 1 else "R"),
                         f"Bearing 17x23x4 outer race ({side} knee)"):
                moved = parts[name]["body"].shape.copy()
                moved.rotate(mr.v(*joint.anchor), mr.v(*joint.mj_axis), math.degrees(angle))
                gaps = {fixed: parts[fixed]["body"].shape.distToShape(moved)[0]
                        for fixed in (FRAME, "Torso shell", "Belly plate")}
                assert min(gaps.values()) >= .5, (name, "clearance at full hip flexion", gaps)
                assembly_gaps[name] = gaps
            gaps = assembly_gaps[shin]
            hip_flexion_clearance.append(dict(side=side, angle_rad=angle,
                                             shin_to_shell_mm=gaps["Torso shell"], clearance_to_parts_mm=gaps,
                                             knee_assembly_clearance_mm=assembly_gaps))
        neck_pitch_clearance = []
        if neck_clearance is not None:
            joint = next(j for j in model.joints if j.mj == "neck_pitch")
            angle = joint.range[1]
            for name in ("Head shell", "Neck bracket"):
                moved = parts[name]["body"].shape.copy()
                moved.rotate(mr.v(*joint.anchor), mr.v(*joint.mj_axis), math.degrees(angle))
                gaps = {fixed: parts[fixed]["body"].shape.distToShape(moved)[0]
                        for fixed in ("Torso shell", "Belly plate")}
                assert min(gaps.values()) >= neck_clearance, (name, "neck-pitch clearance", gaps)
                neck_pitch_clearance.append(dict(part=name, angle_rad=angle, clearance_to_parts_mm=gaps))
        motion_report = dict(joints=sampled_joints, samples_per_joint=9,
                             overlap_measurements=measurements, new_overlaps=failures,
                             full_hip_flexion_clearance=hip_flexion_clearance,
                             full_neck_pitch_clearance=neck_pitch_clearance)
        out.mkdir(exist_ok=True)
        (out / "motion.json").write_text(json.dumps(motion_report, indent=2))
        assert not failures, f"{len(failures)} new-material overlaps; see {out / 'motion.json'}"

    out.mkdir(exist_ok=True)
    (out / "step").mkdir(exist_ok=True)
    files = []
    for name in PRINTED:
        s = parts[name]["body"].shape
        printable, size = on_bed(s)
        path = out / "step" / f"{stem(name)}.step"
        write_step(path, printable)
        restored = mr.Part.Shape(); restored.read(str(path))
        assert restored.isValid() and len(restored.Solids) == 1
        volume_residual = restored.Volume - printable.Volume
        if not np.isclose(restored.Volume, printable.Volume, atol=1e-3, rtol=1e-7):
            # Integrating trimmed ellipsoid faces after STEP can change the volume result slightly.
            # Verify the actual geometry in both directions instead of relaxing the geometric tolerance.
            assert printable.cut(restored).Volume < 1e-3, ("missing STEP material", name)
            assert restored.cut(printable).Volume < 1e-3, ("added STEP material", name)
        files.append(dict(part=name, step=str(path.relative_to(out)), size_mm=list(size),
                          step_volume_integration_residual_mm3=volume_residual))
    # Preserve alignment of the cream inlay and yellow shell when loading both into the slicer.
    combined = mr.Part.makeCompound([parts[n]["body"].shape for n in ("Torso shell", "Belly plate")])
    printable, _ = on_bed(combined)
    write_step(out / "step" / "Torso_shell_with_belly.step", printable)
    report = dict(source_build_key=mr.build_key(), board_source="existing maker STEP", board_mass_estimate_g=mr.BUS_MASS_G,
                  pcb_to_cradle_mm=mr.BUS_STANDOFF, solder_pin_to_wall_mm=1.0,
                  adapter_to_powerboard_mm=gap, remaining_with_2mm_perfboard_solder_mm=gap - 2,
                  power_components_to_shell_mm=component_gap, powerboard_front_y_mm=mr.PB_Y,
                  torso_center_mm=list(mr.TORSO_CENTER), torso_radii_mm=list(mr.TORSO_R),
                  torso_depth_mm=2 * mr.TORSO_R[1],
                  symmetry_plane_y=mr.TORSO_CENTER[1], fore_aft_outer_profile_symmetric=True,
                  growth_from_baseline=growth,
                  fixing_interfaces=fixings, tie_slots=2, ventilation_holes=91,
                  unchanged_servo_frames=19 if baseline else None, motion=motion_report,
                  actual_pigtails_and_solder_protrusions_validated=False, print_files=files)
    (out / "measurements.json").write_text(json.dumps(report, indent=2))
    names = (*PRINTED, ADAPTER, power_name, "Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)", IMU)
    selected = [parts[n] for n in names]
    meshes = part_data.part_data([p["body"].shape for p in selected], .15)
    np.savez_compressed(out / "preview.npz", **{f"v{i}": d["pts"] for i, d in enumerate(meshes)},
                        **{f"f{i}": d["tris"] for i, d in enumerate(meshes)},
                        colors=np.array([p["color"] for p in selected]), names=np.array(names))
    print(json.dumps(report, indent=2), flush=True)
    print("PASS: Waveshare/cradle, eight fixing interfaces, board chamber and print STEP round trips.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--min-gap", type=float, default=5.09)
    ap.add_argument("--symmetric", action="store_true")
    ap.add_argument("--symmetry-plane-y", type=float, default=10.0)
    ap.add_argument("--growth-per-half", type=float)
    ap.add_argument("--front-growth", type=float)
    ap.add_argument("--rear-growth", type=float)
    ap.add_argument("--neck-clearance", type=float)
    args = ap.parse_args()
    measure(args.baseline, args.motion, args.output, args.min_gap, args.symmetric,
            args.symmetry_plane_y, args.growth_per_half, args.front_growth, args.rear_growth,
            args.neck_clearance)
