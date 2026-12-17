"""Targeted measurements for half-depth cable tracks in the body frame, without a design-check runner.

Use Harambot CAD Python; --baseline is the pre-edit robot pickle.
Plug and bundle sizes are clearance assumptions pending physical measurement.
"""
import argparse
import itertools
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "analysis"))
import mico_robot as mr
from export_print_steps import on_bed, write_print_step
from verify_imu_chest import overlap

OUT = BASE / "out_frame_cable_recesses"
CRADLE = "Hip yaw cradle (and battery wall)"
FRAME = "Body frame (pelvis, chest)"
CABLE = "Cable hip yaw "


def bounds(shape):
    b = shape.optimalBoundingBox(False, False)
    return np.array((b.XMin, b.YMin, b.ZMin)), np.array((b.XMax, b.YMax, b.ZMax))


def rotation(joint, angle):
    axis = np.asarray(joint.mj_axis)
    axis = axis / np.linalg.norm(axis)
    a, b, c = axis
    skew = np.array(((0, -c, b), (c, 0, -a), (-b, a, 0)))
    co, si = math.cos(angle), math.sin(angle)
    R = co * np.eye(3) + (1 - co) * np.outer(axis, axis) + si * skew
    T = np.eye(4)
    T[:3, :3] = R
    anchor = np.asarray(joint.anchor)
    T[:3, 3] = anchor - R @ anchor
    return T


def rectangular_profiles(robot, frame):
    """A full-width corner probe distinguishes flat rectangular floors from half-round cuts."""
    rows = []
    for guide in robot.frame_cable_routes:
        sign = 1 if guide["side"] == "L" else -1
        x = sign * (abs(guide["socket"][0]) + mr.FRAME_CABLE_PLUG[0]
                    + mr.FRAME_CABLE_STRAIGHT - mr.FRAME_CABLE_BEND)
        half = mr.FRAME_CABLE_D / 2 + mr.FRAME_CABLE_CLEAR
        z = guide["plate_z"]
        void = mr.mk_box(x - half + .01, x + half - .01, 24.9, 25.1,
                         z + .01, z + mr.FRAME_CABLE_DEPTH - .01).shape
        assert overlap(void, frame) < 1e-3, (guide["side"], "track cross-section is not rectangular")
        rows.append(dict(side=guide["side"], width_mm=2 * half, depth_mm=mr.FRAME_CABLE_DEPTH))
    return rows


def motion(robot, parts, obstacles, baseline_blockers):
    sys.path.insert(0, str(BASE / "checks"))
    import robot_model
    model = robot_model.Robot(robot)
    joints = {j.mj: j for j in model.joints}
    poses = [{}]
    for joint in model.joints:
        poses += [{joint.mj: float(a)} for a in np.linspace(*joint.range, 9)]
    # Combined yaw/roll/pitch positions cover the channel's neighbouring hip assembly. Additional knee positions
    # cover a folded lower leg; repeated link transforms are only measured once.
    for side in ("left", "right"):
        names = [side + "_hip_" + s for s in ("yaw", "roll", "pitch")]
        grid = [np.linspace(*joints[n].range, count) for n, count in zip(names, (7, 5, 7))]
        poses += [dict(zip(names, map(float, values))) for values in itertools.product(*grid)]
        names += [side + "_knee"]
        grid = [np.linspace(*joints[n].range, count) for n, count in zip(names, (5, 3, 5, 3))]
        poses += [dict(zip(names, map(float, values))) for values in itertools.product(*grid)]

    signs = np.array(list(itertools.product((0, 1), repeat=3)))
    groups = {}
    for name, p in parts.items():
        if p["group"] != "Torso":
            groups.setdefault(p["group"], []).append((name, p["body"].shape))
    corners = {}
    for group, items in groups.items():
        bb = [bounds(sh) for _, sh in items]
        corners[group] = np.array([lo + signs * (hi - lo) for lo, hi in bb])
    fixed = [(name, sh, *bounds(sh)) for name, sh in obstacles]
    seen, group_blockers, failures, baseline_blocked, queries, min_gap = set(), {}, [], [], 0, math.inf
    start = time.monotonic()
    for index, pose in enumerate(poses):
        assert time.monotonic() - start < 600, "motion measurement exceeded its 10 min cap"
        transforms = {"Torso": np.eye(4)}
        for group, parent in model.parent.items():
            if parent is not None:
                pg, joint = parent
                transforms[group] = transforms[pg] @ rotation(joint, pose.get(joint.mj, 0))
        for group, items in groups.items():
            T = transforms[group]
            key = (group, tuple(np.round(T, 9).ravel()))
            if key in seen:
                continue
            seen.add(key)
            moved_corners = corners[group] @ T[:3, :3].T + T[:3, 3]
            lo, hi = moved_corners.min(axis=1), moved_corners.max(axis=1)
            for fixed_name, fixed_shape, fl, fh in fixed:
                candidates = np.flatnonzero(np.all(hi >= fl - .5, axis=1) & np.all(lo <= fh + .5, axis=1))
                for k in candidates:
                    name, shape = items[k]
                    moved = shape.copy()
                    moved.transformShape(mr.Matrix(*T.ravel()))
                    volume = overlap(fixed_shape, moved)
                    queries += 1
                    if volume > 1e-3:
                        hit = dict(pose=pose, fixed=fixed_name, moving=name, overlap_mm3=volume)
                        blocked = [(bn, overlap(moved, bs)) for bn, bs in baseline_blockers
                                   if moved.BoundBox.intersect(bs.BoundBox)]
                        blocked = [(bn, vol) for bn, vol in blocked if vol > 1e-3]
                        if not blocked:
                            # An ankle screw cannot reach a pose when the foot it is attached to already passes
                            # through the old torso. Establish this from the rest of that same rigid link.
                            if key not in group_blockers:
                                group_blockers[key] = []
                                for member_name, member in items:
                                    member = member.copy()
                                    member.transformShape(mr.Matrix(*T.ravel()))
                                    for bn, bs in baseline_blockers:
                                        if member.BoundBox.intersect(bs.BoundBox):
                                            vol = overlap(member, bs)
                                            if vol > 1e-3:
                                                group_blockers[key].append((member_name + " against " + bn, vol))
                                    if group_blockers[key]:
                                        break
                            blocked = group_blockers[key]
                        if blocked:
                            # A folded foot passing through the old pelvis/backpack is already an impossible
                            # pose. Keep the evidence; do not count it as newly lost cable clearance.
                            baseline_blocked.append(dict(hit, existing_body_overlaps_mm3=blocked))
                        else:
                            failures.append(hit)
                    else:
                        min_gap = min(min_gap, fixed_shape.distToShape(moved)[0])
        if failures or index % 100 == 0:
            print(f"Motion {index + 1}/{len(poses)} poses, {queries} exact pairs, {len(failures)} overlaps", flush=True)
        if failures:
            break
    report = dict(poses=len(poses), completed_poses=index + 1, unique_link_transforms=len(seen),
                  exact_pairs=queries, minimum_measured_gap_mm=None if math.isinf(min_gap) else min_gap,
                  seconds=time.monotonic() - start, overlaps=failures,
                  overlaps_in_already_blocked_poses=baseline_blocked)
    (OUT / "motion.json").write_text(json.dumps(report, indent=2))
    assert not failures, f"motion interference; see {OUT / 'motion.json'}"
    return report


def verify(baseline, do_motion=True):
    OUT.mkdir(exist_ok=True)
    source_key = mr.build_key()
    robot = mr.build()
    print("Loaded CAD; measuring the frame recesses.", flush=True)
    parts = {p["name"]: p for p in robot.parts if not p["body"].deleted}
    shapes = {n: p["body"].shape for n, p in parts.items()}
    with baseline.open("rb") as f:
        before = pickle.load(f)
    old = {p["name"]: p for p in before.parts if not p["body"].deleted}
    frame, cradle = shapes[FRAME], shapes[CRADLE]
    assert frame.isValid() and len(frame.Solids) == 1
    assert cradle.isValid() and len(cradle.Solids) == 1
    assert abs(cradle.cut(old[CRADLE]["body"].shape).Volume) < 1e-3
    assert abs(old[CRADLE]["body"].shape.cut(cradle).Volume) < 1e-3, "cradle changed"
    assert abs(frame.cut(old[FRAME]["body"].shape).Volume) < 1e-3, "frame gained material"
    removed = old[FRAME]["body"].shape.cut(frame)
    plate_z = robot.frame_cable_routes[0]["plate_z"]
    roof = old[FRAME]["body"].shape.common(mr.mk_box(-100, 100, -100, 100,
                            plate_z + mr.FRAME_CABLE_DEPTH + .001, plate_z + 3.001).shape)
    assert abs(roof.cut(frame).Volume) < 1e-3, "remaining plate roof was cut"
    _, removed_hi = bounds(removed)
    assert removed_hi[2] <= plate_z + mr.FRAME_CABLE_DEPTH + 1e-5
    for sid, servo in robot.servos.items():
        assert np.allclose(servo["frame"].A, before.servos[sid]["frame"].A, atol=1e-9, rtol=0), sid
    print("PASS: frame only loses material below half-depth; continuous 1.5 mm roof; cradle and servo frames unchanged.", flush=True)

    obstacles = [(n, sh) for n, sh in shapes.items() if n.startswith(CABLE)]
    clashes = []
    for label, shape in obstacles:
        assert shape.isValid() and len(shape.Solids) == 1
        for name, sh in shapes.items():
            if name == label:
                continue
            if shape.BoundBox.intersect(sh.BoundBox):
                volume = overlap(shape, sh)
                if volume > 1e-3:
                    clashes.append((label, name, volume))
    assert not clashes, clashes
    profiles = rectangular_profiles(robot, frame)
    guides, roof_thickness = [], []
    for guide in robot.frame_cable_routes:
        side, cable, plug = guide["side"], guide["cable"].shape, guide["plug"]
        gap = cable.distToShape(frame)[0]
        assert gap >= mr.FRAME_CABLE_CLEAR - .001, (side, "recess cable clearance", gap)
        for distance in (0, 1, 2, 3):
            moved = plug.copy()
            moved.translate(mr.v((1 if side == "L" else -1) * distance, 0, 0))
            for host in (frame, cradle):
                assert overlap(moved, host) < 1e-3, (side, "plug insertion", distance)
        assert overlap(plug, cable) < 1e-3
        radii = []
        trace_points = []
        for edge in guide["wire"].Edges:
            curve = edge._curve()
            if curve.GetType() == GeomAbs_Circle:
                radii.append(curve.Circle().Radius())
            else:
                assert curve.GetType() == GeomAbs_Line
                mid = edge.valueAt((edge.FirstParameter + edge.LastParameter) / 2)
                if abs(mid.z - guide["track_z"]) < 1e-6 and mid.y > 18 and mid.y < 30:
                    trace_points.append(mid)
        assert min(radii) >= mr.FRAME_CABLE_BEND - 1e-6
        for point in trace_points:
            probe = mr.mk_cyl(mr.v(point.x, point.y, plate_z - .1), mr.v(point.x, point.y, plate_z + 3.1), .1).shape
            lo, hi = bounds(probe.common(frame))
            thickness = float(hi[2] - lo[2])
            assert 1.49 <= thickness <= 1.52, (side, thickness)
            roof_thickness.append(thickness)
        section = cable.common(mr.mk_box(-50, 50, mr.BP_PART_Y, mr.BP_PART_Y + .05, 150, 190).shape)
        lo, hi = bounds(section)
        assert lo[0] >= guide["slot_x"] - 4 + .5 and hi[0] <= guide["slot_x"] + 4 - .5
        assert hi[2] <= mr.BP_BOTTOM_Z + mr.HIP_YAW_LIFT + mr.BP_WALL + mr.BP_FLOOR_SLIT_H
        guides.append(dict(side=side, length_mm=guide["wire"].Length, minimum_bend_radius_mm=min(radii),
                           frame_clearance_mm=gap, slot_x_mm=guide["slot_x"], socket_mm=guide["socket"]))
        obstacles.append((f"Nominal plug {side}", plug))
    print("PASS: two recessed cable tracks, 0.2 mm cable space, 3.5 mm bends, 3 mm plug insertion, clear floor-slot entries.", flush=True)

    seats = []
    for name, part in parts.items():
        if not name.startswith("Screw shell lug "):
            continue
        seat = mr.v(*part["meta"]["head_at"])
        protected = mr.mk_cyl(seat, seat + mr.v(0, 0, 3), mr.FRAME_CABLE_SEAT_R).shape
        kept = old[FRAME]["body"].shape.common(protected)
        assert abs(kept.cut(frame).Volume) < 1e-3, ("shell screw seat thinned", name)
        driver = mr.mk_cyl(seat - mr.v(0, 0, 1.31), seat - mr.v(0, 0, 25), 1.5).shape
        for label, shape in obstacles:
            assert overlap(driver, shape) < 1e-3, ("driver touches cable", name, label)
        seats.append(name)
    print(f"PASS: {len(seats)} original shell screw seats retain full material; cables clear the screwdriver paths.", flush=True)
    blockers = [(n, old[n]["body"].shape) for n in (FRAME, CRADLE, "Backpack", "Torso shell")]
    motion_report = motion(robot, parts, obstacles, blockers) if do_motion else None

    step_dir = OUT / "step"
    step_dir.mkdir(exist_ok=True)
    printable, size = on_bed(frame)
    path = step_dir / "Body_frame_with_cable_recesses.step"
    write_print_step(path, printable)
    assert max(size[:2]) <= 256 and size[2] <= 250
    report = dict(source_build_key=source_key, cradle_material_unchanged=True, original_plate_thickness_mm=3,
                  recess_depth_mm=mr.FRAME_CABLE_DEPTH, minimum_roof_mm=3 - mr.FRAME_CABLE_DEPTH,
                  measured_roof_mm=roof_thickness, removed_frame_volume_mm3=removed.Volume,
                  guides=guides, rectangular_profiles=profiles, motion=motion_report, full_thickness_shell_screw_seats=len(seats),
                  plug_envelope_mm=mr.FRAME_CABLE_PLUG, cable_diameter_mm=mr.FRAME_CABLE_D,
                  physical_plug_and_wire_dimensions_unmeasured=True, print_step=str(path.relative_to(OUT)))
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print("PASS: frame cable recesses, intact roof and screw seats, unchanged cradle, cable fit, motion and STEP round trip.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--static-only", action="store_true")
    args = parser.parse_args()
    verify(args.baseline, not args.static_only)
