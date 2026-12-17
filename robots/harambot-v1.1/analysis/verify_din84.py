"""Focused measurements for the DIN 84 revision; no design-check runner is used.

Run with this robot's CAD Python. --baseline is the pre-edit exact robot pickle.
Measures screw engagement, tip room, head seating, material clashes, axle fits,
insert support, and preservation of the servo hardware and board locations.
"""
from pathlib import Path
import argparse
import collections
import json
import math
import pickle
import re
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
import din84_hardware as dh
from analysis.verify_rollerblades import measure_geometry as measure_skates


def boxes_meet(a, b):
    return a.BoundBox.intersect(b.BoundBox)


def overlap_part(shape, part):
    # Imported electronics are compounds of overlapping PCB/copper/mask solids.
    # A Boolean on that entire compound can cancel otherwise real intersections.
    return overlap_shapes(shape, part['body'].shape)


def overlap_shapes(a, b):
    aa = [(s, s.BoundBox) for s in a.Solids]
    bb = [(s, s.BoundBox) for s in b.Solids]
    return sum(sa.common(sb).Volume for sa, ba in aa for sb, bc in bb if ba.intersect(bc))


def axis_extent(shape, head, axis):
    points = np.array([tuple(v.Point) for v in shape.Vertexes])
    stations = (points - np.array(tuple(head))) @ np.array(tuple(axis))
    return float(stations.min()), float(stations.max())


def servo_screw(name):
    return bool(re.match(r"^Screw J\d+ (?:case [FB]\d+|(?:drive|idler) horn \d+) \(", name))


def measure(baseline=None, motion=False):
    print('Measurement process', __import__('os').getpid(), flush=True)
    robot = mr.build()
    source_build_key = mr.build_key()
    parts = {p['name']: p for p in robot.parts if not p['body'].deleted}
    failures, rows, motion_summary = [], [], None

    def require(ok, message):
        if not ok:
            failures.append(message)
            print('FAIL:', message, flush=True)

    require(len(parts) == sum(not p['body'].deleted for p in robot.parts), 'duplicate CAD part names')

    for p in parts.values():
        s = p['body'].shape
        require(s.isValid() and (p['multi'] or len(s.Solids) == 1), f"invalid part: {p['name']}")

    inventory = collections.Counter()
    for name, screw in parts.items():
        if not name.startswith('Screw ') or servo_screw(name):
            continue
        m, shape = screw['meta'], screw['body'].shape
        inventory[m['std']] += 1
        require(m['std'] in {f'DIN 84 M2x{n}' for n in dh.LENGTHS}, f'non-standard fixing: {name}')
        head, axis, length = mr.v(*m['head_at']), mr.v(*m['u']), m['L']
        lo, hi = axis_extent(shape, head, axis)
        require(abs(lo + dh.M2['k']) < 1e-5 and abs(hi - length) < 1e-5, f'screw length/head: {name}')
        label = name[6:].rsplit(' (', 1)[0]
        anchors = [p for n, p in parts.items() if n.startswith('Insert ' + label + ' (')]
        require(len(anchors) == 1, f'no unique insert: {name}')
        if len(anchors) != 1:
            continue
        anchor = anchors[0]
        am = anchor['meta']
        top = mr.v(*am['top_at'])
        start = (top - head).dot(axis)
        engagement = min(length - start, am['insert_len'])
        clearance = am['pilot_depth'] - (length - start)
        require(engagement >= 2.7 - 1e-5, f'insert engagement {engagement:g}: {name}')
        require(clearance >= 0.5 - 1e-5, f'tip clearance {clearance:g}: {name}')
        # A thin annulus immediately below the actual head measures its bearing
        # support, including the larger clearance holes in the bought PCBs.
        outer = mr.mk_cyl(head, head + axis * .02, dh.M2['dk'] / 2 - .05).shape
        inner = mr.mk_cyl(head - axis * .01, head + axis * .03, 1.2).shape
        seat = outer.cut(inner)
        contact = 0.
        for other in parts.values():
            if other is screw or other is anchor or other['name'].startswith(('Screw ', 'Insert ')):
                continue
            candidate = other['body'].shape
            if boxes_meet(shape, candidate):
                overlap = overlap_part(shape, other)
                require(overlap < 1e-4, f"screw clash {overlap:.5f} mm3: {name} / {other['name']}")
            if boxes_meet(seat, candidate):
                contact += overlap_part(seat, other)
        ratio = contact / seat.Volume
        require(ratio >= .5, f'head bearing fraction {ratio:g}: {name}')
        # Full 1.3 mm radial wall around the 3.2 mm insert pilot, at mid-depth.
        host_name = am.get('host') or ('Head frame' if label.startswith('head shell ') else None)
        if host_name:
            shell = mr.mk_cyl(top + axis * 1, top + axis * 3.5, 2.9).shape.cut(
                mr.mk_cyl(top + axis * .99, top + axis * 3.51, 1.6001).shape)
            support = shell.common(parts[host_name]['body'].shape).Volume / shell.Volume
            require(support >= .995, f'insert surrounding wall fraction {support:g}: {name}')
        rows.append(dict(screw=name, engagement_mm=engagement, tip_clearance_mm=clearance,
                         head_bearing_fraction=ratio))
    print('Body non-servo screws:', dict(inventory), flush=True)

    for k in (1, 2):
        lower = parts[f'Screw Pi lower {k} (DIN 84 M2x6)']['meta']
        upper = parts[f'Screw bonnet {k} (DIN 84 M2x6)']['meta']
        tip_a = mr.v(*lower['head_at']) + mr.v(*lower['u'])*lower['L']
        tip_b = mr.v(*upper['head_at']) + mr.v(*upper['u'])*upper['L']
        gap = (tip_b-tip_a).dot(mr.v(*lower['u']))
        require(gap >= 1.5, f'opposing Pi/bonnet screw tips: post {k}, gap {gap:g}')

    carrier = parts['Pi and bonnet carrier']['body'].shape
    for name, p in parts.items():
        if name == 'Pi and bonnet carrier' or name.startswith(('Screw ', 'Insert ')):
            continue
        if boxes_meet(carrier, p['body'].shape):
            vol = overlap_part(carrier, p)
            require(vol < 1e-4, f'carrier clash {vol:g} mm3 with {name}')

    unchanged = 0
    if baseline:
        with Path(baseline).open('rb') as f:
            before = pickle.load(f)
        old = {p['name']: p for p in before.parts if not p['body'].deleted}
        # Older case fasteners reused B1/B2 labels for different physical corners.
        # Compare all fixings by their actual seats, not the formerly duplicated labels.
        def fixing_key(p):
            return (re.match(r'^Screw J(\d+)', p['name'])[1],
                    tuple(np.round(p['meta']['head_at'], 7)), tuple(np.round(p['meta']['u'], 7)))
        original_screws = {fixing_key(p): p for p in before.parts if servo_screw(p['name'])}
        current_screws = {fixing_key(p): p for p in parts.values() if servo_screw(p['name'])}
        require(original_screws.keys() == current_screws.keys(), 'servo screw inventory changed')
        for key in original_screws.keys() & current_screws.keys():
            p, prior = current_screws[key], original_screws[key]
            for key in ('d', 'L', 'dk', 'k', 'head_at', 'u'):
                require(np.allclose(p['meta'][key], prior['meta'][key], atol=1e-9, rtol=0),
                        f"servo fixing changed: {p['name']} / {key}")
            unchanged += 1
        for sid, servo in robot.servos.items():
            require(np.allclose(servo['frame'].A, before.servos[sid]['frame'].A, atol=1e-9, rtol=0),
                    f'servo frame moved: {sid}')
        for name in parts:
            if name.startswith(('Servo ', 'Horn ', 'Compute board ', 'Compute bonnet ')):
                a, b = parts[name]['body'].shape, old[name]['body'].shape
                require(abs(a.Volume-b.Volume) < 1e-6 and
                        np.allclose(tuple(a.CenterOfMass), tuple(b.CenterOfMass), atol=1e-8, rtol=0),
                        f'servo/horn/PCB changed: {name}')
        print(f'{unchanged} servo mounting screws, all servo frames and both board positions preserved.', flush=True)
        added = []
        for name, p in parts.items():
            if name.startswith(mr.BOUGHT_PREFIXES):
                continue
            current = p['body'].shape
            if name == 'Head shell':
                # Measure the four actual Pi-post regions directly. Subtracting
                # two independently rounded spherical shells produces numerical
                # sheets on coincident faces and is both slow and ill-conditioned.
                # The external shell envelope is unchanged by this revision.
                regions = []
                for insert in parts.values():
                    im = insert['meta']
                    if insert['name'].startswith('Insert Pi') and im.get('host') == name:
                        t, u = mr.v(*im['top_at']), mr.v(*im['u'])
                        region = mr.mk_cyl(t-u*.01, t+u*35, 3.1).shape
                        regions += current.common(region).Solids
                current = mr.Part.makeCompound(regions)
            elif name in old:
                prior = old[name]['body'].shape
                if abs(current.Volume-prior.Volume) < 1e-6 and np.allclose(
                        tuple(current.CenterOfMass), tuple(prior.CenterOfMass), atol=1e-8, rtol=0):
                    continue
                current = current.cut(prior)
            solids = [s for s in current.Solids if s.Volume >= 1e-3]
            if not solids:
                continue
            current = mr.Part.makeCompound(solids)
            if current.Volume < 1e-4:
                continue
            added.append((name, p['group'], current))
            print(f'Measuring added material: {name}', flush=True)
            for other_name, other in parts.items():
                if other_name == name or other_name.startswith('Insert '):
                    continue
                obstacle = other['body'].shape
                if boxes_meet(current, obstacle):
                    overlap = overlap_part(current, other)
                    require(overlap < 1e-3, f'added material clash {overlap:g}: {name} / {other_name}')
        print(f'Added material in {len(added)} changed printed parts measured against the assembly.', flush=True)
        if motion and not failures:
            # Only the material added by this revision is tested: this is not the
            # full motion/design checklist. Descendant links move with their joint.
            sys.path.insert(0, str(BASE/'checks'))
            import robot_model
            model = robot_model.Robot(robot)
            measurements = 0
            for joint in model.joints:
                child = model.child_of_joint[joint.name]
                groups = set(model.subtree(child))
                anchor, axis = mr.v(*joint.anchor), mr.v(*joint.mj_axis)
                for angle in np.linspace(*joint.range, 9):
                    obstacles = []
                    for name, p in parts.items():
                        if name.startswith('Insert '):
                            continue
                        shape = p['body'].shape
                        if p['group'] in groups:
                            shape = shape.copy()
                            shape.rotate(anchor, axis, math.degrees(float(angle)))
                        obstacles.append((name, p['group'] in groups, shape, shape.BoundBox))
                    for name, group, shape in added:
                        moving = group in groups
                        if moving:
                            shape = shape.copy()
                            shape.rotate(anchor, axis, math.degrees(float(angle)))
                        box = shape.BoundBox
                        for other_name, other_moving, obstacle, ob in obstacles:
                            if moving == other_moving or not box.intersect(ob):
                                continue
                            overlap = overlap_shapes(shape, obstacle)
                            measurements += 1
                            require(overlap < 1e-3, f'new mount motion clash {joint.name} {angle:g}: '
                                    f'{name} / {other_name} ({overlap:g} mm3)')
                print(f'{joint.mj}: added mount material sampled at nine joint positions.', flush=True)
            print(f'{measurements} exact overlap measurements for changed mount material.', flush=True)
            # The original Pi placement was constrained by the combined yaw/roll
            # sweep. Check the new head mounts against that same neighbouring link.
            yaw = next(j for j in model.joints if j.mj == 'neck_yaw')
            roll = next(j for j in model.joints if j.mj == 'neck_roll')
            fixed = [(p['name'], p['body'].shape) for p in parts.values()
                     if p['group'] == 'Neck 1' and not p['name'].startswith('Insert ')]
            combined = 0
            for ya in np.linspace(*yaw.range, 7):
                for ra in np.linspace(*roll.range, 7):
                    for name, group, shape in added:
                        if group != 'Head':
                            continue
                        moved = shape.copy()
                        moved.rotate(mr.v(*roll.anchor), mr.v(*roll.mj_axis), math.degrees(float(ra)))
                        moved.rotate(mr.v(*yaw.anchor), mr.v(*yaw.mj_axis), math.degrees(float(ya)))
                        for other_name, obstacle in fixed:
                            if boxes_meet(moved, obstacle):
                                volume = overlap_shapes(moved, obstacle)
                                combined += 1
                                require(volume < 1e-3, f'combined neck mount clash yaw={ya:g} roll={ra:g}: '
                                        f'{name} / {other_name} ({volume:g} mm3)')
            motion_summary = dict(joints=len(model.joints), samples_per_joint=9,
                                  single_joint_overlap_measurements=measurements,
                                  combined_neck_poses=49, combined_neck_overlap_measurements=combined)
            print(f'49 combined neck yaw/roll poses; {combined} exact overlap measurements.', flush=True)

    try:
        skate = measure_skates(robot)
    except AssertionError as error:
        failures.append(f'Skate assembly: {error}')
        skate = {}
    inventory['DIN 84 M2x10 (rollerblades, pair)'] = 6
    out = BASE / 'out_din84'
    out.mkdir(exist_ok=True)
    report = dict(source_build_key=source_build_key, body_screws=rows, skate=skate,
                  preserved_servo_screws=unchanged, inventory=dict(inventory), motion=motion_summary, failures=failures)
    (out/'measurements.json').write_text(json.dumps(report, indent=2))
    print(f'{len(rows)} body fixings measured with the current skate assembly; {len(failures)} failures.', flush=True)
    return not failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--motion', action='store_true', help='sample only added mount material over joint ranges')
    args = parser.parse_args()
    raise SystemExit(0 if measure(args.baseline, args.motion) else 1)
