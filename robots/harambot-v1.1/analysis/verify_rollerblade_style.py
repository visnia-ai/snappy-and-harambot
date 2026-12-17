"""Historical verification for the 2026-11-04 yellow skate boot at revision 8f5feab5.

Use Harambot's CAD Python. The baseline is the pre-style parts() pickle.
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
sys.path.insert(0, str(BASE / 'checks'))
import mico_robot as mr
import rollerblades as rb
from kernel import Part


def bounds(shape):
    b = shape.BoundBox
    return np.array([b.XMin, b.YMin, b.ZMin]), np.array([b.XMax, b.YMax, b.ZMax])


def same_material(a, b):
    return max(abs(a.cut(b).Volume), abs(b.cut(a).Volume))


def verify(baseline, robot_cache=None):
    out = BASE / 'out_rollerblade_style'
    out.mkdir(exist_ok=True)
    with baseline.open('rb') as f:
        old = pickle.load(f)
    ps = rb.parts()
    assert [p['name'] for p in ps] == [p['name'] for p in old]
    assert all(p['shape'].isValid() and len(p['shape'].Solids) == 1 for p in ps)
    frame, before = ps[0]['shape'], old[0]['shape']
    for a, b in zip(ps[1:], old[1:]):
        assert same_material(a['shape'], b['shape']) < 1e-4, a['name']
    print('PASS: 37 valid single solids; all 36 wheel, bearing and axle parts retain their geometry.', flush=True)

    # Protect the existing load seats and the beam's full working length. The
    # new rear fairing must not silently turn the spring into a shorter beam.
    regions = {
        'sole seat': mr.rounded_box(-21, 21, -36, 38, -1, 0, 'z', 14).shape,
        'heel beam': mr.mk_box(-4, 4, 40.6, 40.6+rb.D['LATCH_T'],
                                rb.D['LATCH_ROOT_Z'], rb.D['LATCH_HOOK_Z']).shape,
        'heel clamp': mr.mk_box(-9, 9, 40.6, 42.6, -19, -15).shape,
        'heel hook seat': mr.mk_box(-2.5, 2.5, 36, 39, 8.7, 9).shape,
        'toe hook seat': mr.mk_box(-4, 4, -35.5, -31, 8.7, 9).shape,
    }
    for i, y in enumerate(rb.D['WHEEL_Y']):
        for sign in (-1, 1):
            regions[f'axle {i+1} {sign:+}'] = mr.mk_cyl(
                mr.v(sign*6, y, rb.AXLE_Z), mr.v(sign*10.5, y, rb.AXLE_Z), 3.65).shape
    for name, region in regions.items():
        assert same_material(frame.common(region), before.common(region)) < 1e-4, name
    # The flexing section remains isolated from the new boot behind it.
    free = mr.mk_box(-4.5, 4.5, 41.6, 45.2, -14.99, 8.69).shape
    assert abs(frame.common(free).Volume) < 1e-4
    drivers = []
    for y in rb.D['WHEEL_Y']:
        for sign in (-1, 1):
            tool = mr.mk_cyl(mr.v(sign*12.25, y, rb.AXLE_Z), mr.v(sign*40, y, rb.AXLE_Z), 1.55).shape
            assert abs(frame.common(tool).Volume) < 1e-4
            drivers.append([sign, y])
    for p in ps[1:]:
        assert abs(frame.common(p['shape']).Volume) < 1e-4, p['name']
        if p['name'].endswith(' hub'):
            assert frame.distToShape(p['shape'])[0] >= 1.19, p['name']
        if p['name'].endswith(' tread'):
            assert frame.distToShape(p['shape'])[0] >= .75, p['name']
    print('PASS: sole, hook and axle seats retained; 23.7 mm heel beam remains free; six driver paths clear.', flush=True)

    if robot_cache:
        with robot_cache.open('rb') as f:
            robot = pickle.load(f)
    else:
        robot = mr.build()
    for side, sign in (('L', 1), ('R', -1)):
        for name in (f'Foot {side}', f'Sole {side} (TPU 95A)'):
            shape = robot.part_body(name).shape.copy()
            shape.translate(mr.v(-sign*rb.D['FOOT_CENTER_X'], 0, 0))
            assert abs(frame.common(shape).Volume) < 1e-4, name
        lifted = robot.part_body(f'Foot {side}').shape.copy()
        lifted.translate(mr.v(-sign*rb.D['FOOT_CENTER_X'], 0, 3))
        assert abs(frame.common(lifted).Volume) > 1e-3, 'foot can bypass the retaining hooks'

    # Sample the accessory through the five leg joints against rigid parts that
    # do not move with it. Already-blocked barefoot poses are recorded separately.
    import robot_model
    model = robot_model.Robot(robot)
    body = [p for p in robot.parts if not p['body'].deleted]
    boxes = {p['name']: bounds(p['body'].shape) for p in body}
    poses, queries, blocked, failures = 0, 0, [], []
    for side, sign, prefix in (('L', 1, 'left_'), ('R', -1, 'right_')):
        home = frame.copy(); home.translate(mr.v(sign*rb.D['FOOT_CENTER_X'], 0, 0))
        previous = before.copy(); previous.translate(mr.v(sign*rb.D['FOOT_CENTER_X'], 0, 0))
        for joint in model.joints:
            if not joint.mj.startswith(prefix) or not any(k in joint.mj for k in ('hip_', 'knee', 'ankle')):
                continue
            moving = set(model.subtree(model.child_of_joint[joint.name]))
            for angle in np.linspace(*joint.range, 9):
                poses += 1
                current, prior = home.copy(), previous.copy()
                for shape in (current, prior):
                    shape.rotate(mr.v(*joint.anchor), mr.v(*joint.mj_axis), math.degrees(float(angle)))
                lo, hi = bounds(current)
                for p in body:
                    if p['group'] in moving:
                        continue
                    pl, ph = boxes[p['name']]
                    if not (np.all(ph >= lo) and np.all(pl <= hi)):
                        continue
                    shape = p['body'].shape
                    overlap = abs(current.common(shape).Volume); queries += 1
                    if overlap < 1e-3:
                        continue
                    item = dict(joint=joint.mj, angle=float(angle), part=p['name'], overlap_mm3=overlap)
                    if abs(prior.common(shape).Volume) >= 1e-3:
                        blocked.append(item)
                    else:
                        failures.append(item)
    assert not failures, failures
    print(f'PASS: {poses} leg poses, {queries} exact queries; no newly blocked rigid-part clearance '
          f'({len(blocked)} contacts in previously blocked poses).', flush=True)

    step = BASE / 'out_rollerblades/cradle_x2.step'
    loaded = Part.Shape(); loaded.read(str(step))
    assert loaded.isValid() and len(loaded.Solids) == 1
    # The individual STEP shares the STL's print orientation, not the assembly frame.
    oriented = frame.copy(); oriented.rotate(mr.v(0, 0, 0), mr.v(0, 1, 0), 90)
    lo, hi = bounds(oriented)
    oriented.translate(mr.v(-(lo[0]+hi[0])/2, -(lo[1]+hi[1])/2, -lo[2]))
    assert same_material(oriented, loaded) < 1e-3
    masses = [sum(p['shape'].Volume*p['rho'] for p in s)*1000 for s in (old, ps)]
    report = dict(before_mass_g=masses[0], after_mass_g=masses[1], unchanged_parts=36,
                  protected_seats=list(regions), driver_paths=drivers, leg_poses=poses,
                  exact_queries=queries, already_blocked_contacts=blocked, new_contacts=failures,
                  step_material_error_mm3=same_material(oriented, loaded))
    (out / 'verification.json').write_text(json.dumps(report, indent=2))
    print(f'PASS: individual STEP round trip; solid-print mass {masses[0]:.1f} → {masses[1]:.1f} g/skate.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--robot-cache', type=Path)
    args = parser.parse_args()
    if not hasattr(rb, 'saddle_cuts'):
        parser.error('This script measures the skate at revision 8f5feab5. '
                     'Use analysis/verify_rollerblades.py for the current unibody frame.')
    verify(args.baseline, args.robot_cache)
