"""Historical verification for the 2026-11-11 skates at revision 2176565c.

Run with Harambot's CAD Python. --baseline compares the preceding skate;
--robot also samples the current legs; --exports checks the rebuilt print kit.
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
import rollerblades as rb
import part_data
from kernel import Part

OUT = BASE / 'out_rollerblade_604z'


def overlap(a, b):
    return abs(a.common(b).Volume) if a.BoundBox.intersect(b.BoundBox) else 0.


def shifted(shape, delta):
    shape = shape.copy()
    shape.translate(mr.v(*delta))
    return shape


def material_difference(a, b):
    return max(abs(a.cut(b).Volume), abs(b.cut(a).Volume))


def verify_axles(ps=None):
    ps = ps or rb.parts()
    shapes = {p['name']: p['shape'] for p in ps}
    frame = ps[0]['shape']
    for name, shape in shapes.items():
        assert shape.isValid() and len(shape.Solids) == 1, name
    for i, p in enumerate(ps):
        for q in ps[i+1:]:
            assert overlap(p['shape'], q['shape']) < 1e-4, (p['name'], q['name'])
    report = dict(parts=len(ps), mass_g=sum(p['shape'].Volume*p['rho'] for p in ps)*1000,
                  axles=[], assembly_samples=0)
    for i, y in enumerate(rb.D['WHEEL_Y'], 1):
        shaft = shapes[f'Axle {i} continuous shaft']
        inner = shapes[f'Axle {i} bearing {rb.BEARING} inner race']
        outer = shapes[f'Wheel {i} bearing {rb.BEARING} outer race']
        assert abs(shaft.distToShape(inner)[0]-.05) < 1e-4
        # The entire journal section is solid: no central fastener bore or seam.
        core = mr.mk_cyl(mr.v(-rb.BEARING_W/2, y, rb.AXLE_Z),
                         mr.v(rb.BEARING_W/2, y, rb.AXLE_Z), rb.JOURNAL_R).shape
        assert material_difference(core, shaft.common(core)) < 1e-4
        hub, tread = (shapes[f'Wheel {i} {part}'] for part in ('hub', 'tread'))
        wheel = [hub, tread, outer, inner]
        collars = [shapes[f'Axle {i} collar {s}'] for s in ('left', 'right')]
        packet = Part.makeCompound(wheel+[shaft]+collars)
        for dx in np.linspace(0, 8, 17):
            assert overlap(shifted(outer, (dx, 0, 0)), hub) < 1e-4, ('bearing insertion', i, dx)
            report['assembly_samples'] += 1
        assert overlap(shifted(outer, (-.25, 0, 0)), hub) > .1, ('bearing stop', i)
        for dz in np.linspace(0, -40, 41):
            assert overlap(shifted(packet, (0, 0, dz)), frame) < 1e-4, ('wheel removal', i, dz)
            report['assembly_samples'] += 1
        for dx in np.linspace(0, 25, 26):
            assert overlap(shifted(shaft, (dx, 0, 0)), inner) < 1e-4, ('shaft through bearing', i, dx)
            report['assembly_samples'] += 1
        # Keyed ends and outer saddle walls hold the shaft without relying on friction.
        for dx in (-.6, .6):
            assert overlap(shifted(shaft, (dx, 0, 0)), frame) > .1, ('axial end stop', i, dx)
        for angle in (-15, 15):
            rotated = shaft.copy(); rotated.rotate(mr.v(0, y, rb.AXLE_Z), mr.v(1, 0, 0), angle)
            for collar in collars:
                assert overlap(rotated, collar) > .1, ('shaft keyed to collar', i, angle)
                rotated_collar = collar.copy()
                rotated_collar.rotate(mr.v(0, y, rb.AXLE_Z), mr.v(1, 0, 0), angle)
                assert overlap(rotated_collar, frame) > .1, ('collar keyed to fork', i, angle)
        for side, sign in (('left', -1), ('right', 1)):
            cap = shapes[f'Axle {i} retaining cap {side}']
            collar = shapes[f'Axle {i} collar {side}']
            nut = shapes[f'Axle {i} nut {side}']
            screw = shapes[f'Axle {i} screw {side}']
            washer = shapes[f'Axle {i} washer {side}']
            assert abs(collar.distToShape(inner)[0]-.1) < 1e-4
            assert abs(collar.distToShape(shaft)[0]-.05) < 1e-4
            assert overlap(shifted(collar, (0, 0, -.5)), cap) > .1, ('cap catches collar', i, side)
            assert overlap(shifted(cap, (0, 0, -.5)), frame) > .1, ('tongue catches cap', i, side)
            assert cap.distToShape(hub)[0] >= 1.19
            assert overlap(shifted(collar, (sign*.4, 0, 0)), frame) > .1, ('collar end stop', i, side)
            for collar_travel in (0., rb.AXLE_END_CLEARANCE):
                wheel_travel = rb.JOURNAL_END-rb.BEARING_W/2+collar_travel
                floated = Part.makeCompound([shifted(part, (sign*wheel_travel, 0, 0)) for part in wheel])
                moved_collar = shifted(collar, (sign*collar_travel, 0, 0))
                for neighbour in (cap, moved_collar, frame):
                    assert overlap(floated, neighbour) < 1e-4, ('wheel float', i, side, wheel_travel)
            assert screw.distToShape(washer)[0] < 1e-4 and washer.distToShape(cap)[0] < 1e-4
            tip = rb.AXLE_HEAD_SEAT + rb.AXLE_SCREW_LENGTH
            assert tip-nut.BoundBox.ZMax > 1.5
            assert abs(nut.BoundBox.ZLength-rb.AXLE_NUT_THICKNESS) < .01
            # Both collars slide over either flattened end before the wheel is installed.
            for dx in np.linspace(0, 15, 16):
                assert overlap(shifted(collar, (sign*dx, 0, 0)), shaft) < 1e-4
                assert overlap(shifted(nut, (sign*dx, 0, 0)), frame) < 1e-4, ('nut insertion', i, side, dx)
                report['assembly_samples'] += 2
            # Lift the cap from below with its tongue clear, then slide it under the lip.
            path = [(rb.CAP_SLIDE, dz) for dz in np.linspace(-12, 0, 25)]
            path += [(dy, 0) for dy in np.linspace(rb.CAP_SLIDE, 0, 31)]
            for dy, dz in path:
                candidate = shifted(cap, (0, dy, dz))
                assert overlap(candidate, frame) < 1e-4, ('cap insertion', i, side, dy, dz)
                assert overlap(candidate, packet) < 1e-4, ('cap/wheel insertion', i, side, dy, dz)
                report['assembly_samples'] += 1
            driver = mr.mk_cyl(mr.v(sign*rb.CAP_X, y+rb.CAP_SCREW_DY, screw.BoundBox.ZMin-.05),
                               mr.v(sign*rb.CAP_X, y+rb.CAP_SCREW_DY, -55), 1.55).shape
            for name, shape in shapes.items():
                assert overlap(driver, shape) < 1e-4, ('driver', i, side, name)
            for dz in np.linspace(-12, 0, 25):
                for hardware in (screw, washer):
                    assert overlap(shifted(hardware, (0, 0, dz)), frame) < 1e-4
                    assert overlap(shifted(hardware, (0, 0, dz)), packet) < 1e-4
                report['assembly_samples'] += 1
            report['axles'].append(dict(wheel=i, side=side, nut_engagement_mm=nut.BoundBox.ZLength,
                                        screw_tip_beyond_nut_mm=tip-nut.BoundBox.ZMax,
                                        journal_radial_clearance_mm=shaft.distToShape(inner)[0],
                                        collar_axial_clearance_mm=collar.distToShape(inner)[0],
                                        driver_approach_mm=screw.BoundBox.ZMin+55))
        print(f'PASS: wheel {i} assembly and retention.', flush=True)
    print(f'PASS: {len(ps)} solids; no overlaps; {report["assembly_samples"]} assembly samples; '
          'six cap screws, nut slots, tongues, end stops and driver approaches.', flush=True)
    return report


def preview(ps):
    """Exact CAD section plus exploded underside view, not an illustration of inferred geometry."""
    os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/harambot-axle-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    first = [p for p in ps if p['name'] == 'Cradle and heel release' or
             p['name'].startswith(('Axle 1 ', 'Wheel 1 '))]
    y = rb.D['WHEEL_Y'][0]
    window = mr.mk_box(-30, 30, y-.05, y+.05, -35, -3).shape
    fig = plt.figure(figsize=(13, 6), facecolor='white')
    section = fig.add_subplot(121)
    for p in first:
        cut = p['shape'].common(window)
        if cut.Volume < 1e-5:
            continue
        d = part_data.part_data([cut], .06)[0]
        section.add_collection(PolyCollection(d['pts'][d['tris']][:, :, [0, 2]],
                               facecolors=[p['color']], edgecolors='none'))
    section.set(xlim=(-16, 16), ylim=(-34, -9), aspect='equal', xlabel='Across skate (mm)', ylabel='Height (mm)',
                title='Section through wheel / continuous axle')
    section.annotate('One solid axle', (0, -18), (0, -11), ha='center', arrowprops=dict(arrowstyle='->'))
    section.annotate('Keyed support collar', (4.8, -20), (2, -29), ha='center', arrowprops=dict(arrowstyle='->'))
    section.annotate('Cap', (9.3, -22.2), (13, -26), ha='center', arrowprops=dict(arrowstyle='->'))
    ax = fig.add_subplot(122, projection='3d')
    for p in first:
        shape = p['shape']
        if p['name'] == 'Cradle and heel release':
            shape = shape.common(mr.mk_box(-16, 16, y-10, y+13, -26, -8).shape)
        offset = -9 if 'retaining cap' in p['name'] else -15 if 'screw' in p['name'] or 'washer' in p['name'] else 0
        d = part_data.part_data([shape], .15)[0]
        pts = d['pts'].copy(); pts[:, 2] += offset
        ax.add_collection3d(Poly3DCollection(pts[d['tris']], facecolors=[p['color']],
                                            edgecolors=[p['color']], linewidths=0, shade=True))
    ax.set(xlim=(-18, 18), ylim=(y-16, y+16), zlim=(-44, -8), title='Caps and screws removed from underneath')
    ax.view_init(elev=-28, azim=-55); ax.set_box_aspect((36, 32, 36)); ax.set_axis_off()
    fig.tight_layout(); fig.savefig(OUT/'axle_assembly.png', dpi=160); plt.close(fig)


def verify(baseline=None, robot=False, exports=False):
    OUT.mkdir(exist_ok=True)
    ps = rb.parts()
    report = verify_axles(ps)
    frame = ps[0]['shape']
    if baseline:
        old = pickle.loads(baseline.read_bytes())
        before = {p['name']: p['shape'] for p in old}
        preserved = [p for p in ps if p['name'].endswith(' tread')]
        for p in preserved:
            assert material_difference(p['shape'], before[p['name']]) < 1e-4, p['name']
        # The complete foot pocket/deck/latch and all upper boot surfaces are untouched.
        upper = mr.mk_box(-40, 40, -60, 60, -7.5, 25).shape
        latch = mr.mk_box(-5, 5, 35, 46, rb.D['LATCH_ROOT_Z'], 25).shape
        for region in (upper, latch):
            assert material_difference(frame.common(region), old[0]['shape'].common(region)) < 1e-4
        report['unchanged_treads'] = len(preserved)
        report['before_mass_g'] = sum(p['shape'].Volume*p['rho'] for p in old)*1000
        if robot:
            sys.path.insert(0, str(BASE/'checks'))
            import robot_model
            robot_cad = mr.build()
            model = robot_model.Robot(robot_cad)
            body = [p for p in robot_cad.parts if not p['body'].deleted]
            body_boxes = [p['body'].shape.BoundBox for p in body]
            blocked, failures, poses = [], [], 0
            fixed = Part.makeCompound([p['shape'] for p in ps if p['moving'] is None])
            previous = Part.makeCompound([p['shape'] for p in old if p['moving'] is None])
            for side, sign in (('left', 1), ('right', -1)):
                for joint in model.joints:
                    if not joint.mj.startswith(side+'_') or not any(k in joint.mj for k in ('hip_', 'knee', 'ankle')):
                        continue
                    moving = set(model.subtree(model.child_of_joint[joint.name]))
                    for angle in np.linspace(*joint.range, 9):
                        poses += 1
                        current = shifted(fixed, (sign*rb.D['FOOT_CENTER_X'], 0, 0))
                        prior = shifted(previous, (sign*rb.D['FOOT_CENTER_X'], 0, 0))
                        for shape in (current, prior):
                            shape.rotate(mr.v(*joint.anchor), mr.v(*joint.mj_axis), math.degrees(float(angle)))
                        current_box = current.BoundBox
                        for p, box in zip(body, body_boxes):
                            if p['group'] in moving or not current_box.intersect(box):
                                continue
                            if abs(current.common(p['body'].shape).Volume) < 1e-3:
                                continue
                            item = dict(joint=joint.mj, angle=float(angle), part=p['name'])
                            (blocked if overlap(prior, p['body'].shape) >= 1e-3 else failures).append(item)
            report.update(leg_poses=poses, already_blocked_contacts=blocked, new_contacts=failures)
            assert not failures, failures
            print(f'PASS: {poses} leg poses, no new blocked clearance ({len(blocked)} pre-existing contacts).', flush=True)
    if exports:
        for p in ps:
            if p['name'] not in rb.PRINT_PARTS:
                continue
            name, _, orientation = rb.PRINT_PARTS[p['name']]
            restored = Part.Shape(); restored.read(str(BASE/'out_rollerblades'/f'{name}.step'))
            assert restored.isValid() and len(restored.Solids) == 1
            assert material_difference(rb.print_shape(p['shape'], orientation), restored) < 1e-3, name
        report['print_step_round_trips'] = len(rb.PRINT_PARTS)
        print('PASS: all six print STEP types retain their exact material.', flush=True)
    (OUT/'verification.json').write_text(json.dumps(report, indent=2))
    preview(ps)
    print(f'PASS: {report["mass_g"]:.2f} g/skate. Report and section/exploded preview: {OUT}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--robot', action='store_true')
    parser.add_argument('--exports', action='store_true')
    args = parser.parse_args()
    if not hasattr(rb, 'saddle_cuts'):
        parser.error('This script measures the skate at revision 2176565c. '
                     'Use analysis/verify_rollerblades.py for the current unibody frame.')
    verify(args.baseline, args.robot, args.exports)
