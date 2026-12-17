"""Focused 17x23x4 bearing measurements, independent of the design-check runners.

Use this robot's CAD Python. Optional --baseline points to a previous exact
robot pickle for comparison of servo frames and newly added mount material.
"""

import argparse
import json
import math
import pickle
import re
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
import model_sources


def normalized(name):
    return re.sub(r"^Bearing \S+ ", "Bearing ", name)


def ring(robot, sid, ri, ro, z1, z2):
    outer = robot.scyl(sid, (0, 0, z1), (0, 0, z2), ro).shape
    inner = robot.scyl(sid, (0, 0, z1 - .01), (0, 0, z2 + .01), ri).shape
    return outer.cut(inner)


def verify(baseline=None):
    robot = mr.build()
    parts = {p['name']: p for p in robot.parts if not p['body'].deleted}
    by_body = {id(p['body']): p for p in parts.values()}
    hosts = {id(a): b for a, b, _ in robot.bonds}
    assert (mr.BEARING_ID, mr.BEARING_OD, mr.BEARING_W) == (17, 23, 4)
    assert 18.6 <= 2 * mr.BEARING_SHOULDER_R <= 18.8
    assert 2 * mr.BEARING_LIP_R <= 21.4
    assert len(robot.servos) == 19
    rows = []
    joints = []
    for side, ids in (('left', (14, 10, 11, 12, 13)), ('right', (24, 20, 21, 22, 23))):
        for label, sid in zip(('hip yaw', 'hip roll', 'hip pitch', 'knee', 'ankle'), ids):
            name = f'{side} {label}'
            outer, inner = [parts[f'Bearing 17x23x4 {race} race ({name})'] for race in ('outer', 'inner')]
            oh, ih = [hosts[id(p['body'])] for p in (outer, inner)]
            for p in (outer, inner):
                shape = p['body'].shape
                assert shape.isValid() and len(shape.Solids) == 1, p['name']
                assert abs(mr.mass_props(p['name'], shape.Volume)[2] - 2.) < 1e-9
                for host in (oh, ih):
                    assert shape.common(host.shape).Volume < 1e-4, (p['name'], 'mount interference')
            for host in (oh, ih):
                assert host.shape.isValid() and len(host.shape.Solids) == 1
            # Sample annuli avoid horn screw holes, and measure the cylindrical fit away from shoulders.
            boss = ring(robot, sid, 8.4, 8.5, 1.8, 2.2)
            seat = ring(robot, sid, 10.4, 11.5, .2, 3.8)
            # Measure the side cross-section at mid-width, away from edge fillets
            # and the yaw cradle's intentional front assembly/screw access slots.
            wall = ring(robot, sid, 11.5, 13., 1.8, 2.2).common(
                robot.sbox(sid, 11.5, 13.1, -.4, .4, 1.8, 2.2).shape)
            assert abs(boss.common(ih.shape).Volume - boss.Volume) < 1e-4, (name, '17 mm boss')
            assert seat.common(oh.shape).Volume < 1e-4, (name, '23 mm seat')
            assert abs(wall.common(oh.shape).Volume - wall.Volume) < 1e-4, (name, '1.5 mm housing wall')
            assert model_sources.bom_of(outer['name']) == model_sources.BEARING
            assert model_sources.bom_of(inner['name']) is None
            joints.append((side + '_' + label.replace(' ', '_'), sid, by_body[id(oh)]['group'], by_body[id(ih)]['group']))
            rows.append(dict(joint=name, servo=sid, bore_mm=17, outside_mm=23, width_mm=4, mass_g=4))
    assert len(rows) == 10
    print('PASS: ten valid bearing pairs; 17 mm bosses, 23 mm seats, 1.5 mm housing walls, no race/mount overlap.', flush=True)

    if baseline:
        with Path(baseline).open('rb') as f:
            before = pickle.load(f)
        assert set(before.servos) == set(robot.servos)
        for sid, servo in robot.servos.items():
            assert np.allclose(servo['frame'].A, before.servos[sid]['frame'].A, atol=1e-9, rtol=0), sid
        old = {normalized(p['name']): p for p in before.parts if not p['body'].deleted}
        added = {}
        for p in parts.values():
            n = normalized(p['name'])
            if n not in old or p['group'] not in {g for _, _, a, b in joints for g in (a, b)}:
                continue
            # Only the bearing solids and their printed mounts can have changed.
            if not (p['name'].startswith('Bearing ') or p['name'].startswith(
                    ('Hip bracket ', 'Hip yaw bracket ', 'Hip yaw cradle', 'Thigh bearing plate ', 'Shin ', 'Foot '))):
                continue
            delta = p['body'].shape.cut(old[n]['body'].shape)
            if delta.Volume > 1e-5:
                added.setdefault(p['group'], []).append((p['name'], delta))
        overlap_tests = 0
        for joint, sid, group_a, group_b in joints:
            frame = robot.servos[sid]['frame']
            anchor = frame.multVec(mr.v(0, 0, 0))
            axis = (frame.multVec(mr.v(0, 0, 1)) - anchor).normalize()
            # Both directions cover growth on either side of the joint.
            for moving, fixed in ((group_a, group_b), (group_b, group_a)):
                obstacles = [(p['name'], p['body'].shape, p['body'].shape.BoundBox)
                             for p in parts.values() if p['group'] == fixed]
                for name, shape in added.get(moving, []):
                    for angle in np.linspace(*mr.JOINT_LIMITS[joint], 25):
                        moved = shape.copy()
                        moved.rotate(anchor, axis, math.degrees(float(angle)))
                        box = moved.BoundBox
                        for other, obstacle, ob in obstacles:
                            if not box.intersect(ob):
                                continue
                            volume = moved.common(obstacle).Volume
                            overlap_tests += 1
                            assert volume < 1e-3, (joint, name, other, float(angle), volume)
            print(f'{joint}: added mount/bearing material clears adjacent link over 25 joint positions', flush=True)
        print(f'PASS: all 19 servo frames unchanged; {overlap_tests} focused overlap measurements.', flush=True)

    out = BASE / 'out_bearings'
    out.mkdir(exist_ok=True)
    (out / 'measurements.json').write_text(json.dumps({'bearings': rows, 'baseline': str(baseline) if baseline else None}, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path)
    verify(ap.parse_args().baseline)
