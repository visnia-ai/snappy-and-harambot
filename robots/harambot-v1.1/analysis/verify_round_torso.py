"""Focused measurements for the 28 x 52 mm perf board and rounded torso.

Run with this robot's CAD Python; no design-check runner is invoked.
--baseline optionally verifies that all other parts and servo frames stayed fixed.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
import part_data

OUT = BASE / 'out_torso_round'


def signature(shape):
    return np.r_[shape.Volume, tuple(shape.CenterOfMass), shape.MatrixOfInertia.A]


def overlap(a, b):
    """Imported electronics contain overlapping solids; intersect each separately."""
    return sum(x.common(y).Volume for x in a.Solids for y in b.Solids
               if x.BoundBox.intersect(y.BoundBox))


def verify(baseline=None):
    robot = mr.build()
    parts = {p['name']: p for p in robot.parts if not p['body'].deleted}
    shell = parts['Torso shell']['body'].shape
    frame = parts['Body frame (pelvis, chest)']['body'].shape
    board_name = next(n for n in parts if n.startswith('Power board'))
    board = parts[board_name]['body'].shape
    bb = board.optimalBoundingBox(False, False)
    assert np.allclose((bb.XLength, bb.YLength, bb.ZLength), (52, 1.6, 28), atol=1e-6)
    for shape in (shell, frame, board):
        assert shape.isValid() and len(shape.Solids) == 1

    ctr = mr.v(0, 10, 180 + mr.HIP_YAW_LIFT)
    envelope = mr.mk_ell(ctr, *mr.TORSO_R).shape
    assert shell.cut(envelope).Volume < 1e-3, 'shell extends beyond the round torso'
    assert frame.cut(envelope).Volume < 1e-3, 'body frame extends beyond the round torso'
    mirrored = shell.mirror(mr.v(0, 0, 0), mr.v(1, 0, 0))
    assert shell.cut(mirrored).Volume < 1e-3 and mirrored.cut(shell).Volume < 1e-3
    assert overlap(shell, frame) < 1e-3, 'shell/frame interference'
    gaps = {}
    for name, p in parts.items():
        if name == board_name or p['group'] != 'Torso':
            continue
        shape = p['body'].shape
        if board.BoundBox.intersect(shape.BoundBox):
            assert overlap(board, shape) < 1e-3, ('board interference', name)
        if name.startswith(('Battery', 'IMU', 'Torso shell', 'Body frame')):
            gaps[name] = shape.distToShape(board)[0]

    mounts = []
    for k in range(1, 5):
        screw = parts[f'Screw power board {k} (DIN 84 M2x6)']
        insert = next(p for n, p in parts.items() if n.startswith(f'Insert power board {k} ('))
        head, top = mr.v(*screw['meta']['head_at']), mr.v(*insert['meta']['top_at'])
        axis = mr.v(*screw['meta']['u'])
        tip_depth = screw['meta']['L'] - (top - head).dot(axis)
        engagement = min(insert['meta']['insert_len'], tip_depth)
        tip_room = insert['meta']['pilot_depth'] - tip_depth
        assert engagement >= 3.99 and tip_room >= .59
        assert overlap(screw['body'].shape, shell) < 1e-3
        # Heat-set insert knurls intentionally interfere with the 3.2 mm PLA pilot.
        pilot = mr.mk_cyl(top + axis * .01, top + axis * 4.99, 1.5999).shape
        assert pilot.common(shell).Volume < 1e-3
        assert insert['body'].shape.cut(envelope).Volume < 1e-3
        # Material around and beyond the blind pilot, including the curved wall.
        wall = mr.mk_cyl(top + axis * .2, top + axis * 4.9, 2.9).shape.cut(
            mr.mk_cyl(top + axis * .1, top + axis * 5, 1.6001).shape)
        assert wall.cut(shell).Volume < 1e-3, ('unsupported insert', k)
        roof = mr.mk_cyl(top + axis * 5, top + axis * 5.8, 1.6).shape
        assert roof.cut(shell).Volume < 1e-3, ('thin insert roof', k)
        mounts.append(dict(index=k, engagement_mm=engagement, tip_clearance_mm=tip_room))

    for k in (1, 2):
        sp = parts[f'Screw shell lug 2.{k} (DIN 84 M2x6)']
        ip = next(p for n, p in parts.items() if n.startswith(f'Insert shell lug 2.{k} ('))
        screw, insert = sp['body'].shape, ip['body'].shape
        assert overlap(screw, shell) < 1e-3 and overlap(screw, frame) < 1e-3
        assert overlap(insert, frame) < 1e-3
        head, axis = mr.v(*sp['meta']['head_at']), mr.v(*sp['meta']['u'])
        seat = mr.mk_cyl(head, head + axis * .02, 1.85).shape.cut(
            mr.mk_cyl(head - axis * .01, head + axis * .03, 1.2001).shape)
        assert seat.cut(frame).Volume < 1e-3, ('rear shell screw lacks a seat', k)
        top = mr.v(*ip['meta']['top_at'])
        wall = mr.mk_cyl(top + axis * .2, top + axis * 4.8, 2.9).shape.cut(
            mr.mk_cyl(top + axis * .1, top + axis * 4.9, 1.6001).shape)
        assert wall.cut(shell).Volume < 1e-3, ('unsupported rear shell insert', k)

    vent = next(r['tool'] for r in robot.reasons
                if r['body'] is parts['Torso shell']['body'] and r['reason'].startswith('rear ventilation:'))
    assert len(vent.Solids) == 91
    assert overlap(vent, shell) < 1e-3, 'blocked rear ventilation'
    # Only the allocated central component region, not a claim about the assembled electronics.
    components = mr.mk_box(-20, 20, mr.PB_Y + mr.PB_T, mr.PB_Y + mr.PB_T + 6,
                           bb.ZMin + 7, bb.ZMax - 7).shape
    assert overlap(components, shell) < 1e-3
    component_gap = components.distToShape(shell)[0]

    unchanged = None
    if baseline:
        with Path(baseline).open('rb') as f:
            before = pickle.load(f)
        old = {p['name']: p for p in before.parts if not p['body'].deleted}
        allowed = ('Power board', 'Torso shell', 'Body frame', 'Screw power board ',
                   'Insert power board ', 'Screw shell lug 2.', 'Insert shell lug 2.')
        unchanged = 0
        assert {n for n in old if not n.startswith(allowed)} == {n for n in parts if not n.startswith(allowed)}
        for name, p in parts.items():
            if name.startswith(allowed):
                continue
            a, b = p['body'].shape, old[name]['body'].shape
            if not np.allclose(signature(a), signature(b), rtol=1e-8, atol=1e-3):
                # Integrating an identical trimmed ellipsoid after a different Boolean can vary slightly;
                # compare the actual solids when the moment-based shortcut disagrees.
                assert a.cut(b).Volume < 1e-3 and b.cut(a).Volume < 1e-3, ('part changed outside scope', name)
            unchanged += 1
        assert set(before.servos) == set(robot.servos)
        for sid, sv in robot.servos.items():
            assert np.allclose(sv['frame'].A, before.servos[sid]['frame'].A, atol=1e-9, rtol=0), sid

    OUT.mkdir(exist_ok=True)
    report = dict(source_build_key=mr.build_key(), board_size_mm=[28, 52],
                  board_gaps_mm=gaps, component_envelope_mm=[40, 6, 14],
                  component_shell_gap_mm=component_gap, mounts=mounts,
                  ventilation_holes=91, unchanged_parts=unchanged)
    (OUT / 'measurements.json').write_text(json.dumps(report, indent=2))
    selected = [p for p in parts.values() if p['name'] in
                ('Torso shell', 'Belly plate', 'Body frame (pelvis, chest)', board_name,
                 'Battery Hiwonder 2S LiPo (7.4 V, 2200 mAh, 10C)',
                 'IMU Adafruit BNO085 breakout (9-DoF, on-chip fusion, I2C)')]
    meshes = part_data.part_data([p['body'].shape for p in selected], .15)
    np.savez_compressed(OUT / 'preview.npz',
                        **{f'v{i}': d['pts'] for i, d in enumerate(meshes)},
                        **{f'f{i}': d['tris'] for i, d in enumerate(meshes)},
                        colors=np.array([p['color'] for p in selected]),
                        names=np.array([p['name'] for p in selected]))
    print(json.dumps(report, indent=2), flush=True)
    print('PASS: rounded torso, board fit, mounts, ventilation and unchanged surrounding parts.', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path)
    verify(ap.parse_args().baseline)
