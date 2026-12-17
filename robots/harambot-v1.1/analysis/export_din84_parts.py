"""Export the printed parts changed by the DIN 84 revision, in millimetres.

The carrier is laid flat in its board frame; other parts retain the CAD's axes
and are translated onto z=0. Review support/orientation in the slicer. Baseline
comparison uses mass properties rather than fragile coincident-face Booleans.
"""
from pathlib import Path
import argparse
import json
import math
import pickle
import re
import subprocess
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
import part_data
from rollerblades import write_stl


def signature(shape):
    return np.r_[shape.Volume, tuple(shape.CenterOfMass), shape.MatrixOfInertia.A]


def export(baseline):
    robot = mr.build()
    with Path(baseline).open('rb') as f:
        old = {p['name']: p for p in pickle.load(f).parts if not p['body'].deleted}
    out = BASE/'out_din84'/'print'
    out.mkdir(parents=True, exist_ok=True)
    shapes, names = [], []
    for p in robot.parts:
        name = p['name']
        if p['body'].deleted or name.startswith(mr.BOUGHT_PREFIXES):
            continue
        shape = p['body'].shape
        if name in old and np.allclose(signature(shape), signature(old[name]['body'].shape), rtol=1e-9, atol=1e-4):
            continue
        shape = shape.copy()
        if name == 'Pi and bonnet carrier':
            n = mr.v(0, math.cos(math.radians(mr.PI_TILT)), math.sin(math.radians(mr.PI_TILT)))
            origin = mr.v(0,-12,mr.HEAD_Z+mr.HIP_YAW_LIFT) + mr.v(*mr.PI_CORNER)
            shape.transformShape(mr.cs_matrix(origin, mr.v(1,0,0), n).inverse())
        box = shape.optimalBoundingBox(False, False)
        shape.translate(mr.v(-(box.XMin+box.XMax)/2, -(box.YMin+box.YMax)/2, -box.ZMin))
        shapes.append(shape)
        names.append(name)
    data = part_data.part_data(shapes, .02)
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    manifest = []
    for name, shape, mesh in zip(names, shapes, data):
        stem = re.sub(r'[^A-Za-z0-9_-]+', '_', name).strip('_')
        write_stl(out/f'{stem}.stl', mesh['pts'], mesh['tris'])
        writer = STEPControl_Writer()
        writer.Transfer(shape.wrapped, STEPControl_AsIs)
        writer.Write(str(out/f'{stem}.step'))
        manifest.append(dict(part=name, stl=f'{stem}.stl', step=f'{stem}.step', units='mm',
                             orientation='flat in board frame' if name=='Pi and bonnet carrier' else 'CAD axes; review in slicer'))
    current_names = {p['name'] for p in robot.parts if not p['body'].deleted}
    removed = [n for n in old if n not in current_names and not n.startswith(mr.BOUGHT_PREFIXES)]
    (out/'manifest.json').write_text(json.dumps(dict(source_build_key=mr.build_key(), parts=manifest,
        obsolete_printed_parts=removed, note='Review supports and print insert regions solid.'), indent=2))
    subprocess.run([str(BASE.parents[1]/'.venv/bin/python'),
                    str(BASE/'analysis/prepare_print_meshes.py'),
                    '--report', str(out/'mesh_report.json'),
                    *[str(out/p['stl']) for p in manifest]], check=True)
    # Render input for visual inspection without loading CAD in the plotting runtime.
    selected = [p for p in robot.parts if p['name'] in ('Pi and bonnet carrier',
                'Compute board Raspberry Pi 3 Model A+',
                "Compute bonnet Adafruit Perma-Proto Bonnet Mini (on the Pi's header)")]
    visible = part_data.part_data([p['body'].shape for p in selected], .12)
    np.savez_compressed(BASE/'out_din84'/'carrier_preview.npz',
                        **{f'v{i}': d['pts'] for i,d in enumerate(visible)},
                        **{f'f{i}': d['tris'] for i,d in enumerate(visible)},
                        colors=np.array([p['color'] for p in selected]), names=np.array([p['name'] for p in selected]))
    print(f'{len(manifest)} changed printed parts exported to {out}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path, required=True)
    export(ap.parse_args().baseline)
