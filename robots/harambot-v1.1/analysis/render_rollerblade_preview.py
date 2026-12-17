"""Shaded views of the skate's rail side: out_rollerblades/unibody/skate-preview.png."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import to_rgb

import rollerblades as rb
from render_rollerblade_joint import color

LIGHT = np.array([.55, -.35, .75])/np.linalg.norm([.55, -.35, .75])


def triangles(parts, skip=(), drop=0.):
    tris, cols = [], []
    for part in parts:
        if any(word in part['name'] for word in skip):
            continue
        points, faces = part['shape'].tessellate(.25)
        t = np.array([tuple(p) for p in points])[np.array(faces)]
        if part['name'].startswith('Wheel'):
            t = t-np.array([0, 0, drop])
        n = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:,None]
        shade = .45+.55*np.clip(n@LIGHT, 0, 1)
        tris.append(t); cols.append(np.outer(shade, to_rgb(color(part['name']))))
    return np.concatenate(tris), np.concatenate(cols)


def view(ax, parts, title, skip=(), drop=0.):
    t, c = triangles(parts, skip, drop)
    ax.add_collection3d(Poly3DCollection(t, facecolors=c, edgecolors=c, linewidths=.1))
    ax.set_xlim(-25, 60); ax.set_ylim(-45, 40); ax.set_zlim(-58, 27)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=-12, azim=-28); ax.set_axis_off()
    ax.set_title(title, fontsize=13, y=.93)


if __name__ == '__main__':
    parts = rb.parts()
    fig = plt.figure(figsize=(15, 6.2))
    view(fig.add_subplot(131, projection='3d'), parts, 'Boot alone: fork walls with snap slots', ('Wheel',))
    view(fig.add_subplot(132, projection='3d'), parts, 'Wheel, axle and two collars push up', drop=16)
    view(fig.add_subplot(133, projection='3d'), parts, 'Clicked in')
    fig.subplots_adjust(0, 0, 1, 1, 0, 0)
    out = rb.PRINT_OUT/'skate-preview.png'
    fig.savefig(out, dpi=130)
    print(out)
