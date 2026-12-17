"""Cross-sections of the skate's axle saddle joint: out_rollerblades/unibody/joint-section.png."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

import mico_robot as mr
import rollerblades as rb

SLAB = .02
COLORS = {'collar': '#d9772b', 'frame': '#e3b21c', 'hub': '#8a9099', 'tread': '#17191c',
          'pla axle': '#5fa3c7', 'race': '#c9ced6'}


def color(name):
    return next(c for key, c in COLORS.items() if key in name.lower())


def section(shape, axis, at, keep):
    """Triangles of the part inside a thin slab, projected on the two `keep` axes."""
    lo, hi = [-200.]*3, [200.]*3
    lo[axis], hi[axis] = at-SLAB/2, at+SLAB/2
    if not shape.BoundBox.intersect(mr.mk_box(lo[0],hi[0],lo[1],hi[1],lo[2],hi[2]).shape.BoundBox):
        return np.zeros((0,3,2))
    cut = shape.common(mr.mk_box(lo[0],hi[0],lo[1],hi[1],lo[2],hi[2]).shape)
    if cut.Volume < 1e-6:
        return np.zeros((0,3,2))
    points, faces = cut.tessellate(.02)
    points = np.array([tuple(p) for p in points])
    return points[np.array(faces)][:, :, keep]


def panel(ax, parts, axis, at, keep, title, xlim, ylim, labels):
    for part in parts:
        tris = section(part['shape'], axis, at, keep)
        if len(tris):
            c = color(part['name'])
            ax.add_collection(PolyCollection(tris, facecolors=c, edgecolors=c, linewidths=.3))
    ax.set_aspect('equal'); ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=11, loc='left')
    ax.set_xlabel('xyz'[keep[0]]+' (mm)'); ax.set_ylabel('z (mm)')
    for text, xy, at_text in labels:
        ax.annotate(text, xy, at_text, fontsize=8.5, ha='center', va='center',
                    arrowprops=dict(arrowstyle='-', lw=.7, color='#333'),
                    bbox=dict(boxstyle='round,pad=.2', fc='white', ec='#999', lw=.5))


if __name__ == '__main__':
    parts = rb.parts()
    y, z = rb.D['WHEEL_Y'][1], rb.AXLE_Z
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw=dict(width_ratios=(1.25, 1)))
    panel(a, parts, 1, y+.6, [0, 2], f'Across the skate through wheel 2 (y = {y+.6:g})', (-27, 27), (-34, 3), [
        ('boot deck', (0, -1.5), (0, 1.8)),
        ('fork wall', (-8, -11), (-20, -8)),
        ('fork wall', (8, -11), (20, -8)),
        ('skirt', (-16.5, -10), (-22, -20)),
        ('collar', (-4.6, -14.6), (-16, -27)),
        ('collar', (4.6, -14.6), (16, -27)),
        ('PLA axle, flat up', (7.6, -17.5), (19, -16.5)),
        ('slot closed at the end', (9.5, -18), (19, -21.5)),
        ('604-Z', (0, -22.5), (0, -33)),
    ])
    x = 7.3
    panel(b, parts, 0, x, [1, 2], f'Along the skate through a fork wall (x = {x:g})', (y-11, y+11), (-25, 1), [
        ('rigid wall', (y-3.7, -13), (y-7.8, -13)),
        ('slit', (y+1.75, -11.5), (y+6.5, -7.5)),
        ('bump', (y+1.75, z-1.55), (y+7, -21.5)),
        ('axle flat on\nthe slot top', (y-.6, z+1.7), (y-7.2, -7)),
        ('snap finger', (y+2.95, -15), (y+7.5, -16.5)),
        ('axle pushes in\nfrom below', (y+.2, -21.2), (y+.2, -23.8)),
        ('toe', (y-10, -1.5), (y-10, -1.5)),
        ('heel', (y+10, -1.5), (y+10, -1.5)),
    ])
    fig.suptitle('Harambot v1.1 skate: wheel, axle and collars click up into two fixed fork walls; no rail, no screws',
                 fontsize=12.5)
    fig.tight_layout()
    out = rb.PRINT_OUT/'joint-section.png'
    fig.savefig(out, dpi=150)
    print(out)
