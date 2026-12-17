"""Pictures of where crab-hd1910-hang's printed parts need support (2026-10-22): each part as the printability check
prints it (its least-support axis orientation, out/print_support.json from print_support.py), the faces that need
support in red, seen from below and from the side.

    .venv/bin/python robots/crab-hd1910-hang/analysis/print_support_pictures.py [part ...]
        -> out/pictures/print_support.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE / "analysis"))


def main(only=(), views=None, name="print_support"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import trimesh
    from checks.printability import ORIENT, OVERHANG_DEG
    from hang_compare import glb_items
    found = json.loads((OUT / "print_support.json").read_text())
    keys = [k for k, v in sorted(found.items(), key=lambda kv: -kv[1]["support_mm2"][kv[1]["best"]])
            if v["support_mm2"][v["best"]] > 30 and (not only or any(o in k for o in only))]
    cache = {}
    views = views or ((-35, -60, "from below"), (8, -90, "from the side"))
    fig = plt.figure(figsize=(4.5 * len(views), 4.2 * len(keys)))
    for row, key in enumerate(keys):
        link, part = key.split("/")
        if link not in cache:
            cache[link] = glb_items(OUT, link)
        m = trimesh.util.concatenate([cache[link]["shell_dome"], cache[link]["shell_face"]]) if part == "shell" else cache[link][part]
        if len(m.faces) > 40000:
            m = m.simplify_quadric_decimation(face_count=40000)
        best = found[key]["best"]
        R = ORIENT[best]
        v = m.vertices @ R.T
        v = v - [v[:, 0].mean(), v[:, 1].mean(), v[:, 2].min()]
        tri = v[m.faces]
        n = m.face_normals @ R.T
        on_bed = (tri[:, :, 2].max(1) < 0.2) & (n[:, 2] < -0.99)
        need = (n[:, 2] < -np.cos(np.radians(OVERHANG_DEG))) & ~on_bed
        shade = 0.55 + 0.4 * np.clip(n @ np.array([0.3, -0.4, 0.85]), 0, 1)
        col = np.where(need[:, None], [[0.85, 0.15, 0.1]], np.c_[shade, shade, shade] * [0.92, 0.93, 0.95])
        for c, (elev, azim, label) in enumerate(views):
            ax = fig.add_subplot(len(keys), len(views), len(views) * row + c + 1, projection="3d")
            ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolor="none"))
            lim = np.ptp(v, 0).max() / 2
            ctr = v.min(0) + np.ptp(v, 0) / 2
            ax.set_xlim(ctr[0] - lim, ctr[0] + lim); ax.set_ylim(ctr[1] - lim, ctr[1] + lim); ax.set_zlim(ctr[2] - lim, ctr[2] + lim)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            if c == 0:
                ax.set_title(f"{key}: {found[key]['support_mm2'][best]:.0f} mm2 of support, printed with {best} up", fontsize=9, loc="left")
            else:
                ax.set_title(label, fontsize=8)
        print(key, flush=True)
    fig.tight_layout()
    p = OUT / "pictures" / f"{name}.png"
    fig.savefig(p, dpi=70)
    print(p)


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--four" in a:
        a.remove("--four")
        main(tuple(a), ((-30, -60, "from below, front"), (-30, 120, "from below, back"), (10, 0, "side"), (10, -90, "front")),
             "print_support_detail")
    else:
        main(tuple(a))
