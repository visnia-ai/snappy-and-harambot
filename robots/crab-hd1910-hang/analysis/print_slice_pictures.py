"""Where Bambu Studio puts support under crab-hd1910-hang's parts (2026-10-22): the support moves of each part's sliced
G-code (out/print_slice/<part>/plate_1.gcode from print_slice.py), drawn over the part as printed, with the height
each support reaches, so a fix can go where the slicer, not only the 45 degree rule, wants support.

    .venv/bin/python robots/crab-hd1910-hang/analysis/print_slice_pictures.py [part ...] -> out/pictures/print_slice.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "out"


def support_points(gcode: Path):
    """(x, y, z) of the ends of the support extrusions, z the layer's height."""
    pts, z, cur, x, y = [], 0.0, None, 0.0, 0.0
    for line in gcode.read_text(errors="ignore").splitlines():
        if line.startswith("; FEATURE:"):
            cur = line.split(":", 1)[1].strip()
        elif line.startswith(";Z:"):
            z = float(line[3:])
        elif line.startswith(("G1 ", "G0 ", "G2 ", "G3 ")):
            ext, moved = False, False
            for tok in line.split(";")[0].split()[1:]:
                if len(tok) < 2:
                    continue
                if tok[0] == "X":
                    x, moved = float(tok[1:]), True
                elif tok[0] == "Y":
                    y, moved = float(tok[1:]), True
                elif tok[0] == "Z":
                    z = float(tok[1:])
                elif tok[0] == "E":
                    ext = float(tok[1:]) > 0
            if ext and moved and cur and "upport" in cur:   # (E alone: the next feature's de-retraction)
                pts.append((x, y, z))
    return np.array(pts)


def main(only=(), base=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    root = Path(base) / "slice" if base else OUT / "print_slice"
    res = json.loads(((root / "print_slice.json") if base else (OUT / "print_slice.json")).read_text())
    keys = [k for k, v in res.items() if (v.get("support_g") or 0) > 0.3 and (not only or any(o in k for o in only))]
    fig = plt.figure(figsize=(10, 4.4 * len(keys)))
    for row, key in enumerate(keys):
        d = root / key.replace("/", "__")
        m = trimesh.load(d / "part.stl")
        sp = support_points(d / "plate_1.gcode")
        for c, (el, az) in enumerate(((5, -90), (5, 0))):
            ax = fig.add_subplot(len(keys), 2, 2 * row + c + 1, projection="3d")
            ax.plot_trisurf(m.vertices[:, 0], m.vertices[:, 1], m.vertices[:, 2], triangles=m.faces, color=(0.8, 0.8, 0.82),
                            alpha=0.35, linewidth=0)
            if len(sp):
                s = sp[::max(1, len(sp) // 6000)]
                ax.scatter(s[:, 0], s[:, 1], s[:, 2], s=1, c="#c0392b")
            lo, hi = m.bounds
            ctr, lim = (lo + hi) / 2, (hi - lo).max() / 2
            ax.set_xlim(ctr[0] - lim, ctr[0] + lim); ax.set_ylim(ctr[1] - lim, ctr[1] + lim); ax.set_zlim(0, 2 * lim)
            ax.view_init(elev=el, azim=az)
            ax.set_axis_off()
            if c == 0:
                ax.set_title(f"{key}: {res[key]['support_g']} g of support (red), as Bambu Studio slices it", fontsize=9, loc="left")
        print(key, len(sp), flush=True)
    fig.tight_layout()
    p = OUT / "pictures" / ("print_slice_new.png" if base else "print_slice.png")
    fig.savefig(p, dpi=70)
    print(p)


if __name__ == "__main__":
    a = sys.argv[1:]
    sd = None
    if "--stl-dir" in a:
        i = a.index("--stl-dir")
        sd, a = a[i + 1], a[:i] + a[i + 2:]
    main(tuple(a), sd)
