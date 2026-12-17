"""Which edges the rounding left sharp, by kind: convex (an outside corner) or concave (an inside corner), and on the
part's outer envelope or recessed (more than 1 mm inside its convex hull: in a channel, a slot, under a lip), with
their lengths, per printed part. For deciding how to round the rest (2026-10-18).

    .venv/bin/python robots/crab-hd1910-hang/analysis/sharp_edges.py      (after a build; uses the rounding cache)
        -> out/checks/sharp_edges.json, a table on stdout, and out/pictures/sharp_edges.png (the six parts with the
           most sharp edge on their outside, each edge coloured by its kind)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE.parents[1]))


def main():
    import trimesh
    from build123d import Vector

    import crab_hd1910 as c
    import rounding
    from checks.common import to_mesh
    out, rows, draw = {}, [], {}
    for n in c.order:
        if n.startswith("R"):
            continue
        lk = c.links[n]
        bought = [c.item_mesh(n, b) for b in lk.items if not b.printable and not b.name.startswith(("cable_", "wires_"))]
        for it in lk.items:
            if not it.printable:
                continue
            up = c.PRINT_UP.get(f"{n}/{it.name}")
            if up is None:
                continue
            edges = rounding.unrounded(it.solid, bought, up)
            if not edges:
                continue
            hull = to_mesh(it.solid, 0.1, 0.5).convex_hull
            kinds = {}
            for e in edges:
                p = e.position_at(0.5)
                mid = np.array([p.X, p.Y, p.Z])
                fs = [f for f in it.solid.faces() if any(e.is_same(x) for x in f.edges())]
                if len(fs) != 2:
                    continue
                n1, n2 = (np.array(tuple(f.normal_at(p))) for f in fs)
                tng = np.array(tuple(e.tangent_at(0.5)))
                t1 = np.cross(n1, tng)                      # across the edge, in face 1
                t1 = t1 / (np.linalg.norm(t1) or 1.0)
                if fs[0].distance_to(Vector(*(mid + t1 * 0.05))) > fs[0].distance_to(Vector(*(mid - t1 * 0.05))):
                    t1 = -t1                                # pointing into face 1
                convex = float(t1 @ n2) < 0                 # face 1 runs on below face 2's outward side
                depth = float(trimesh.proximity.signed_distance(hull, mid[None, :])[0])    # >0 inside the hull
                k = ("convex" if convex else "concave") + ("/outer" if depth < 1.0 else "/recessed")
                kinds.setdefault(k, [0, 0.0])
                kinds[k][0] += 1
                kinds[k][1] += e.length
                draw.setdefault(f"{n}/{it.name}", (it.solid, []))[1].append(
                    (k, np.array([tuple(e.position_at(u)) for u in np.linspace(0, 1, 16)])))
            out[f"{n}/{it.name}"] = kinds
            rows.append((f"{n}/{it.name}", sum(v[0] for v in kinds.values()), kinds))
    (c.OUT / "checks").mkdir(exist_ok=True)
    (c.OUT / "checks" / "sharp_edges.json").write_text(json.dumps(out, indent=1))
    tot = {}
    for name, cnt, kinds in sorted(rows, key=lambda r: -r[1]):
        print(f"{name:40s} {cnt:4d}  " + "  ".join(f"{k} {v[0]} ({v[1]:.0f} mm)" for k, v in sorted(kinds.items())))
        for k, v in kinds.items():
            tot.setdefault(k, [0, 0.0])
            tot[k][0] += v[0]
            tot[k][1] += v[1]
    print("all:", {k: (v[0], round(v[1])) for k, v in sorted(tot.items())})
    picture(draw, out, c.OUT / "pictures" / "sharp_edges.png")


COLOURS = {"convex/outer": "crimson", "convex/recessed": "darkorange", "concave/outer": "royalblue",
           "concave/recessed": "lightskyblue"}


def picture(draw, kinds, path, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    from checks.common import to_mesh
    worst = sorted(draw, key=lambda k: -kinds[k].get("convex/outer", [0, 0.0])[1])[:n]
    fig = plt.figure(figsize=(18, 11))
    for i, name in enumerate(worst):
        solid, edges = draw[name]
        m = to_mesh(solid, 0.1, 0.5)
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(m.vertices[m.faces], facecolor=(0.82, 0.84, 0.88, 0.25), edgecolor="none"))
        for k, col in COLOURS.items():
            segs = [np.stack([p[j], p[j + 1]]) for kk, p in edges if kk == k for j in range(len(p) - 1)]
            if segs:
                ax.add_collection3d(Line3DCollection(segs, colors=col, linewidths=1.3 if k == "convex/outer" else 0.8))
        lo, hi = m.bounds
        cc, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(cc[0] - r, cc[0] + r); ax.set_ylim(cc[1] - r, cc[1] + r); ax.set_zlim(cc[2] - r, cc[2] + r)
        ax.view_init(25, -60)
        ax.set_axis_off()
        k_ = kinds[name]
        ax.set_title(f"{name}\n" + ", ".join(f"{kk} {v[0]} ({v[1]:.0f} mm)" for kk, v in sorted(k_.items())), fontsize=8)
    fig.legend([Line2D([0], [0], color=c_, lw=2) for c_ in COLOURS.values()],
               ["outside corner on the outside (visible)", "outside corner, recessed over 1 mm",
                "inside corner on the outside", "inside corner, recessed"], loc="lower center", ncol=4)
    fig.suptitle("Sharp edges the rounding left, on the six parts with the most of them on their outside", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=80)
    print(path)


if __name__ == "__main__":
    main()
