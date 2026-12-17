"""The printability warnings, reviewed (2026-10-19; the user: are there design implications that make printing
intractable?). For every printed part (the left side and the body; the right side mirrors the left): its size, the
support it needs in each of the six ways up (the printability check's own measure: faces facing down steeper than the
P1S's 45 deg, off the bed), the bed contact, the longest bridge, and how much of the support is only the roofs of small
round holes (under 8 mm across, which print without support); a picture of each part that needs the most, standing as
the check prints it, the faces that need support in red.

    .venv/bin/python robots/crab-hd1910-hang/analysis/printability_review.py      (after a build; the rounding cached)
        -> out/checks/printability_review.json, out/pictures/printability_review.png, a table on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE.parents[1]))


def hole_faces(solid, mesh, small=4.0):
    """Mesh faces lying on concave cylinders of radius up to `small` (small round holes: their roofs bridge)."""
    from checks.common import cylinders
    mask = np.zeros(len(mesh.faces), bool)
    c = mesh.triangles_center
    for cy in cylinders(solid):
        if not cy.hole or cy.radius > small:
            continue
        d = c - cy.point
        along = d @ cy.axis
        radial = np.linalg.norm(d - np.outer(along, cy.axis), axis=1)
        mask |= (np.abs(radial - cy.radius) < 0.15) & (along >= cy.t0 - 0.2) & (along <= cy.t1 + 0.2)
    return mask


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    import crab_hd1910 as c
    from checks.common import to_mesh
    from checks.edges import print_orientation
    from checks.geometry import thinnest, walls
    from checks.printability import ORIENT, OVERHANG_DEG, bridge_spans, support_area
    rows, meshes = [], {}
    for n in c.order:
        if n.startswith("R"):
            continue
        for it in c.links[n].items:
            if not it.printable:
                continue
            key = f"{n}/{it.name}"
            m = to_mesh(it.solid, 0.08, 0.3)
            holes = hole_faces(it.solid, m)
            ways = {}
            for k, R in ORIENT.items():
                sup, bed = support_area(m, R)
                v = m.vertices @ R.T
                n_ = m.face_normals @ R.T
                down = n_[:, 2] < -np.cos(np.radians(OVERHANG_DEG))
                zmin = v[:, 2].min()
                on_bed = (v[m.faces][:, :, 2].max(1) < zmin + 0.2) & (n_[:, 2] < -0.99)
                ways[k] = {"support_mm2": round(sup, 0), "bed_mm2": round(bed, 0),
                           "in_small_holes_mm2": round(float(m.area_faces[down & ~on_bed & holes].sum()), 0)}
            up = c.PRINT_UP.get(key) or print_orientation(it.solid)
            br = bridge_spans(m, ORIENT[up])
            ext = np.sort(np.ptp(m.vertices, axis=0))[::-1]
            t_min, t_at = thinnest(walls(it.solid))
            best = min(ways, key=lambda k: ways[k]["support_mm2"] - ways[k]["in_small_holes_mm2"])
            rows.append({"part": key, "size_mm": [round(float(e), 1) for e in ext], "material": "TPU" if abs(getattr(it, "density", 0.0) - c.TPU) < 1e-6 else "PLA", "printed_up": up, "ways": ways,
                         "longest_bridge_mm": round(max((b[0] for b in br), default=0.0), 1),
                         "thinnest_wall_mm": round(float(t_min), 2),
                         "thinnest_at": [round(float(v_), 1) for v_ in t_at] if t_at is not None else None,
                         "best_without_hole_roofs": best})
            meshes[key] = (m, holes)
    out = HERE / "out" / "checks" / "printability_review.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"{'part':38s} {'size mm':>18s}  up   support  (of it in small holes)  bed   bridge  wall | best way up (net support)")
    for r in sorted(rows, key=lambda r: -r["ways"][r["printed_up"]]["support_mm2"]):
        w = r["ways"][r["printed_up"]]
        b = r["ways"][r["best_without_hole_roofs"]]
        print(f"{r['part']:38s} {'x'.join(f'{e:.0f}' for e in r['size_mm']):>18s}  {r['printed_up']:3s} {w['support_mm2']:7.0f}"
              f"  ({w['in_small_holes_mm2']:5.0f})  {w['bed_mm2']:6.0f}  {r['longest_bridge_mm']:5.1f}  {r['thinnest_wall_mm']:4.2f} | {r['best_without_hole_roofs']} "
              f"({b['support_mm2'] - b['in_small_holes_mm2']:.0f})")
    # pictures: the eight parts that need the most support, as printed, support in red
    worst = sorted(rows, key=lambda r: -(r["ways"][r["printed_up"]]["support_mm2"]))[:8]
    fig = plt.figure(figsize=(20, 10))
    for i, r in enumerate(worst):
        m, holes = meshes[r["part"]]
        R = ORIENT[r["printed_up"]]
        v = m.vertices @ R.T
        n_ = m.face_normals @ R.T
        zmin = v[:, 2].min()
        tri = v[m.faces]
        on_bed = (tri[:, :, 2].max(1) < zmin + 0.2) & (n_[:, 2] < -0.99)
        down = (n_[:, 2] < -np.cos(np.radians(OVERHANG_DEG))) & ~on_bed
        col = np.tile([0.80, 0.80, 0.82, 0.55], (len(tri), 1))
        col[down] = [0.85, 0.12, 0.12, 0.95]
        col[down & holes] = [0.95, 0.65, 0.2, 0.95]
        col[on_bed] = [0.2, 0.45, 0.9, 0.9]
        for k, (elev, azim) in enumerate(((-25, -60), (25, 120))):
            ax = fig.add_subplot(2, 8, i + 1 + 8 * k, projection="3d")
            ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolor="none"))
            lo, hi = v.min(0), v.max(0)
            cc, rr = (lo + hi) / 2, (hi - lo).max() / 2
            ax.set_xlim(cc[0] - rr, cc[0] + rr); ax.set_ylim(cc[1] - rr, cc[1] + rr); ax.set_zlim(cc[2] - rr, cc[2] + rr)
            ax.view_init(elev, azim)
            ax.set_axis_off()
            if k == 0:
                w = r["ways"][r["printed_up"]]
                ax.set_title(f"{r['part']}\n{r['printed_up']} up: {w['support_mm2']:.0f} mm2 "
                             f"({w['in_small_holes_mm2']:.0f} in small holes)", fontsize=8)
    fig.suptitle("Printed as the check stands them: red needs support, orange is the roof of a small hole (bridges), "
                 "blue on the bed; upper row from below, lower from above", fontsize=11)
    fig.tight_layout()
    pic = HERE / "out" / "pictures" / "printability_review.png"
    fig.savefig(pic, dpi=70)
    print(pic)


if __name__ == "__main__":
    main()
