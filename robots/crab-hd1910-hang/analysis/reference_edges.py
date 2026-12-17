"""Sharp edges on reference robots' printed parts against ours, measured the same way on meshes (2026-10-18), to set
the edge rule by what well-built printed robots do (the user, 2026-10-18: adapt the edge rules so that
well-built reference robots count as passing).

An edge is sharp where the two facets beside it meet at more than 30 deg (a rounded edge, however coarsely meshed, steps
by less; a square corner is 90). Each sharp edge is sorted by kind:
- round: part of a closed loop of sharp edges that lies on a circle (dia up to 30 mm): a hole's rim or a boss's;
- convex or concave: an outside corner or an inside one;
- outer or recessed: on the part's envelope, or more than 1 mm inside its convex hull (in a slot, a pocket, under a lip).

- Pollen Robotics' Microduck (github.com/pollen-robotics/microduck_rl, its MuJoCo meshes, CC BY-NC-SA 4.0): the
  printed parts by name (servos, bearings, boards, battery, lens and speaker left out);
- LuwuDynamics' XGO-Duck (github.com/LuwuDynamics/xgoduck_hardware, structure/*.stl: its printed parts);
- this crab's printed parts (the Studio export of the rounded build, out/studio/).

    .venv/bin/python robots/crab-hd1910-hang/analysis/reference_edges.py <microduck assets> <xgo stl folder>
        -> out/checks/reference_edges.json, out/pictures/reference_edges.png, and a table on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SHARP = np.radians(30.0)
RECESS = 1.0
XGO_NOT_PRINTED = ("battery", "eye.stl", "camera", "display_module", "tof_sensor")
MICRODUCK_BOUGHT = ("xl330", "seeed_bearing", "np_f970", "pcb", "lens.stl", "speaker", "elec_")
KINDS = ("round", "convex/outer", "convex/recessed", "concave/outer", "concave/recessed")


def mm(m):
    if np.ptp(m.vertices, axis=0).max() < 1.0:          # metres: to mm
        m.apply_scale(1000.0)
    return m


def sharp_edges(m):
    """{kind: [segments (2, 3)]} and the surface area (mm2) of one printed body."""
    import networkx as nx
    m = m.copy()
    m.merge_vertices()
    ang = m.face_adjacency_angles
    sel = ang > SHARP
    edges = m.face_adjacency_edges[sel]
    pairs = m.face_adjacency[sel]
    out = {k: [] for k in KINDS}
    if not len(edges):
        return out, float(m.area)
    v = m.vertices
    # convex: the second face's centroid lies under the first face's plane
    c = m.triangles_center
    n = m.face_normals
    convex = ((c[pairs[:, 1]] - c[pairs[:, 0]]) * n[pairs[:, 0]]).sum(1) < 0
    hull = m.convex_hull
    mid = v[edges].mean(axis=1)
    import trimesh
    depth = trimesh.proximity.signed_distance(hull, mid)                 # > 0 inside the hull
    # round loops: connected chains of sharp edges, closed, on a circle
    g = nx.Graph()
    g.add_edges_from(map(tuple, edges))
    round_ = np.zeros(len(edges), bool)
    index = {tuple(sorted(e)): k for k, e in enumerate(edges)}
    for comp in nx.connected_components(g):
        sub = g.subgraph(comp)
        if len(comp) < 6 or any(d != 2 for _, d in sub.degree()):
            continue                                                  # not a simple closed loop
        p = v[list(comp)]
        ctr = p.mean(axis=0)
        u, s, vt = np.linalg.svd(p - ctr)
        if s[2] > 0.05 * s[0]:
            continue                                                  # not flat
        q = (p - ctr) @ vt[:2].T
        r = np.linalg.norm(q, axis=1)
        if r.mean() <= 15.0 and r.std() < 0.05 * r.mean() + 0.02:
            for a, b in sub.edges():
                round_[index[tuple(sorted((a, b)))]] = True
    for k in range(len(edges)):
        if round_[k]:
            kind = "round"
        else:
            kind = ("convex" if convex[k] else "concave") + ("/recessed" if depth[k] > RECESS else "/outer")
        out[kind].append(v[edges[k]])
    return out, float(m.area)


def microduck(d):
    import trimesh
    return {f.stem: mm(trimesh.load(f, force="mesh")) for f in sorted(Path(d).glob("*.stl"))
            if not any(k in f.name for k in MICRODUCK_BOUGHT)}


def xgo(d):
    import trimesh
    return {f.stem: mm(trimesh.load(f, force="mesh")) for f in sorted(Path(d).iterdir())
            if f.suffix.lower() == ".stl" and not any(k in f.name.lower() for k in XGO_NOT_PRINTED)}


def ours():
    import trimesh
    spec = json.loads((HERE / "out" / "studio" / "parts.json").read_text())
    blob = (HERE / "out" / "studio" / "parts.bin").read_bytes()
    out = {}
    for p in spec["parts"]:
        if p["kind"] != "printed" or p["name"].startswith("R"):
            continue
        o, nv, nf = p["offset"], p["nvert"], p["nface"]
        v = np.frombuffer(blob, np.float32, nv * 3, o).reshape(-1, 3).astype(float)
        f = np.frombuffer(blob, np.uint32, nf * 3, o + nv * 12).reshape(-1, 3)
        out[p["name"]] = trimesh.Trimesh(v, f)
    return out


def main():
    sets = {"Microduck": microduck(sys.argv[1]), "XGO-Duck": xgo(sys.argv[2]), "this crab": ours()}
    table, draw = {}, {}
    for name, parts in sets.items():
        tot = {k: 0.0 for k in KINDS}
        area, rows = 0.0, []
        for pn, m in parts.items():
            kinds, a = sharp_edges(m)
            area += a
            ln = {k: float(sum(np.linalg.norm(s[1] - s[0]) for s in kinds[k])) for k in KINDS}
            for k in KINDS:
                tot[k] += ln[k]
            rows.append((pn, ln, a, kinds, m))
        table[name] = {"parts": len(parts), "area_cm2": area / 100, "mm": tot,
                       "mm_per_cm2": {k: tot[k] / (area / 100) for k in KINDS}}
        draw[name] = sorted(rows, key=lambda r: -r[1]["convex/outer"])[:4]
        print(f"== {name}: {len(parts)} printed bodies, {area / 100:.0f} cm2")
        for k in KINDS:
            print(f"   {k:17s} {tot[k] / 1000:6.2f} m   {tot[k] / (area / 100):5.1f} mm/cm2")
    (HERE / "out" / "checks").mkdir(parents=True, exist_ok=True)
    (HERE / "out" / "checks" / "reference_edges.json").write_text(json.dumps(table, indent=1))
    picture(draw, HERE / "out" / "pictures" / "reference_edges.png")


COLOURS = {"round": "grey", "convex/outer": "crimson", "convex/recessed": "darkorange", "concave/outer": "royalblue",
           "concave/recessed": "lightskyblue"}


def picture(draw, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    fig = plt.figure(figsize=(16, 16))
    for row, (name, rows) in enumerate(draw.items()):
        for col, (pn, ln, a, kinds, m) in enumerate(rows):
            ax = fig.add_subplot(len(draw), 4, row * 4 + col + 1, projection="3d")
            tri = m.vertices[m.faces]
            step = max(1, len(tri) // 4000)
            ax.add_collection3d(Poly3DCollection(tri[::step], facecolor=(0.8, 0.8, 0.8, 0.3), edgecolor="none"))
            for k, cl in COLOURS.items():
                if kinds[k]:
                    ax.add_collection3d(Line3DCollection(kinds[k], colors=cl,
                                                         linewidths=1.0 if k == "convex/outer" else 0.5))
            lo, hi = m.bounds
            c, r = (lo + hi) / 2, (hi - lo).max() / 2
            ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
            ax.set_axis_off()
            ax.set_title(f"{name}: {pn}\noutside corners on the outside {ln['convex/outer']:.0f} mm "
                         f"({ln['convex/outer'] / (a / 100):.1f} mm/cm2)", fontsize=8)
    fig.legend([Line2D([0], [0], color=c_, lw=2) for c_ in COLOURS.values()],
               ["round loop (hole or boss rim)", "outside corner, on the outside", "outside corner, recessed",
                "inside corner, on the outside", "inside corner, recessed"], loc="lower center", ncol=5)
    fig.suptitle("Sharp edges (facets meeting at over 30 deg) by kind, on each robot's four parts with the most "
                 "outside corners on the outside", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=70)
    print(path)


if __name__ == "__main__":
    main()
