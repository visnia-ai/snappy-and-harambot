"""What stands near each of the driver board's top-side fuses in this model: a tripped fuse stays at up to 125 C
for as long as its fault lasts (its datasheet), so its neighbours matter (the socket housings are rated 105 C, PLA
softens at 57 C).

    .venv/bin/python robots/snappy-v1-board/analysis/fuse_neighbours.py        (after cad/snappy_board.py)

Each fuse is taken at its maker's largest body (3.5 x 2.0 x 1.3 mm, as cad/snappy_board.py draws it), found by its
courtyard in the board's fit file; distances are from that box to the triangles of every other part of the body, as
Robot Studio's parts hold them (out/studio/parts.bin). Writes out/fuse_neighbours.json; about 3 s.
"""
import json
import os
import sys

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
FIT = os.path.join(HERE, "..", "..", "..", "parts", "boards", "servo-driver", "kicad", "servo-driver_fit.json")
FUSE = (3.5, 2.0, 1.3)          # mm, the maker's largest body (BHFUSE BSMD1206L)
BOARD_T = 1.6                   # mm
REACH = 8.0                     # mm: nothing farther is looked at


def main():
    meta = json.load(open(os.path.join(OUT, "studio", "parts.json")))["parts"]
    raw = open(os.path.join(OUT, "studio", "parts.bin"), "rb").read()
    fit = json.load(open(FIT))
    off, mesh = 0, {}
    for p in meta:
        nv, nf = p["nvert"], p["nface"]
        v = np.frombuffer(raw, np.float32, nv * 3, off).reshape(-1, 3)
        off += nv * 12
        f = np.frombuffer(raw, np.uint32, nf * 3, off).reshape(-1, 3)
        off += nf * 12
        mesh[p["name"]] = (p, v, f)
    assert off == len(raw), "parts.bin does not match parts.json"
    z0 = float(mesh["base_link/driver_board"][1][:, 2].min())
    res = {}
    for ref in ("F1", "F2", "F3", "F4", "F5", "F6"):
        x0, y0, x1, y1 = fit["courtyards"][ref]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        lx, ly = (FUSE[0], FUSE[1]) if x1 - x0 > y1 - y0 else (FUSE[1], FUSE[0])
        lo = np.array([cx - lx / 2, cy - ly / 2, z0 + BOARD_T])
        hi = np.array([cx + lx / 2, cy + ly / 2, z0 + BOARD_T + FUSE[2]])
        box = trimesh.creation.box(extents=hi - lo, transform=trimesh.transformations.translation_matrix((lo + hi) / 2))
        pts = np.vstack([box.sample(400), box.vertices])
        near = []
        for name, (p, v, f) in mesh.items():
            if not name.startswith("base_link/") or name in ("base_link/driver_board", "base_link/driver_parts"):
                continue
            if np.any(v.min(0) > hi + REACH) or np.any(v.max(0) < lo - REACH):
                continue
            tri = v[f]                                           # only the triangles near the fuse
            keep = ~(np.any(tri.min(1) > hi + REACH, axis=1) | np.any(tri.max(1) < lo - REACH, axis=1))
            if not keep.any():
                continue
            _, d, _ = trimesh.proximity.closest_point(trimesh.Trimesh(v, f[keep], process=False), pts)
            near.append((round(float(d.min()), 1), name.split("/", 1)[1], p["kind"]))
        near.sort()
        res[ref] = {"centre_mm": [round(cx, 1), round(cy, 1)],
                    "nearest": [{"part": n, "mm": d, "kind": k} for d, n, k in near if d < 5.5],
                    "nearest printed": [{"part": n, "mm": d} for d, n, k in near if k == "printed"][:2]}
        print(ref, "|", ", ".join(f"{n} {d:.1f} mm" for d, n, k in near if d < 5.5), "| printed:",
              ", ".join(f"{n['part']} {n['mm']:.1f} mm" for n in res[ref]["nearest printed"]))

    def least(word):
        return min((n["mm"] for r in res.values() for n in r["nearest"] if word in n["part"]), default=None)
    res["least (mm)"] = {"socket housing": least("hub_socket"), "standoff screw's head": least("hub_screw"),
                         "plug on a header": least("driver_plug"), "servo plug": least("hub_plug"),
                         "printed part": min(n["mm"] for r in res.values() for n in r["nearest printed"])}
    print(res["least (mm)"])
    json.dump(res, open(os.path.join(OUT, "fuse_neighbours.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
