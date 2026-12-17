"""The best print orientation of crab-hd1910-hang's printed parts over any direction, not only the six axis-aligned
ones the printability check tries (2026-10-22): for each part, the support area (checks/printability.py's rule: faces
steeper than 45 deg from vertical facing down, off the bed) laid on each of its flat faces of 30 mm2 or more (a
slicer's "lay on face": a part resting on an edge or a corner does not print), the least of them against the best
axis-aligned one, and that orientation saved (out/print_orient.json) so print_slice.py can slice the part that way.
A part printed tilted needs no design change.

    .venv/bin/python robots/crab-hd1910-hang/analysis/print_orient.py [part ...] -> out/print_orient.json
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


def up_to_z(u):
    """A rotation taking the part's direction u to +z."""
    u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    c = float(u @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def sphere(n=400):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def main(only=()):
    import trimesh
    from checks.printability import ORIENT, support_area
    from hang_compare import glb_items
    found = json.loads((OUT / "print_support.json").read_text())
    dirs = sphere()
    out, cache = {}, {}
    for key in sorted(found):
        if only and not any(o in key for o in only):
            continue
        link, part = key.split("/")
        if link not in cache:
            cache[link] = glb_items(OUT, link)
        m = trimesh.util.concatenate([cache[link]["shell_dome"], cache[link]["shell_face"]]) if part == "shell" else cache[link][part]
        axis = min(support_area(m, R)[0] for R in ORIENT.values())
        best_a, best_u = np.inf, None
        # the part's flat faces (coplanar facets, 30 mm2 or more), each laid on the bed: up = minus its normal
        normals = np.round(m.face_normals, 3)
        cand = {}
        for nrm, a_ in zip(map(tuple, normals), m.area_faces):
            cand[nrm] = cand.get(nrm, 0.0) + a_
        dirs = [-np.array(nrm) for nrm, a_ in cand.items() if a_ >= 30.0]
        for u in dirs:
            a = support_area(m, up_to_z(u))[0]
            if a < best_a:
                best_a, best_u = a, u
        out[key] = {"axis_best_mm2": round(axis, 1), "any_best_mm2": round(best_a, 1), "up": np.round(best_u, 4).tolist(),
                    "R": np.round(up_to_z(best_u), 6).tolist()}
        print(f"{key:36s} axis-aligned {axis:7.0f} mm2 -> any direction {best_a:7.0f} mm2 (up {np.round(best_u, 2)})", flush=True)
    (OUT / "print_orient.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
