"""Where crab-hd1910-hang's printed parts need support (2026-10-22, the user: eliminate as many support requirements as
possible without changing the design substantially). For each printed part of the body and the left side (the right
mirrors it): the area needing support in each of the six axis-aligned orientations (checks/printability.py's rule:
a down-facing surface steeper than 45 deg from vertical, not on the bed), the best one, and in it the overhangs grouped
into connected patches with their area, centre, how steep they face down and their height above the bed, so each can
be traced to a feature. The dome and the face print together (one print, two colours), as the check takes them.

    .venv/bin/python robots/crab-hd1910-hang/analysis/print_support.py [part ...] -> out/print_support.json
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


def patches(mesh, R, overhang_deg=45.0, bed_tol=0.2, min_mm2=5.0):
    """The overhang faces with the part rotated by R (+z up), as connected patches: area, centre (part frame), mean
    downward steepness (deg from horizontal of the face), lowest height above the bed."""
    import trimesh
    v = mesh.vertices @ R.T
    tri = v[mesh.faces]
    n = mesh.face_normals @ R.T
    zmin = v[:, 2].min()
    on_bed = (tri[:, :, 2].max(1) < zmin + bed_tol) & (n[:, 2] < -0.99)
    down = (n[:, 2] < -np.cos(np.radians(overhang_deg))) & ~on_bed
    idx = np.flatnonzero(down)
    if not len(idx):
        return []
    adj = mesh.face_adjacency
    keep = down[adj[:, 0]] & down[adj[:, 1]]
    groups = trimesh.graph.connected_components(adj[keep], nodes=idx, min_len=1)
    out = []
    a = mesh.area_faces
    for g in groups:
        g = np.asarray(g)
        area = float(a[g].sum())
        if area < min_mm2:
            continue
        c = (mesh.triangles_center[g] * a[g, None]).sum(0) / area
        tilt = float(np.degrees(np.arccos(np.clip(-(n[g, 2] * a[g]).sum() / area, -1, 1))))
        out.append({"area_mm2": round(area, 1), "centre": np.round(c, 1).tolist(),
                    "faces_down_deg_from_flat": round(tilt, 1),
                    "height_mm": round(float(tri[g, :, 2].min() - zmin), 1)})
    return sorted(out, key=lambda p: -p["area_mm2"])


def main(only=()):
    from hang_compare import glb_items
    from checks.printability import ORIENT, support_area
    tree = json.loads((OUT / "tree.json").read_text())
    printed = [(it["link"], it["name"]) for it in tree["items"] if it.get("printable") and not it["link"].startswith("R")]
    meshes = {}
    for link in sorted({l for l, _ in printed}):
        items = glb_items(OUT, link)
        for l, name in printed:
            if l == link and name in items:
                meshes[f"{l}/{name}"] = items[name]
    import trimesh
    if "base_link/shell_dome" in meshes and "base_link/shell_face" in meshes:
        meshes["base_link/shell"] = trimesh.util.concatenate([meshes.pop("base_link/shell_dome"), meshes.pop("base_link/shell_face")])
    out = {}
    for key, m in sorted(meshes.items()):
        if only and not any(o in key for o in only):
            continue
        per = {up: support_area(m, R)[0] for up, R in ORIENT.items()}
        best = min(per, key=per.get)
        out[key] = {"support_mm2": {k: round(v, 1) for k, v in per.items()}, "best": best,
                    "size_mm": np.round(np.ptp(m.vertices, 0), 1).tolist(), "patches": patches(m, ORIENT[best])}
        print(f"{key:36s} best {best} {per[best]:7.0f} mm2 | " + " ".join(f"{k}:{v:.0f}" for k, v in per.items()), flush=True)
        for p in out[key]["patches"][:6]:
            print(f"      {p['area_mm2']:6.0f} mm2 at {p['centre']} (faces {p['faces_down_deg_from_flat']:.0f} deg from flat, "
                  f"{p['height_mm']:.1f} mm up)", flush=True)
    (OUT / "print_support.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
