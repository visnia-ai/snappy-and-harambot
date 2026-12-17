"""Printed parts on their own, from six angles (2026-10-19; the user: render the holder of the J1 servos standalone, it
looks unnecessarily complex). Reads a link's coloured parts from the build (out/glb/<link>.glb): the named printed parts
solid in their own colours, the link's bought parts (servo, horn, screws) faint for context.

    .venv/bin/python robots/crab-hd1910-hang/analysis/part_views.py LF_shoulder_link shoulder_bracket shoulder_rear
        -> out/pictures/parts_<link>.png
"""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1]))
VIEWS = [("one end, from above", (200, -30)), ("the other end, from above", (20, -30)), ("the rear face's side", (90, -15)),
         ("the horn's side", (270, -15)), ("from above", (180, -88)), ("from below", (180, 75))]


def items(link):
    """{item name: mesh in the link's frame (mm)} from the build's GLB (its geometry names are the items', numbered)."""
    import trimesh
    sc = trimesh.load(HERE / "out" / "glb" / f"{link}.glb")
    out = {}
    for node in sc.graph.nodes_geometry:
        T, g = sc.graph[node]
        m = sc.geometry[g].copy()
        m.apply_transform(T)
        name = re.sub(r"_\d+$", "", g)
        out.setdefault(name, []).append(m)
    scale = 1000.0 if max(np.ptp(np.vstack([m.vertices for ms in out.values() for m in ms]), axis=0)) < 1.0 else 1.0
    Y_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # glTF is y up: back to the link's z up
    return {k: trimesh.util.concatenate(v).apply_transform(Y_UP).apply_scale(scale) for k, v in out.items()}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from checks.pictures import _scene, render
    link, names = sys.argv[1], sys.argv[2:]
    it = items(link)
    sel = {k: v for k, v in it.items() if any(k == n or k.startswith(n + "_") and "screw" not in k for n in names)}
    rest = {k: v for k, v in it.items() if k not in sel and not k.startswith(("cable", "wires", "plug"))}
    cols = [(0.86, 0.42, 0.26, 1.0), (0.93, 0.62, 0.30, 1.0), (0.75, 0.30, 0.20, 1.0)]
    scene_items = [(k, m, cols[i % len(cols)], "a") for i, (k, m) in enumerate(sel.items())]
    scene_items += [(k, m, (0.2, 0.2, 0.22, 0.18), "a") for k, m in rest.items()]
    allv = np.vstack([m.vertices for m in sel.values()])
    c = (allv.min(0) + allv.max(0)) / 2
    for _, m, _, _ in scene_items:
        m.vertices = m.vertices - c
    size = float(np.ptp(allv, axis=0).max())
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.6))
    sc = _scene(scene_items, {"a": np.eye(4)})
    for ax, (title, view) in zip(axs.ravel(), VIEWS):
        img = render(sc, views={"v": view}, size=(640, 480), distance=size / 1000 * 1.7, lookat=(0, 0, 0))["v"]
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    dims = np.ptp(allv, axis=0)
    fig.suptitle(f"{link}: {', '.join(sel)} (solid; {dims[0]:.0f} x {dims[1]:.0f} x {dims[2]:.0f} mm), the link's servo, horn "
                 "and screws faint", fontsize=12)
    fig.tight_layout()
    out = HERE / "out" / "pictures" / f"parts_{link}.png"
    fig.savefig(out, dpi=72)
    print(out, sorted(sel))


if __name__ == "__main__":
    main()
