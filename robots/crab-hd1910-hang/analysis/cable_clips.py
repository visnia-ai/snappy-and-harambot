"""Every cable (and plug wire) against every part, in its own link and the links next to it, at the standing pose:
the overlap volume of each pair (mm3). Draft 1's clash check only compared links with each other.

    .venv/bin/python robots/crab-hd1910-hang/analysis/cable_clips.py [limb prefix ...]
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from build123d import Location, Plane

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cad"))
import crab_hd1910 as m  # noqa: E402

Tw = m.world_transforms(m.HOME)


def world(n, solid):
    T = Tw[n]
    return Location(Plane(origin=tuple(T[:3, 3]), x_dir=tuple(T[:3, 0]), z_dir=tuple(T[:3, 2]))) * solid


prefixes = tuple(a for a in sys.argv[1:] if not a.startswith("--")) or ("LM", "LR", "LF", "base")
hits = []
for n in m.order:
    if not n.startswith(prefixes):
        continue
    near = set(m.order) if "--all" in sys.argv else ({n, m.links[n].parent} | {c for c in m.order if m.links[c].parent == n})
    near.discard(None)
    for it in m.links[n].items:
        if not it.name.startswith(("cable_", "wires_")):
            continue
        cw = world(n, it.solid)
        for o in near:
            for jt in m.links[o].items:
                if jt is it or jt.name in m.LUMPS or (o == n and jt.name.startswith(("plug_", "wires_")) and it.name.startswith("wires_")):
                    continue
                if jt.name.startswith("cable_") and jt.name.rsplit("_", 1)[0] == it.name.rsplit("_", 1)[0]:
                    continue
                if {it.name.split("_")[0], jt.name.split("_")[0]} == {"cable", "wires"} and o == n:
                    continue          # a cable joins its plug's wires: they meet by design
                # meshes first (fast); the solid boolean only for pairs whose meshes touch
                mc = trimesh.collision.CollisionManager()
                mc.add_object("c", m.item_mesh(n, it), transform=Tw[n])
                if not mc.in_collision_single(m.item_mesh(o, jt), transform=Tw[o]):
                    continue
                ow = world(o, jt.solid)
                x = cw & ow
                v = 0.0 if x is None else x.volume
                if v > 0.05:
                    bb = x.bounding_box()
                    hits.append((round(v, 2), f"{n}/{it.name}", f"{o}/{jt.name}",
                                 [round(c, 1) for c in (bb.center().X, bb.center().Y, bb.center().Z)]))
for h in sorted(hits, reverse=True):
    print(h)
print(len(hits), "overlaps")
