"""Which items clash: at the standing pose, and where each joint's sweep (against its parent link) first hits.

    .venv/bin/python robots/crab-hd1910-hang/analysis/clashes.py [joint ...]
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cad"))
import crab_hd1910 as m  # noqa: E402


def item_hits(a, b, Ta, Tb):
    mg = trimesh.collision.CollisionManager()
    for it in m.links[a].items:
        mg.add_object(f"{a}/{it.name}", m.item_mesh(a, it), transform=Ta)
    out = set()
    for it in m.links[b].items:
        hit, names = mg.in_collision_single(m.item_mesh(b, it), transform=Tb, return_names=True)
        if hit:
            out |= {(n, f"{b}/{it.name}") for n in names}
    return sorted(out)


Tw = m.world_transforms(m.HOME)
names = m.order
mgr = trimesh.collision.CollisionManager()
for n in names:
    mgr.add_object(n, m.mesh_of(n), transform=Tw[n])
_, pairs = mgr.in_collision_internal(return_names=True)
print("HOME:")
for a, b in sorted(pairs):
    if a[0] == "R" and b[0] in "Rb":
        continue
    print(" ", a, b, item_hits(a, b, Tw[a], Tw[b]))
joints = sys.argv[1:] or [lk.joint for lk in m.links.values() if lk.joint and lk.name[0] == "L"]
for j in joints:
    lk = [l for l in m.links.values() if l.joint == j][0]
    lo, hi = lk.limit
    for direction, end in ((-1, lo), (1, hi)):
        for q in np.arange(m.HOME[j], end, direction * 0.05):
            h = item_hits(lk.parent, lk.name, np.eye(4), m.joint_T(lk, q))
            if h:
                print(f"{j} from HOME {m.HOME[j]:.2f} {'down' if direction < 0 else 'up'}: first hit at {q:.2f}: {h[:4]}")
                break
        else:
            print(f"{j} {'down' if direction < 0 else 'up'}: free to {end}")
