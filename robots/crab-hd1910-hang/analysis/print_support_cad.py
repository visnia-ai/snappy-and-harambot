"""The printed parts' support areas straight from the CAD, without a build (2026-10-22): imports cad/crab_hd1910.py with
CRAB_GEOMETRY_ONLY=1 and CRAB_ROUND=0 (the parts alone, unrounded: nothing in out/ is written), and for each printed
part of the body and the left side gives the least support area over the six axis-aligned orientations
(checks/printability.py's rule) and the orientation. For trying a part's change while out/ stays as built.

    [PATCHES=n] .venv/bin/python robots/crab-hd1910-hang/analysis/print_support_cad.py [part ...] -> printed table
        (PATCHES: each part's n largest overhang patches too; STL_DIR: each part's STL, oriented, written there)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
os.environ["CRAB_GEOMETRY_ONLY"] = "1"
os.environ["CRAB_ROUND"] = "0"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE / "analysis"))


def main(only=()):
    import crab_hd1910 as cad
    from checks.common import to_mesh
    from checks.printability import ORIENT, support_area
    total = 0.0
    for n, lk in cad.links.items():
        if n.startswith("R"):
            continue
        for it in lk.items:
            key = f"{n}/{it.name}"
            if not it.printable or (only and not any(o in key for o in only)):
                continue
            m = to_mesh(it.solid)
            per = {up: support_area(m, R)[0] for up, R in ORIENT.items()}
            best = min(per, key=per.get)
            total += per[best] * (2 if n[0] == "L" else 1)
            if os.environ.get("STL_DIR"):                # each part as it would print, for print_slice.py --stl-dir
                import numpy as np
                d = Path(os.environ["STL_DIR"])
                d.mkdir(parents=True, exist_ok=True)
                mm = m.copy()
                T = np.eye(4)
                T[:3, :3] = ORIENT[os.environ.get("STL_UP") or best]     # (STL_UP: this orientation instead of the best)
                mm.apply_transform(T)
                mm.apply_translation([128 - mm.bounds[:, 0].mean(), 128 - mm.bounds[:, 1].mean(), -mm.bounds[0, 2]])
                mm.export(d / f"{key.replace('/', '__')}.stl")
            print(f"{key:36s} best {best} {per[best]:7.0f} mm2 | " + " ".join(f"{k}:{v:.0f}" for k, v in per.items()), flush=True)
            if os.environ.get("PATCHES"):
                from print_support import patches
                for pt in patches(m, ORIENT[os.environ.get("STL_UP") or best])[:int(os.environ["PATCHES"])]:
                    print(f"      {pt['area_mm2']:6.0f} mm2 at {pt['centre']} (faces {pt['faces_down_deg_from_flat']:.0f} deg "
                          f"from flat, {pt['height_mm']:.1f} mm up)", flush=True)
    print(f"total, both sides: {total:.0f} mm2")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
