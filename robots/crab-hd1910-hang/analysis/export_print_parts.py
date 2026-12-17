"""Every printed part of crab-hd1910-hang as a file of its own, for the slicer and for CAD (2026-10-22, the user: the
build kept only the whole robot's STEP). STEP in the part's own (link) frame, as designed; STL turned the way the
printability check prints it (out/checks' orientation, the side up it names), on the bed at z = 0. Rounded edges as
built (the rounding cache); the right side's parts are the left's mirrored.

    .venv/bin/python robots/crab-hd1910-hang/analysis/export_print_parts.py -> out/print/step/*.step, out/print/stl/*.stl

The CAD's own build runs it at its end (crab_hd1910.shared_build, 2026-10-23), on the parts it has just built; run
alone, it builds the CAD first. out/print/parts.json lists this build's parts (stem, link, part, the side up, height,
colour, TPU or not: what print_projects.py groups by; and "faults": "" when its STL reads back closed, else what is
wrong, so no project is made from a broken file), and a part's files from an earlier build that this one no longer
has are removed (2026-10-26: the hip bosses' STLs stayed after they merged into the bottom plate). The checks hold
every file to its part in full (check 13, checks/printfiles.py: closed, its volume, size, turn and the bed).
"""
import re
import sys
from pathlib import Path

import numpy as np

TOL, ANG = 0.02, 0.1        # mm and rad: the print meshes' tessellation (2026-10-26: the build's 0.1 mm and 0.4 rad left a
#                             claw tip cap 4.4 % short of its volume; the slicer prints the mesh)
HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE / "cad"))


def print_mesh(solid, up, name=""):
    """The part's mesh for the slicer: tessellated afresh to TOL mm of the surface and ANG, turned the way it prints
    (`up`), on the bed at z = 0. TOL is in mm (checks.common.triangles), not a share of each face's size as
    fast_triangles reads it: that left the shell dome's large faces coarse, its STL 3.8 % short of its volume
    (2026-10-26; 0.04 % now). The vertices are put at the STL's float32 precision before they are merged and the zero-area
    triangles dropped, so the file reads back as it was written."""
    import trimesh

    from checks.common import triangles
    from checks.printability import ORIENT
    v, f, bad = triangles(solid, TOL, ANG)
    if bad:
        print(f"WARNING: {name}: {bad} faces the mesher left out, missing from its STL", flush=True)
    vv = np.asarray(v, float) @ ORIENT[up].T
    vv = (vv - vv.min(axis=0)).astype(np.float32).astype(float)   # on the bed, at the STL's own precision first: then the
    m = trimesh.Trimesh(vv, np.asarray(f), process=True)            # file reads back as written, with no triangle that
    m.update_faces(m.nondegenerate_faces())                         # float32 rounding left of zero area
    m.remove_unreferenced_vertices()
    return m


def file_faults(path):
    """The STL as the slicer reads it: '' when closed, else what is wrong (checks/printfiles.py's measure)."""
    import trimesh

    from checks.printfiles import mesh_faults
    o, f, z, longest = mesh_faults(trimesh.load(str(path), force="mesh"))
    return "" if not (o or f or z) else f"{o} open edges, {f} folded, {z} of zero area (longest {longest:.3f} mm)"


def report(entries):
    """Each part's file checked as written (entries: parts.json's rows, given 'faults'); a loud line for each bad one."""
    bad = [e for e in entries if e.get("faults")]
    for e in bad:
        print(f"WARNING: print file {e['stem']}.stl is not closed: {e['faults']}", flush=True)
    print(f"{len(entries) - len(bad)} of {len(entries)} print files closed", flush=True)


def from_step():
    """The STLs again from this build's STEP files and parts.json (each part's side up), without building the CAD."""
    import json

    from build123d import import_step
    out = HERE / "out" / "print"
    d = json.loads((out / "parts.json").read_text())
    for e in d["parts"]:
        m = print_mesh(import_step(str(out / "step" / f"{e['stem']}.step")), e["up"], e["stem"])
        m.export(out / "stl" / f"{e['stem']}.stl")
        e["height_mm"] = round(float(m.extents[2]), 1)
        e["faults"] = file_faults(out / "stl" / f"{e['stem']}.stl")
    (out / "parts.json").write_text(json.dumps(d, indent=1))
    report(d["parts"])
    print(f"{len(d['parts'])} STLs from their STEPs -> {out / 'stl'}")


def main(c=None):
    """c: the CAD module, built (crab_hd1910 imported, or the build running as a script)."""
    if c is None:
        import crab_hd1910 as c
    from build123d import Shape, export_step
    from checks.edges import print_orientation
    from checks.printability import ORIENT
    out = HERE / "out" / "print"
    (out / "step").mkdir(parents=True, exist_ok=True)
    (out / "stl").mkdir(parents=True, exist_ok=True)
    flip = {"+y": "-y", "-y": "+y"}
    rows, parts = [], []
    for n in c.order:
        for it in c.links[n].items:
            if not it.printable:
                continue
            tag = n.removesuffix("_link")
            stem = it.name if re.match(r"^[LR][MRF]_", it.name) else f"{tag}__{it.name}"   # (the body's hip bosses
            # carry their leg's tag already)
            s = Shape.cast(it.solid.wrapped)               # a fresh shape: once the build has put the part in a link's
            s.color, s.label = it.solid.color, it.solid.label   # Compound (its exports), build123d will not write it alone
            export_step(s, str(out / "step" / f"{stem}.step"))
            key = f"{n}/{it.name}"
            lkey = f"L{n[1:]}/{it.name}" if n.startswith("R") else key
            up = c.PRINT_UP.get(lkey) or print_orientation(it.solid, c.FORCED_UP.get(it.name))
            if n.startswith("R") and lkey in c.PRINT_UP:
                up = flip.get(up, up)                      # mirrored about y: its up turns with it
            m = print_mesh(it.solid, up, stem)
            m.export(out / "stl" / f"{stem}.stl")
            rows.append((stem, up, round(float(m.extents[2]), 1)))
            col = tuple(float(x) for x in it.solid.color) if it.solid.color is not None else (0.5, 0.5, 0.5, 1.0)
            parts.append({"stem": stem, "link": n, "part": it.name, "up": up, "height_mm": rows[-1][2],
                          "colour": "#%02X%02X%02X" % tuple(round(255 * x) for x in col[:3]),
                          "tpu": "TPU" in (it.notes or ""), "faults": file_faults(out / "stl" / f"{stem}.stl")})
    import json
    import os
    (out / "parts.json").write_text(json.dumps({"rounded": os.environ.get("CRAB_ROUND", "1") != "0",   # (CRAB_ROUND=0:
                                                "parts": parts}, indent=1))                       # edges left sharp)
    made = {r[0] for r in rows}
    for sub, ext in (("stl", ".stl"), ("step", ".step")):     # an earlier build's parts that this one no longer has
        for f in (out / sub).glob(f"*{ext}"):
            if f.stem not in made:
                f.unlink()
    for r in rows:
        print(f"{r[0]:40s} {r[1]} up, {r[2]} mm tall")
    print(f"{len(rows)} parts -> {out}")
    report(parts)


if __name__ == "__main__":
    from_step() if "--from-step" in sys.argv else main()
