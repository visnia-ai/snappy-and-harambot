"""Bambu Studio projects for Agent Eyes v2's printed parts (cad/agent_eyes_v2.py), grouped by colour and settings:

  1_black_frame_upright   the frame alone, standing on its right corner piece, the other corner at the top (the user,
                          2026-11-20: lying upside down, its supports went into its gaps), with a brim
  2_black_temples         both temples, standing on their bottom edges
  3_red_covers            both pod covers, outer face down

    .venv/bin/python robots/agent-eyes/cad/print_projects_v2.py <BambuStudio.app> [--deliver <folder>]
        -> out/v2/projects/*.3mf, *.png, projects.json; the frame's supports are read back from its G-code and counted
           inside its gaps (agent_eyes_v2.in_gap)

Run cad/agent_eyes_v2.py first: it writes out/v2/stl and step. The slicer and the packing are print_projects.py's.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import print_projects as pp  # noqa: E402

V2 = pp.HERE / "out" / "v2"
RED = "#C12E1F"                                   # Bambu PLA Basic Red, as Snappy's projects use
# The frame stands 155 mm tall on a patch of about 2 cm2: a brim. Its supports start on the bed only and bridges get
# none, so that none grows inside a pocket, socket or channel (first slice, supports anywhere: 11 % of the support was
# in the corner pieces' pockets and sockets)
BRIM = {"brim_type": "outer_only", "brim_width": "8", "support_on_build_plate_only": "1", "bridge_no_support": "1"}
PROJECTS = {
    "1_black_frame_upright": (pp.BLACK, "PLA Basic Black", [("front_frame", "front frame")], BRIM),
    "2_black_temples": (pp.BLACK, "PLA Basic Black", [("temple_L", "temple L"), ("temple_R", "temple R")], {}),
    "3_red_covers": (RED, "PLA Basic Red", [("cover_L", "cover L"), ("cover_R", "cover R")], {}),
}


def supports(gcode: Path):
    """The support's extrusion in a G-code file: (points n x 3 in bed coordinates, mm of filament), and the outer
    walls' points (to find the part's place on the bed)."""
    feat, z, pos, sup, wall, e_sup = None, 0.0, [0.0, 0.0], [], [], 0.0
    for line in gcode.read_text(errors="ignore").splitlines():
        if line.startswith("; FEATURE:"):
            feat = line.split(":", 1)[1].strip()
            continue
        if not line.startswith(("G1 ", "G0 ", "G2 ", "G3 ")):
            continue
        x = y = e = None
        for tok in line.split(";")[0].split()[1:]:
            c, v = tok[0], tok[1:]
            try:
                v = float(v)
            except ValueError:
                continue
            if c == "X":
                x = v
            elif c == "Y":
                y = v
            elif c == "Z":
                z = v
            elif c == "E":
                e = v
        moved = x is not None or y is not None
        if x is not None:
            pos[0] = x
        if y is not None:
            pos[1] = y
        if moved and e is not None and e > 0 and feat:
            if "upport" in feat:
                sup.append((pos[0], pos[1], z))
                e_sup += e
            elif feat == "Outer wall":
                wall.append((pos[0], pos[1], z))
    return np.array(sup), e_sup, np.array(wall)


def frame_supports(work: Path):
    """Where the frame's supports are: how much, how many of their points lie in a gap of the frame, and the heights
    they span. The G-code's points are put back into the frame's coordinates through the outer walls' bounding box."""
    import agent_eyes_v2 as v2
    v2.build()                                                    # fills GAP_BOXES
    gcode = next((work / "check").glob("*.gcode"), None)
    if gcode is None:
        return {"error": "no G-code in the check folder"}
    sup, e_sup, wall = supports(gcode)
    stl = trimesh.load(pp.STL / "front_frame.stl")               # as it prints, its corner at the origin
    if not len(sup):
        return {"support_points": 0, "in_gaps": 0}
    shift = (wall[:, :2].min(0) + wall[:, :2].max(0)) / 2 - (stl.bounds[0, :2] + stl.bounds[1, :2]) / 2
    P = sup - [shift[0], shift[1], 0.0]                           # the print file's coordinates
    # print file -> frame: undo the shift to the origin, then Rot(90, 0, 0): (x, y, z) frame -> (x, -z, y) print
    import agent_eyes_v2 as v2  # noqa: F811
    parts, _, _ = v2.build()
    b = (v2.Rot(90, 0, 0) * parts["front_frame"]).bounding_box()
    Q = P + [b.min.X, b.min.Y, b.min.Z]
    F = np.c_[Q[:, 0], Q[:, 2], -Q[:, 1]]
    inside = v2.in_gap(F)
    z = sup[:, 2]
    bands = {f"{lo}-{hi} mm": int(((z >= lo) & (z < hi)).sum()) for lo, hi in ((0, 10), (10, 60), (60, 100), (100, 140), (140, 160))}
    return {"support_points": int(len(sup)), "in_gaps": int(inside.sum()),
            "in_gaps_share_pct": round(100 * float(inside.mean()), 1), "by_height": bands,
            "gap_points_at": np.round(F[inside][:8], 1).tolist()}


def main(app, deliver=None):
    app = Path(app)
    pp.STL, pp.STEP, pp.OUT = V2 / "stl", V2 / "step", V2 / "projects"
    shutil.rmtree(pp.OUT, ignore_errors=True)
    pp.OUT.mkdir(parents=True)
    report = {}
    for n, (colour, fil, parts, extra) in PROJECTS.items():
        pp.PROJECTS = {n: (colour, fil, parts)}
        saved = dict(pp.SETTINGS)
        pp.SETTINGS.update(extra)
        try:
            path, work, gap = pp.make(app, n)
            report[n] = dict(pp.check(app, path, work), gap=gap)
        finally:
            pp.SETTINGS.clear()
            pp.SETTINGS.update(saved)
        if n.startswith("1_"):
            report[n]["supports"] = frame_supports(work)
        r = report[n]
        print(f"{n:24s} {r['beds']} bed, {r['minutes']} min, {r['grams']} g, support {r['support_minutes']} min", flush=True)
        if "supports" in r:
            print("   ", r["supports"], flush=True)
    (pp.OUT / "projects.json").write_text(json.dumps(report, indent=1))
    if deliver:
        dst = Path(deliver).expanduser()
        dst.mkdir(parents=True, exist_ok=True)
        for f in list(pp.OUT.glob("*.3mf")) + list(pp.OUT.glob("*.png")) + [pp.OUT / "projects.json"]:
            shutil.copy(f, dst / f.name)
        print(f"delivered to {dst}")
    return report


if __name__ == "__main__":
    a = sys.argv[1:]
    dest = None
    if "--deliver" in a:
        i = a.index("--deliver")
        dest, a = a[i + 1], a[:i] + a[i + 2:]
    main(a[0], dest)
