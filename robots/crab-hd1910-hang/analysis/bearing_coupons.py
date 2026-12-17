"""A test print for the legs' yaw bearings (6703ZZ, 17 x 23 x 4) before the coxas and the bottom plate (2026-10-27, the
user: test the bearing on the printed leg parts without the servo and the base plate). Two pieces cut from this build's
own print files (out/print/step), so they are the parts as they print, not a redrawing (fit_coupon.py is drawn from
copied numbers, for the plate's side): the coxa bracket round its bearing seat (the outer ring pressed in; the seat's
walls as the coxa has them, 1.0 mm at the sides under the plate) and a disc of the bottom plate round the left middle
hip's boss (the inner ring slid on, under the shoulder). Each turned as its part prints (both on their top faces), on
one bed with the brackets' settings (4 walls, 25 % gyroid; the plate prints with 4 walls too).

The test: press the bearing into the coxa piece (it should take a press, seat flush with the piece's top face and stay;
the thin side walls must not split), slide it with the coxa piece onto the boss (by hand, no play, down to the
shoulder), then spin and rock the coxa piece: it should turn smoothly. A rough or stiff turn after the press means the
seat squeezes the outer ring. A fit that comes out wrong is changed in cad/crab_hd1910.py (the seat's bore, BRG_PIN).

    .venv/bin/python robots/crab-hd1910-hang/analysis/bearing_coupons.py [<BambuStudio.app>] [--deliver <folder>]
        -> out/print/coupons/*.step, *.stl; with the app, leg_bearing_test.3mf and its bed picture (one bed, sliced)
"""
import json
import shutil
import sys
from pathlib import Path

from build123d import Box, Cylinder, GeomType, Pos, export_step, import_step

import print_projects as pp
from export_print_parts import file_faults, print_mesh

HERE = Path(__file__).resolve().parents[1]
STEP = HERE / "out" / "print" / "step"
OUT = HERE / "out" / "print" / "coupons"
NAME = "leg_bearing_test"
SEAT_R, PIN_R = 11.5, 8.475          # the bearing's seat (BRG[1] / 2) and the boss it slides on (BRG_PIN / 2): how the
#                                      pieces are found in the parts, so they follow the parts if those numbers change


def axes(solid, r):
    """(x, y) of each vertical cylinder of radius r in the solid."""
    found = set()
    for f in solid.faces():
        if f.geom_type == GeomType.CYLINDER and abs(f.radius - r) < 0.01:
            bb = f.bounding_box()
            found.add((round((bb.min.X + bb.max.X) / 2, 3), round((bb.min.Y + bb.max.Y) / 2, 3)))
    return sorted(found)


def pieces():
    """{name: (solid in its part's frame, the side up as it prints)}."""
    coxa = import_step(str(STEP / "LM_hip__coxa_bracket.step"))
    (x, y), = axes(coxa, SEAT_R)
    bb = coxa.bounding_box()
    y0, y1 = y - SEAT_R - 3.0, y + SEAT_R + 1.5       # the seat with the coxa's whole width and depth round it, from
    seat = coxa & Pos(x, (y0 + y1) / 2, (bb.min.Z + bb.max.Z) / 2) * Box(bb.size.X + 2, y1 - y0, bb.size.Z + 2)   # past
    # its end wall to 1.5 mm past the seat toward the yoke
    plate = import_step(str(STEP / "base__plate_bottom.step"))
    bx, by = max(axes(plate, PIN_R), key=lambda p: (p[1], p[0]))       # the left middle hip's boss (+x, +y)
    pbb = plate.bounding_box()
    boss = plate & Pos(bx, by, (pbb.min.Z + pbb.max.Z) / 2) * Cylinder(SEAT_R + 4.5, pbb.size.Z + 2)
    return {"coxa_seat": (seat, "-z"), "hip_boss": (boss, "-z")}


def main(app=None, deliver=None):
    OUT.mkdir(parents=True, exist_ok=True)
    meshes = []
    for name, (solid, up) in pieces().items():
        if len(solid.solids()) != 1:
            raise SystemExit(f"{name}: {len(solid.solids())} solids, one was meant")
        export_step(solid, str(OUT / f"{name}.step"))
        m = print_mesh(solid, up, name)
        m.export(OUT / f"{name}.stl")
        bad = file_faults(OUT / f"{name}.stl")
        if bad:
            raise SystemExit(f"{name}.stl: {bad}")
        e = m.extents
        print(f"{name}: {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} mm, {solid.volume / 1000:.2f} cm3", flush=True)
        m.metadata["name"] = name
        meshes.append(m)
    if not app:
        return
    app = Path(app)
    work = OUT / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    m, p, f = pp.profiles(app, pp.PLA, pp.BRACKET, work)
    pp.pack(meshes)
    stls = []
    for mesh in meshes:
        stls.append(work / f"{mesh.metadata['name']}.stl")
        mesh.export(stls[-1])
    rc, log = pp.cli(app, "--orient", "0", "--arrange", "0", "--load-settings", f"{m};{p}", "--load-filaments", f,
                     "--outputdir", work, "--export-3mf", f"{NAME}.3mf", *stls)
    (work / "export.log").write_text(log)
    if rc:
        raise SystemExit(f"export failed (rc {rc}), see {work / 'export.log'}")
    final = OUT / f"{NAME}.3mf"
    pp.finish(work / f"{NAME}.3mf", final, pp.RED, NAME, sorted({**pp.SUPPORT, **pp.BRACKET}))
    pp.OUT = OUT                                     # (check() puts the bed's picture next to the project)
    r = pp.check(app, final, work)
    (OUT / f"{NAME}.json").write_text(json.dumps(r, indent=1))
    print(f"{NAME}: {r['beds']} bed, {r['minutes']} min, {r['grams']} g", flush=True)
    if deliver:
        dest = Path(deliver).expanduser()
        dest.mkdir(parents=True, exist_ok=True)
        for ext in (".3mf", ".png"):
            shutil.copy(OUT / f"{NAME}{ext}", dest / f"{NAME}{ext}")
        print(f"delivered to {dest}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    dest = None
    if "--deliver" in a:
        i = a.index("--deliver")
        dest, a = a[i + 1], a[:i] + a[i + 2:]
    main(a[0] if a else None, dest)
