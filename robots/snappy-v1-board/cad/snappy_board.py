"""Snappy v1 with the servo driver board fitted: this model's CAD build. From the repository root:

    CRAB_ROUND=0 .venv/bin/python robots/snappy-v1-board/cad/snappy_board.py      (quick, edges not rounded)
    .venv/bin/python robots/snappy-v1-board/cad/snappy_board.py                   (rounded, as Snappy v1's own build)

Snappy v1's own CAD script (robots/crab-hd1910-hang/cad/crab_hd1910.py) is run as it stands, with one step put in
after its parts are built and before it derives anything from them (masses, permitted overlaps, bonds, the cable
model, the MuJoCo model): fit() below takes out what the board replaces and puts the board, its foot, its plugs and
its cables in. The printed parts' edge rounding alone is run on Snappy v1's own body, so every printed part is
Snappy v1's exactly. Everything the script writes goes to this folder's out/ (the model, the meshes, the checks' build
cache, Robot Studio's parts, the print files): nothing of Snappy v1's is written, but for new entries in its
stores kept purely by content (meshes, out/op_cache, out/round_cache); the rest of its cache folder is copied, not
shared (below).
So this model follows Snappy v1's CAD as it changes: rebuild it after a rebuild there.

Only the inside of the body differs: no printed part changes (the board stands on the hub's two standoffs and one
more of the same, turned over, that needs no hole), nothing outside the shell.
"""
import dataclasses
import json
import sys
from pathlib import Path

VARIANT = Path(__file__).resolve().parents[1]
_REPO = VARIANT.parents[1]
SNAPPY = _REPO / "robots" / "crab-hd1910-hang"
SRC = SNAPPY / "cad" / "crab_hd1910.py"
BOARD = _REPO / "parts" / "boards" / "servo-driver" / "kicad"       # layout.py's STEP and fit file (not in git)
BOARD_STEP = "../../parts/boards/servo-driver/kicad/servo-driver.step"       # as the model register names it
ANCHOR = 'order = ["base_link"] + [n for n in links if n != "base_link"]\n'  # the parts are all built just before it
ROUND = 'if os.environ.get("CRAB_ROUND", "1") != "0":\n'                     # the printed parts' edge rounding starts
PROPS = 'props = {n: link_props(links[n]) for n in order}\n'                # and has ended here
GUARD = '\nif __name__ == "__main__":\n    main()\n'
REMOVED = (["hub_capacitor", "bus_adapter", "adapter_uart_plug", "ubec", "cable_ubec_out", "cable_uart",
            "cable_uart_gnd"] + [f"base_adapter_screw_{k}" for k in range(4)])
FOOT = (32.5, 22.6)                # the board's third mounting hole (crab x, y)
FUSE = (3.5, 2.0, 1.3)             # a 1206 resettable fuse's body, the maker's largest (BSMD1206L-300-16V): along its pads, across, tall
BOARD_G, PARTS_G = 8.1, 11.0       # g, estimates: FR-4 52.8 x 52 x 1.6 mm; its parts without the six sockets (the
#                                    inductor 1.2, three capacitors 1.0 each, the two headers, the rest)


def fit(g):
    """Snappy v1's body with the driver board in the hub's place. g: the CAD script's names, its parts built."""
    import numpy as np
    from bd_warehouse.fastener import HexNut
    from build123d import Compound, Pos, extrude, import_step

    base, hw, C, log, box, tube = g["base"], g["hw"], g["C"], g["log"], g["box"], g["tube"]
    HZ, ZT, STANDOFF, Z_BOT = g["HZ"], g["ZT"], g["STANDOFF"], g["Z_BOT"]
    TOP = HZ + 1.6
    # the routes below were laid out with the board's underside 20.0 mm under the top plate's top face
    assert abs(ZT - HZ - 20.0) < 0.05, f"the top plate stands {ZT - HZ:.2f} mm over the board's underside, not 20.0"
    up = lambda z: z - 92.8 + HZ                     # noqa: E731  (the routes' heights were measured standing)
    items = {it.name: it for it in base.items}
    fitj = json.loads((BOARD / "servo-driver_fit.json").read_text())

    # ---- the board (its STEP is in the crab's frame, z from its underside), without its six sockets: Snappy's own
    # six (TE's model, placed by its CAD) stay where they are, which is where the board has them
    pcb, parts, socks = None, [], []
    for s in import_step(str(BOARD / "servo-driver.step")).solids():
        b = s.bounding_box()
        if b.max.X - b.min.X > 50 and b.max.Z - b.min.Z < 2:
            pcb = s
        elif abs(s.volume - 113.29) < 0.5:               # TE's header
            socks.append(b)
        else:
            parts.append(s)
    assert pcb is not None and len(socks) in (0, 6), (pcb, len(socks))
    theirs = [items[f"hub_socket_{k}"].solid.bounding_box() for k in range(6)]
    if socks:                                            # TE's model is in the STEP: body against body
        off = max(min(float(np.hypot(a.center().X - b.center().X, a.center().Y - b.center().Y)) for b in theirs)
                  for a in socks)
        dz = max(min(abs(a.min.Z + HZ - b.min.Z) for b in theirs) for a in socks)
    else:                                                # (a checkout without TE's file) the board's pins against
        mids = [(xk, side * (g["HUB_HW"] - g["HUB_TAIL_IN"])) for xk, side in g["HUB_SOCK"].values()]   # the hub's
        off = max(min(float(np.hypot(q["pins"][1][0] - mx, q["pins"][1][1] - my)) for mx, my in mids)
                  for q in fitj["sockets"].values())
        dz = 0.0                                         # (both boards' top faces are HZ + 1.6)
    log(f"driver board: its sockets are within {off:.2f} mm (plan) and {dz:.2f} mm (height) of the hub's")
    assert off < 0.3 and dz < 0.3, "the board's sockets are not where Snappy's cables expect them"
    # the six fuses are on the board's top side since r3 (r2's stood under it). KiCad's 1206 model in the STEP is the
    # nominal chip, 3.2 x 1.6 x 0.55 mm; the maker's part is up to 3.5 x 2.0 x 1.3 mm: each is drawn at that size, so
    # the clash check sees the largest fuse
    for ref in ("F1", "F2", "F3", "F4", "F5", "F6"):
        x0, y0, x1, y1 = fitj["courtyards"][ref]
        mine = [q for q in parts if x0 < q.bounding_box().center().X < x1 and y0 < q.bounding_box().center().Y < y1
                and q.bounding_box().min.Z > 1.5 and q.bounding_box().max.Z < 3.2]
        assert len(mine) == 1, f"{ref}: {len(mine)} solids of the board's STEP in its place, on top"
        parts[:] = [q for q in parts if q is not mine[0]]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        lx, ly = (FUSE[0], FUSE[1]) if x1 - x0 > y1 - y0 else (FUSE[1], FUSE[0])     # its long side as its pads lie
        parts.append(box(cx - lx / 2, cx + lx / 2, cy - ly / 2, cy + ly / 2, 1.6, 1.6 + FUSE[2]))
    base.items[:] = [i for i in base.items if i.name != "hub_board"]
    base.add("driver_board", Pos(0, 0, HZ) * pcb, C["pcb"], mass=BOARD_G, geo="datasheet", msrc="estimate",
             bom="driver_board",
             notes="Servo driver board r3 (parts/boards/servo-driver): 52.8 x 52 x 1.6 mm, four layers, in the hub's "
                   "place on its two standoffs and a third as a foot; its own STEP, from its KiCad layout")
    for f in hw.FASTENERS:                               # the hub's two screws now hold this board
        for fld in dataclasses.fields(f):
            v = getattr(f, fld.name)
            if isinstance(v, str) and v.endswith("/hub_board"):
                setattr(f, fld.name, v.replace("/hub_board", "/driver_board"))
            elif isinstance(v, list):
                setattr(f, fld.name, [c.replace("/hub_board", "/driver_board") if isinstance(c, str) else c for c in v])
    hw.LOADED.add(BOARD_STEP)
    base.add("driver_parts", Pos(0, 0, HZ) * Compound(children=parts), C["servo"], mass=PARTS_G, geo="datasheet",
             msrc="estimate", bom="driver_board",
             notes="the driver board's parts (KiCad's library models, from the board's STEP): the pack switch's two "
                   "MOSFETs, three 270 uF capacitors, the 5 V regulator and its inductor, the bus buffers, the Pi's "
                   "8-way and the switch's 2-way JST XH headers; a 3 A resettable fuse inward of each socket, "
                   "drawn at the maker's largest body (3.5 x 2.0 x 1.3 mm)")

    # ---- what the board replaces
    gone = [n for n in REMOVED if n in items]
    assert set(gone) == set(REMOVED), f"not in Snappy's CAD any more: {sorted(set(REMOVED) - set(gone))}"
    base.items[:] = [i for i in base.items if i.name not in REMOVED]
    hw.FASTENERS[:] = [f for f in hw.FASTENERS if f.name not in REMOVED]
    g["BODY_CENTRELINES"][:] = [c for c in g["BODY_CENTRELINES"] if c[1] not in REMOVED]
    for k, (hx, hy) in enumerate(g["AD_HOLES"]):         # the bus adapter's four bosses stay on the printed top plate
        hw.reason("base_link/plate_top", (hx, hy, ZT), "the bus adapter's boss, as Snappy v1 prints it: empty with the "
                                                       "driver board (the adapter is on the board)")

    # ---- the third support: one more of the hub's standoffs turned over, as a foot. Its body stands on the bottom
    # plate (no hole: the plate stays as printed, nothing shows underneath), its stud comes up through the board's
    # third hole, a nut on it
    fx, fy = FOOT
    assert any(abs(h[0] - fx) < 0.05 and abs(h[1] - fy) < 0.05 for h in fitj["holes"]), fitj["holes"]
    foot = (Pos(fx, fy, Z_BOT[1]) * extrude(g["_hex"], STANDOFF[0])
            - g["cyl_z"](Z_BOT[1] - 1, Z_BOT[1] + STANDOFF[3], fx, fy, 1.0) + g["cyl_z"](HZ - 0.01, HZ + STANDOFF[1], fx, fy, 1.25))
    base.add("board_foot", foot, C["horn"], mass=0.9, geo="drawing", msrc="estimate", bom="standoff",
             notes="M2.5 x 5 + 6 mm brass hex standoff (the GeeekPi kit's, as the hub's two), turned over: it stands "
                   "on the bottom plate, its stud up through the board's third hole")
    base.add("board_foot_nut", Pos(fx, fy, TOP) * HexNut("M2.5-0.45", "iso4032"), C["horn"], mass=0.25,
             geo="datasheet", msrc="estimate", bom="nut M2.5", notes="ISO 4032 M2.5 nut on the foot's stud, on the board")

    # ---- the plugs on the board's two headers (JST XHP housings, drawn as blocks at their mated height, 9.8 mm)
    j3, j2 = fitj["plugs"]["J3"]["pins"], fitj["plugs"]["J2"]["pins"]
    jx, jy = j3["1"][0], (j3["1"][1] + j3["8"][1]) / 2
    base.add("driver_plug_pi", box(jx - 2.35, jx + 3.4, jy - 11.2, jy + 11.2, TOP + 3.0, TOP + 9.8), C["wire"], mass=1.2,
             geo="drawing", msrc="estimate", bom="xh_plug",
             notes="JST XHP-8 housing on the board's Pi header (J3): 5 V, 5 V, GND, GND, TX, RX and two spare")
    sx, sy = j2["1"][0], (j2["1"][1] + j2["2"][1]) / 2
    base.add("driver_plug_switch", box(sx - 3.4, sx + 2.35, sy - 3.7, sy + 3.7, TOP + 3.0, TOP + 9.8), C["wire"],
             mass=0.4, geo="drawing", msrc="estimate", bom="xh_plug",
             notes="JST XHP-2 housing on the board's switch header (J2): a jumper plug (always on, the XT30 is the "
                   "switch as now) or a switch on a lead")
    g["BONNET_OK"] += [("driver_parts", "driver_board"), ("driver_plug_pi", "driver_parts"),
                       ("driver_plug_switch", "driver_parts"), ("board_foot", "driver_board"),
                       ("board_foot_nut", "board_foot")]

    # ---- the cables (heights as measured standing; see `up`)
    def cable(name, r, wires, what, ends, pts):
        solid, length = tube([(x, y, up(z)) for x, y, z in pts], r=r)
        g["BODY_CENTRELINES"].append(("base_link", name, list(g["TUBE_PATH"])))
        base.add(name, solid, C["wire"], mass=length * g["CABLE_G_PER_MM"] * wires / 3, geo="design", msrc="estimate",
                 bom="harness", notes=f"{what} ({length:.0f} mm drawn)")
        g["BONNET_OK"].extend((name, e) for e in ends)

    # every bend at least as wide as the bundle (check 12): the trunk rises through the top plate's opening on a
    # slope, the 5 V pair goes round through the space the bus adapter left and into J1's plug the way the UBEC's
    # lead did, the UART wires up behind the Pi as the adapter's did
    G_, t_end = (-38.5, 12.0, 114.6), (-41.5, 9.5, 126.0)
    cable("cable_board_pi", 1.3, 5, "the Pi harness from the board's 8-way plug: 5 V, GND, GND, TX, RX, up through the "
          "top plate's middle opening and back under the Pi on the plate",
          ["driver_plug_pi", "cable_board_5v", "cable_board_uart"],
          [(jx, jy, 94.4 + 9.8), (jx, jy, 94.4 + 12.8), (28.5, 0.5, 109.0), (22.5, 3.0, 109.0), (14.5, 4.0, 114.6),
           (5.0, 12.0, 114.6), G_])
    cable("cable_board_5v", 1.1, 2, "its 5 V and ground: on round behind the Pi, where the bus adapter was, up and into "
          "the bonnet's J1 plug (the UBEC's lead's place)", ["bonnet_plug_J1", "cable_board_pi", "cable_board_uart"],
          [G_, (-45.0, 10.0, 115.3), (-51.0, 9.0, 118.8), (-54.0, 11.5, 122.8), (-53.0, 16.0, 128.0),
           (-50.0, 15.0, 133.9), (-46.5, 11.5, 133.9), (-44.6, 9.35, 133.9)])
    cable("cable_board_uart", 0.9, 3, "its TX, RX and second ground: up behind the Pi into the bonnet's J2 plug (where "
          "the bus adapter's went)", ["bonnet_plug_J2", "cable_board_pi", "cable_board_5v", "cable_board_uart_gnd"],
          [G_, (-40.5, 11.0, 118.0), t_end, (-41.0, 30.0, 126.5), (-36.0, 40.5, 127.5), (-27.0, 41.0, 129.5),
           (-25.65, 39.8, 133.2), (-25.65, 37.8, 133.7)])
    cable("cable_board_uart_gnd", 0.7, 1, "its second ground into the bonnet's J3 plug",
          ["bonnet_plug_J3", "cable_board_uart"], [(-27.0, 41.0, 129.5), (-29.45, 37.5, 133.0), (-29.45, 34.6, 133.7)])
    # the pack's two leads: from the XT30 pair's male half on the top plate, round behind it, under the Pi on the
    # plate, down through the plate's middle opening into the board's two pads (16 AWG, soldered)
    j1 = fitj["plugs"]["J1"]["pins"]
    centre = [(-48.3, -43.0), (-52.5, -41.5), (-53.0, -30.0), (-49.0, -12.0), (-44.0, -6.0), (-36.0, -3.0),
              (-14.0, -1.0), (-2.0, 0.0)]
    for name, pin, o, what in (("cable_pack_plus", "1", 1.5, "+"), ("cable_pack_minus", "2", -1.5, "-")):
        px, py = j1[pin][0], j1[pin][1]
        pts = []
        for i, (x, y) in enumerate(centre):              # the pair side by side: each 1.5 mm off the line
            (ax, ay), (bx, by) = centre[max(i - 1, 0)], centre[min(i + 1, len(centre) - 1)]
            n = np.array([-(by - ay), bx - ax]) / np.hypot(bx - ax, by - ay)
            pts.append((x + o * n[0], y + o * n[1], 116.1 if i == 0 else 114.7))
        cable(name, 1.4, 3, f"the pack's {what} lead: the XT30 pigtail's 16 AWG wire into the board's BAT {what} pad",
              ["xt30_pair", "driver_board", "cable_pack_plus", "cable_pack_minus"], pts + [(px, py, 113.6), (px, py, 94.4)])
    # the microphone cable crossed the hub 9 mm over it; the Pi plug stands 9.8 mm tall there: the cable 2 mm higher
    # over the board (it keeps 2.2 mm to the top plate)
    r_, n_, what_, ends_, pts_ = g["HARNESS"]["cable_mics"]
    lifted = [(x, y, -5.8 if (20 < x < 45 and z < -5.8) else z) for x, y, z in pts_]
    assert lifted != list(pts_), "the microphone cable's route has changed: look at its crossing of the board again"
    base.items[:] = [i for i in base.items if i.name != "cable_mics"]
    g["BODY_CENTRELINES"][:] = [c for c in g["BODY_CENTRELINES"] if c[1] != "cable_mics"]
    solid, length = tube([(x, y, ZT + z) for x, y, z in lifted], r=r_)
    g["BODY_CENTRELINES"].append(("base_link", "cable_mics", list(g["TUBE_PATH"])))
    base.add("cable_mics", solid, C["wire"], mass=length * g["CABLE_G_PER_MM"] * n_ / 3, geo="design", msrc="estimate",
             bom="harness", notes=f"{what_}; lifted 2 mm over the driver board's Pi plug ({length:.0f} mm drawn)")
    log(f"driver board fitted: {len(REMOVED)} parts out, the board, its parts, a foot, two plugs and six cables in")


def after(g):
    """The new parts' bonds (the script's own table names its own parts), once its bond() exists."""
    L = "base_link/"
    for a, b, how in (
            ("driver_parts", "driver_board", "soldered on the board by the fab (r3: the six fuses and the two "
                                             "headers too); the six sockets by hand"),
            ("driver_plug_pi", "driver_parts", "plugged on the board's 8-way header (J3)"),
            ("driver_plug_switch", "driver_parts", "plugged on the board's 2-way header (J2)"),
            ("board_foot", "driver_board", "its stud up through the board's third hole, the nut on it; its body stands "
                                           "on the bottom plate"),
            ("board_foot_nut", "board_foot", "on the foot's stud, on the board")):
        g["bond"](L + a, L + b, how)


# Snappy v1's cache folder out/cad_cache is not shared. Beside values kept by content it holds files that are
# rewritten whole (its JSON stores), a record of which key each written file was made under by the file's bare name,
# and four shapes kept by name. Shared, that made this build keep two print files of 2026-11-10 as "fresh" after
# Snappy v1's own build had re-made its files of the same names (found 2026-12-04 by the print-file check), could have
# left Snappy v1's own files stale the other way round, and every build here made Snappy v1's stored checks build
# count as out of date (it watches those JSON files). So this build has a cache folder of its own, started as a copy
# of Snappy v1's (16 MB; without the by-name record), and writes nothing of Snappy v1's but new files in its three
# stores kept purely by content: the meshes (linked into this folder), out/op_cache and out/round_cache.
sys.path.insert(0, str(SRC.parent))
import shutil  # noqa: E402

import cadcache as _cadcache  # noqa: E402     (the same module the script imports next)

_theirs_cache, _cadcache.DIR = _cadcache.DIR, VARIANT / "out" / "cad_cache"
_cadcache.DIR.mkdir(parents=True, exist_ok=True)
for _f in _theirs_cache.glob("*"):
    _mine = _cadcache.DIR / _f.name
    if _f.name == "files.json" or _mine.exists() or _mine.is_symlink():
        continue
    if _f.is_dir():
        _mine.symlink_to(_f, target_is_directory=True)        # the meshes: kept by content, read here, added to
    elif _f.suffix in (".json", ".brep"):
        shutil.copy2(_f, _mine)

_src = SRC.read_text()
assert _src.count(ANCHOR) == 1 and _src.count(ROUND) == 1 and _src.count(PROPS) == 1 and _src.endswith(GUARD), \
    "Snappy v1's CAD script has changed where this build hooks in"
_a, _b, _c = _src.index(ANCHOR), _src.index(ROUND), _src.index(PROPS)
assert _a < _b < _c
_head, _derive, _round, _tail = _src[:_a], _src[_a:_b], _src[_b:_c], _src[_c:-len(GUARD)] + "\n"
assert (_derive + _tail).count('"hub_board"') >= 2 and '"hub_board"' not in _round, \
    "the script's tables no longer name the hub's board where this build expects it"
_derive, _tail = (t.replace('"hub_board"', '"driver_board"') for t in (_derive, _tail))   # the sockets are soldered
#                                                                                           through this board now


def _run(text, before):
    exec(compile("\n" * before.count("\n") + text, str(SRC), "exec"), globals())     # (its own line numbers)


def snappys_printed():
    """Snappy v1's own stored build (the checks' build cache of its folder), if it is current: its printed parts are
    taken over as they are, so this model's printed parts are Snappy v1's whatever the board changes beside them."""
    from checks import cache as _ck

    def stale():
        raise RuntimeError("its stored build is older than its sources: run its build or its checks first")
    try:
        d, _ = _ck.load_build(SNAPPY, stale, log=lambda *a, **k: None)
    except Exception as e:                                    # noqa: BLE001  (any reason: say it, round here instead)
        log(f"WARNING: Snappy v1's own printed parts are not at hand ({e}); they are rounded here instead, on "   # noqa: F821
            "Snappy v1's body, and may differ from Snappy v1's at their edges")
        return None
    return d


_own_file, __file__ = __file__, str(SRC)                      # the script finds its folder from its own path
_run(_head, "")
_snappy_body = list(base.items)                               # noqa: F821  Snappy v1's body as its script built it
fit(globals())
_run(_derive, _head)
# The printed parts must be Snappy v1's exactly. The script's rounding leaves an edge sharp where a bought part
# sits on it, and by 2026-12-04 its results for the body's parts also depended on what the script does to the
# bought parts in between, so rounding them here, even on Snappy v1's own body, no longer gave Snappy v1's bottom
# plate (0.3 mm off at some edges). So: the printed parts of Snappy v1's own stored build are put in, and the
# rounding is not run here at all. Only when that build is not current are they rounded here (with a warning).
_theirs = snappys_printed()
_fitted_body = list(base.items)                               # noqa: F821
if _theirs is None:
    base.items[:] = _snappy_body                              # noqa: F821
    _run(_round, _head + _derive)
    base.items[:] = _fitted_body                              # noqa: F821
else:
    _n = 0
    for _ln, _lk in links.items():                            # noqa: F821
        _by = {p.name: p for p in _theirs.links[_ln].parts if p.printable} if _ln in _theirs.links else {}
        for _it in _lk.items:
            if _it.printable:
                assert _it.name in _by, f"Snappy v1's stored build has no printed part {_ln}/{_it.name}"
                _it.solid, _it.mass_g = _by[_it.name].solid, _by[_it.name].mass_g
                _it.solid.color, _it.solid.label = _it.color, _it.name
                _item_mesh.pop((_ln, _it.name), None)         # noqa: F821
                _n += 1
    PRINT_UP.update(_theirs.print_up)                         # noqa: F821
    log(f"printed parts: {_n} taken from Snappy v1's own stored build")   # noqa: F821
_run(_tail, _head + _derive + _round)
after(globals())
__file__ = _own_file

# everything written from here on goes to this model's folder
ROOT = VARIANT                                                # (shared_build: the checks' cache, Studio's parts)
OUT = VARIANT / "out"
for _sub in ("step", "glb", "mjcf", "mesh", "pictures"):
    (OUT / _sub).mkdir(parents=True, exist_ok=True)
import export_print_parts as _epp  # noqa: E402     (Snappy v1's analysis folder is on the path)
_epp.HERE = VARIANT                                           # the print files of this build: out/print here


def restamp():
    log("reference motions: Snappy v1's own, not re-stamped for this model")     # noqa: F821


sys.modules.setdefault("snappy_board", sys.modules[__name__])   # checks_config imports this build, not a second one
if __name__ == "__main__":
    main()                                                    # noqa: F821  (the script's own)
