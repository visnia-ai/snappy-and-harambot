"""Bought hardware for the HD-1910 crab: the makers' models and the helpers that place them.

Feet are 3M Bumpon self-adhesive bumpers in shallow printed pockets, as on the Mini. Screws are standard ones from
bd_warehouse's library (ISO 14580 cheese-head Torx: a low head, 1.55 mm on an M2), helpers adapted from the A4's; every
screw placed is also recorded as a checks.fasteners.Fastener in its link's frame, for the fastener and hole checks.
A hole or opening cut on purpose that holds no screw is recorded with the tool that cut it and why (checks.design.Bore).
"""

from __future__ import annotations

import math
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from build123d import Compound, Cylinder, Location, Plane, Pos, Rot, export_brep, import_brep, import_step

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))       # the repository: the checks' records
from checks.design import Bore  # noqa: E402
from checks.fasteners import Fastener, screw_data  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
VENDOR = Path(__file__).resolve().parents[1] / "vendor"     # makers' and third parties' STEP files (checklist 10)
LOADED: set[str] = set()                                     # the ones this build imported, relative to the design
HOLE_REASONS: dict[str, list] = {}
STEEL = 7.85e-3                    # g/mm3
# Three screw types from one shop (2026-10-26, the user: minischrauben.com): thread-forming TP 2 x 6 screws for plastics
# in every servo case's corner holes, DIN 84 (ISO 1207) slotted cheese heads M2 x 6 and x 10 everywhere else.
# CRAB_SCREWS=old builds the set before it (ISO 14580 Torx cheese heads in M2 x 6, x 10 and x 12 everywhere)
THREE = os.environ.get("CRAB_SCREWS", "three") != "old"
# the machine screws: DIN 84 slotted cheese heads (ISO 1207), or with CRAB_MACHINE=iso4762 DIN 912 socket heads (their
# 2 mm head 0.6 taller: checked 2026-10-26, it passes too, not the one bought); ISO 14580 cheese head Torx with
# CRAB_SCREWS=old
SCREW = os.environ.get("CRAB_MACHINE", "iso1207") if THREE else "iso14580"
CASE = "tp" if THREE else SCREW                 # the screws into the servo cases' corner holes (plain dia 1.6 in plastic)
LENGTHS = (6, 10) if THREE else (4, 5, 6, 8, 10, 12, 14, 16, 20)   # the M2 lengths a screw may take
# the TP screw: minischrauben.com's "Schrauben für Kunststoffe" tphtx-2 (thread-forming, for thermoplastics, A2, TX6),
# in the checks' library catalogue (checks.fasteners.CATALOGUE: thread 2.0, head 4.5 x 1.6; its pitch an estimate)
TP_SIZE = "2.0"
LABEL = {"iso14580": "ISO 14580 {s} x {L:g} cheese-head Torx screw", "iso1207": "DIN 84 (ISO 1207) {s} x {L:g} slotted "
         "cheese-head screw", "iso4762": "DIN 912 (ISO 4762) {s} x {L:g} socket-head cap screw",
         "tp": "TP 2 x {L:g} thread-forming screw for plastics (minischrauben.com tphtx-2)"}
FASTENERS: list[Fastener] = []
OVERLAPS: set = set()              # item pairs that overlap by design
BORES: list[Bore] = []


def sdata(standard, size="M2-0.4", length=4.0):
    """A screw's sizes from the checks' library (bd_warehouse's, or its catalogue's for the TP screw, whatever size an
    M2 call site names)."""
    return screw_data(standard, TP_SIZE if standard == "tp" else size, float(length))


def std_of(size, standard=None):
    """The standard a screw of `size` takes: the one given, the machine screws' for an M2, ISO 14580 for the others
    (the M2.5 ones come with the Pi and the hub board's kit)."""
    return standard or (SCREW if size.startswith("M2-") else "iso14580")


def label(standard, size, length):
    return LABEL[standard].format(s=size.split("-")[0], L=length)


def screw_solid(start, axis, length, size="M2-0.4", standard=SCREW):
    """Simplified screw: head behind `start` (its bearing face), shank from `start` along `axis`. Returns (solid, g)."""
    sd = sdata(standard, size, length)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    head = cylinder_along(np.asarray(start, float) - axis * sd["head_h"], axis, sd["head_d"] / 2, sd["head_h"])
    shank = cylinder_along(start, axis, sd["d"] / 2 * 0.98, length)      # a hair thinner: the thread is cut, not modelled
    solid = head + shank
    return solid, solid.volume * STEEL


def place_screw(link, name, start, axis, length, clamps, thread, kind="tapped", size="M2-0.4", min_engagement=None,
                color=None, note="", insert=None, inserted="", standard=None):
    """Add a screw to `link` and record it for the fastener check: clamps and thread are item names in that link (a
    clamped or threaded part's key may also be given whole, "link/item"). Its name gets the link's tag in front (the
    checks key fasteners by name across the robot). standard: "tp" for the thread-forming screw (CASE), else a
    library standard (std_of)."""
    name = f"{link.name.removesuffix('_link')}_{name}"
    std = std_of(size, standard)
    size = TP_SIZE if std == "tp" else size
    solid, mass = screw_solid(start, axis, length, size, std)
    bom = f"screw TP 2 x {length:g}" if std == "tp" else f"screw {size.split('-')[0]} x {length:g}"
    if note and THREE:                            # the call's note names the screw as ISO 14580: the label says which
        note = re.sub(r"^ISO 14580 M2(\.5)? x \d+ ", "", note)
    link.add(name, solid, color, mass=mass, geo="datasheet", msrc="estimate", bom=bom,
             notes=(note if not THREE else f"{label(std, size, length)} {note}") if note else label(std, size, length))
    key = lambda c: c if "/" in c else f"{link.name}/{c}"
    FASTENERS.append(Fastener(name, std, size, float(length), tuple(map(float, start)),
                              tuple(map(float, np.asarray(axis, float) / np.linalg.norm(axis))),
                              [key(c) for c in clamps], key(thread), kind, insert, min_engagement, link=link.name,
                              inserted=key(inserted) if inserted else ""))
    if inserted:
        OVERLAPS.add((name, inserted))


INSERT_STEP = {"ruthex M2-0.4-4": "drawn/ruthex-rx-m2x4.step"}
BRASS = 8.5e-3


def place_insert(link, name, top, axis, spec, host, color=None):
    """A heat-set insert melted into `host`: its top face at `top`, going in along `axis` (Ruthex's own model: top face
    z = 0, body down to z = -4)."""
    from checks.fasteners import insert_data
    name = f"{link.name.removesuffix('_link')}_{name}"
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    solid = _frame(top, -axis) * vendor_model(INSERT_STEP[spec])
    link.add(name, solid, color, mass=solid.volume * BRASS, geo="datasheet", msrc="estimate", bom=f"insert {spec}",
             notes=f"{spec} heat-set insert, melted into {host}")
    OVERLAPS.add((name, host))
    return name


def insert_hole(p0, axis, insert, extra=0.6):
    """The hole a heat-set insert is pressed into: its maker's diameter, its length plus `extra` deep, from p0 along axis."""
    from checks.fasteners import insert_data
    ins = insert_data(insert)
    return cylinder_along(np.asarray(p0, float) - np.asarray(axis, float) * 0.1, axis, ins["hole"] / 2, ins["length"] + extra + 0.1)


CB_EXTRA = {"tp": 0.4, "iso4762": 0.4}   # a counterbore's play round the head: 0.6 mm; the TP's 4.5 mm head and DIN
                                   # 912's knurled 3.98 mm one 0.4 (it prints about 0.1 small: 0.15 mm a side), so their
                                   # seats keep 0.8 mm walls where the 3.7 mm cheese heads' did (0.71 at 0.6 by the
                                   # horns' centre holes)


def cb_r(standard=None, size="M2-0.4"):
    """The radius of a screw head's counterbore (or slot)."""
    std = std_of(size, standard)
    return (sdata(std, size)["head_d"] + CB_EXTRA.get(std, 0.6)) / 2


def counterbore(start, axis, depth, size="M2-0.4", extra=None, standard=None):
    """The recess a screw head sits in: from `start` (its bearing face) back against `axis` by `depth` and out past the
    surface, the head's diameter plus `extra` (CB_EXTRA's by default)."""
    std = std_of(size, standard)
    r = cb_r(std, size) if extra is None else (sdata(std, size)["head_d"] + extra) / 2
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return cylinder_along(np.asarray(start, float) - axis * (depth + 1.0), axis, r, depth + 1.0)


def clearance_hole(p0, axis, depth, size="M2-0.4", standard=None):
    sd = sdata(std_of(size, standard), size)
    return cylinder_along(np.asarray(p0, float) - np.asarray(axis, float) * 0.5, axis, sd["clear"] / 2, depth + 1.0)


def tap_hole(p0, axis, depth, size="M2-0.4"):
    sd = screw_data(std_of(size), size, 4.0)
    return cylinder_along(np.asarray(p0, float) - np.asarray(axis, float) * 0.1, axis, sd["tap"] / 2, depth + 0.1)


def bore(key, tool, why):
    """Record a cut made on purpose that holds no screw ("link/part", the tool solid in the link frame, the reason) and
    return the tool for the cut."""
    BORES.append(Bore(key, tool, why))
    return tool


def _frame(origin, z):
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.9 else [0, 1, 0])
    return Location(Plane(origin=tuple(map(float, origin)), x_dir=tuple(map(float, x)), z_dir=tuple(map(float, z))))


def cylinder_along(p0, axis, r, length):
    """A cylinder from p0 along `axis` for `length`."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return _frame(np.asarray(p0, float) + axis * length / 2, axis) * Cylinder(r, length)


def reason(key, point, why):
    HOLE_REASONS.setdefault(key, []).append((tuple(map(float, point)), why))


def vendor_model(rel: str, min_volume: float = 0.0):
    """A bought part's own STEP model, vendor/<rel>, in its maker's frame (cached as BREP under vendor/cache/)."""
    src = VENDOR / rel
    cache = VENDOR / "cache" / (rel.replace("/", "__") + ".brep")
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        shape = import_brep(str(cache))
    else:
        shape = import_step(str(src))
        cache.parent.mkdir(exist_ok=True)
        export_brep(shape, str(cache))
    LOADED.add(f"vendor/{rel}")
    from cadcache import volume as _volume                             # (kept by the shape: one GProp per solid ever)
    solids = [x for x in shape.solids() if _volume(x) >= min_volume]  # min_volume drops a board's tiniest parts
    return solids[0] if len(solids) == 1 else Compound(children=list(solids))


# 3M Bumpon hemispherical bumpers (polyurethane, 75 Shore A, acrylic adhesive), 3M's catalogue sizes and STEP files
BUMPON = {"SJ5303": (11.2, 5.1), "SJ5302": (7.9, 2.2)}         # base diameter, height (mm)
BUMPON_STEP = {"SJ5303": "drawn/3m-sj5303.step", "SJ5302": "drawn/3m-sj5302.step"}


def bumpon(base_centre, axis, model):
    """A Bumpon, 3M's own model, standing on its base at base_centre with the dome toward `axis`. In 3M's files the
    base is the plane y = 0 and the dome rises along +y. Returns (solid, mass)."""
    shape = vendor_model(BUMPON_STEP[model])
    bb = shape.bounding_box()
    c0 = ((bb.min.X + bb.max.X) / 2, bb.min.Y, (bb.min.Z + bb.max.Z) / 2)
    pad = _frame(base_centre, axis) * Rot(90, 0, 0) * Pos(-c0[0], -c0[1], -c0[2]) * shape   # +y onto the axis
    return pad, pad.volume * 1.2e-3                          # polyurethane about 1.2 g/cm3 (my estimate)


def bumpon_seat(base_centre, axis, model, depth=0.6, wall=1.2, back=1.6):
    """Printed seat: a disc the Bumpon sticks to, with a pocket `depth` deep whose rim keeps the Bumpon's edge from
    peeling when the foot scuffs. base_centre is the pocket floor, where the Bumpon's flat base sits."""
    d, _ = BUMPON[model]
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    base = np.asarray(base_centre, float)
    disc = cylinder_along(base - axis * back, axis, d / 2 + wall, back + depth)
    pocket = cylinder_along(base, axis, d / 2 + 0.1, depth + 0.5)
    return disc - pocket
