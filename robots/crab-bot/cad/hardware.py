"""Bought hardware for the Crab Bot Mini, and the helpers that place it.

Screws are standard ones from bd_warehouse's library (ISO 14580 cheese-head Torx: a low head, 1.55 mm
on an M2, so it clears the parts swinging past it). Heat-set inserts are Ruthex and CNC Kitchen's,
from the same library. Feet are 3M Bumpon self-adhesive bumpers, set into shallow printed pockets.

Every screw placed here is also recorded as a checks.fasteners.Fastener, in the frame of the link
it belongs to, so that the fastener and hole checks can test it.
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
from build123d import Box, Compound, Cylinder, Location, Plane, Pos, Rot, Sphere, export_brep, import_brep, import_step

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))       # robot-lab: the checks' fastener records
from checks.fasteners import Fastener, insert_data, screw_data  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
STEEL = 7.85e-3                    # g/mm3
BRASS = 8.5e-3
SCREW = "iso14580"                 # cheese head, Torx

VENDOR = Path(__file__).resolve().parents[1] / "vendor"     # makers' and third parties' STEP files (checklist 10)
LOADED: set[str] = set()                                     # the ones this build imported, relative to the design

FASTENERS: list[Fastener] = []
OVERLAPS: set = set()            # item pairs that overlap by design: an insert melted into its host, a screw in it
HOLE_REASONS: dict[str, list] = {}
INSERT_COUNT = {"n": 0, "g": 0.0}


def _frame(origin, z):
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.9 else [0, 1, 0])
    return Location(Plane(origin=tuple(map(float, origin)), x_dir=tuple(map(float, x)), z_dir=tuple(map(float, z))))


def cylinder_along(p0, axis, r, length):
    """A cylinder from p0 along `axis` for `length`."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return _frame(np.asarray(p0, float) + axis * length / 2, axis) * Cylinder(r, length)


def screw_solid(start, axis, length, size="M2-0.4", standard=SCREW):
    """Simplified screw: head behind `start`, shank from `start` along `axis`. Returns (solid, mass g)."""
    sd = screw_data(standard, size, float(length))
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    head = cylinder_along(np.asarray(start, float) - axis * sd["head_h"], axis, sd["head_d"] / 2, sd["head_h"])
    shank = cylinder_along(start, axis, sd["d"] / 2 * 0.98, length)      # a hair thinner: the thread is cut, not modelled
    solid = head + shank
    return solid, solid.volume * STEEL


def place_screw(link, name, start, axis, length, clamps, thread, kind="tapped", insert=None, size="M2-0.4",
                min_engagement=None, color=None, note="", inserted=""):
    """Add a screw to `link` and record it for the fastener check. clamps and thread are item names in that link."""
    solid, mass = screw_solid(start, axis, length, size)
    link.add(name, solid, color, mass=mass, geo="datasheet", msrc="estimate", bom=f"screw {size} x {length:g}",
             notes=note or f"{SCREW.upper()} {size.split('-')[0]} x {length:g} cheese-head Torx screw")
    if link.name.startswith("R"):
        return                                          # the right side mirrors the left: checked once
    FASTENERS.append(Fastener(name, SCREW, size, float(length), tuple(map(float, start)), tuple(map(float, axis)),
                              [f"{link.name}/{c}" for c in clamps], f"{link.name}/{thread}", kind, insert,
                              min_engagement, link=link.name, inserted=f"{link.name}/{inserted}" if inserted else ""))
    if inserted:
        OVERLAPS.add((name, inserted))
    if kind == "insert":
        ins = insert_data(insert)
        INSERT_COUNT["n"] += 1
        INSERT_COUNT["g"] += math.pi * ((ins["outer"] / 2) ** 2 - (float(size[1:].split("-")[0]) / 2) ** 2) * ins["length"] * BRASS * 0.8


INSERT_STEP = {"ruthex M2-0.4-4": "drawn/ruthex-rx-m2x4.step"}


def place_insert(link, name, top, axis, spec, host, color=None):
    """A heat-set insert melted into `host`: its top face at `top`, going in along `axis`. The maker's model where there is
    one (ruthex's file: top face z = 0, body down to z = -4), else a plain cylinder of its outer size."""
    ins = insert_data(spec)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    if spec in INSERT_STEP:
        solid = _frame(top, -axis) * vendor_model(INSERT_STEP[spec])
    else:
        solid = cylinder_along(top, axis, ins["outer"] / 2, ins["length"])
    link.add(name, solid, color, mass=solid.volume * BRASS, geo="datasheet", msrc="estimate", bom=f"insert {spec}",
             notes=f"{spec} heat-set insert, melted into {host}")
    OVERLAPS.add((name, host))
    return name


def insert_hole(p0, axis, insert, extra=0.6):
    """The hole a heat-set insert is pressed into: its maker's diameter, its length plus `extra` deep, from p0 along axis."""
    ins = insert_data(insert)
    return cylinder_along(np.asarray(p0, float) - np.asarray(axis, float) * 0.1, axis, ins["hole"] / 2, ins["length"] + extra + 0.1)


def clearance_hole(p0, axis, depth, size="M2-0.4"):
    sd = screw_data(SCREW, size, 4.0 if size.startswith("M2-") else 5.0)
    return cylinder_along(np.asarray(p0, float) - np.asarray(axis, float) * 0.5, axis, sd["clear"] / 2, depth + 1.0)


def tap_hole(p0, axis, depth, size="M2-0.4"):
    sd = screw_data(SCREW, size, 4.0)
    return cylinder_along(np.asarray(p0, float) - np.asarray(axis, float) * 0.1, axis, sd["tap"] / 2, depth + 0.2)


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
    solids = [x for x in shape.solids() if x.volume >= min_volume]     # min_volume drops a board's tiniest parts
    return solids[0] if len(solids) == 1 else Compound(children=list(solids))


def maker_holes(link_name, item, solid, why="the maker's own hole in a bought part"):
    """Every hole of a bought part (found by the hole check's own rule) is explained: the maker put it there."""
    from checks.common import cylinders, merge_holes

    for h in merge_holes(cylinders(solid)):
        reason(f"{link_name}/{item}", tuple(float(c) for c in h.point), why)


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
    pocket = cylinder_along(base, axis, d / 2 + 0.15, depth + 0.5)
    return disc - pocket
