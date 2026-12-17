"""Check 6, fasteners: every screw is a standard part, passes its holes with clearance and engages its thread.

Screws and heat-set inserts come from bd_warehouse's fastener library (ISO 4762, ISO 14583, ISO 1207
screws; Ruthex and CNC Kitchen inserts), so their dimensions are the standard's, not mine.

For each fastener, given the parts it joins in one frame:
- the size and length exist in the standard;
- the head sits on the first clamped part and does not sink into anything;
- the shank passes every clamped part through a coaxial hole at least the standard's close-fit
  clearance diameter, and touches no part on its way; a printed part's hole is judged at the size it
  prints (checks/printer.py: the P1S prints holes about 0.1 mm small), and must leave the screw play;
- the thread lands in a coaxial hole of the right kind: a tap-drill hole for a tapped thread, the
  insert's own hole for a heat-set insert (with enough plastic around it), a nut's threaded bore;
- the screw engages the thread over at least the required depth (a nut: its full height) and does not bottom out.

A screw bd_warehouse lacks may be added to the library's CATALOGUE from its seller's or maker's catalogue, its source
recorded and the sizes the catalogue does not give marked as estimates; it is then checked as a library screw. Any
other screw, insert or nut that bd_warehouse does not have (a thread-forming screw for plastics, a size the library lacks)
is one failure for the whole design, "not in the library", that counts them by type: the remedy (extend the library,
or choose a standard part) is the same for every one of them. When the design gives its catalogue sizes
(`Fastener.data`, `extra["insert_data"]`, with their source), the rest of the check still runs on those sizes, so each
one's fit is checked and reported on its own; one without them is counted as unchecked in that summary.
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from .common import Finding, Result, cylinders, merge_holes
from .printer import P1S, PrinterProfile

warnings.filterwarnings("ignore", category=DeprecationWarning)

AXIS_TOL, ANGLE_TOL = 0.1, 1.0         # mm, deg: how far off-axis a hole may be and still be "the" hole
SEAT_TOL = 0.15                        # mm: head bearing face to the first clamped part
CLASH_MM3 = 0.05                       # mm^3 of overlap that counts as touching


@dataclass
class Fastener:
    name: str
    standard: str                      # iso4762 | iso14583 | iso1207 | iso14580
    size: str                          # e.g. "M2-0.4"
    length: float                      # nominal length, under the head to the tip
    start: tuple                       # point on the axis at the head's bearing face
    axis: tuple                        # unit vector, head toward tip
    clamps: list[str]                  # parts the shank passes through, head side first
    thread: str                        # the part that holds the thread
    kind: str = "insert"               # insert | tapped | nut
    insert: str | None = None          # "ruthex M2-0.4-4" when kind is insert; "iso4032 M2-0.4" when kind is nut
    min_engagement: float | None = None   # mm; default 0.8 x insert length, or 1.5 x d for a tapped thread
    group: str = ""
    link: str = ""                     # the link whose frame start and axis are given in
    extra: dict = field(default_factory=dict)
    inserted: str = ""                 # the insert's own part, when it is modelled: the shank threads into it
    data: dict | None = None           # a screw bd_warehouse lacks: its catalogue sizes, as screw_data() gives them
    #                                    (d, pitch, head_d, head_h, lengths, clear, tap, tap_hard) and "source"


SCREWS = {"iso4762": "SocketHeadCapScrew", "iso14583": "PanHeadScrew", "iso14580": "CheeseHeadScrew",
          "iso1207": "CheeseHeadScrew", "iso1580": "PanHeadScrew", "iso7380_1": "ButtonHeadScrew"}   # 7380-1: M3 up

# Screws bd_warehouse lacks, added to the library from a seller's or maker's catalogue at a user's request: standard ->
# size -> their sizes, as screw_data() gives them, with the catalogue they come from ("source") and the sizes it does
# not give, which are estimates ("estimated"). A design names one by its standard and size like any library screw.
CATALOGUE = {
    # minischrauben.com's "Schrauben für Kunststoffe" (TP-Schraube), thread-forming screws for thermoplastics, A2, TX6
    # (crab-hd1910-hang's servo case screws; the user, 2026-10-26)
    "tp": {"2.0": {"d": 2.0, "pitch": 0.9, "head_d": 4.5, "head_h": 1.6, "lengths": [4, 5, 6, 8, 10, 12, 14, 16, 20],
                   "clear": 2.2, "tap": 1.6, "tap_hard": 1.7,
                   "source": "minischrauben.com tphtx-2, 2026-10-26: thread 2.0, head 4.5 x 1.6, lengths 4-20 (product "
                             "pages; drawing 'Rundkopfschrauben für Thermoplaste TX' on Amazon.de B0HBQGPRYS)",
                   "estimated": {"pitch": "not published: EJOT PT K20's", "clear": "an M2's close fit",
                                 "tap": "0.8 x d, as for PT screws in plastics", "tap_hard": "tap + 0.1"}}},
}


@functools.lru_cache(maxsize=None)
def screw_data(standard: str, size: str, length: float) -> dict:
    if standard in CATALOGUE:
        return CATALOGUE[standard][size]
    import bd_warehouse.fastener as F

    cls = getattr(F, SCREWS[standard])
    s = cls(size, length, standard, simple=True)
    return {"d": s.thread_diameter, "pitch": s.thread_pitch, "head_d": s.head_diameter, "head_h": s.head_height,
            "lengths": list(s.nominal_lengths), "clear": s.clearance_hole_diameters["Close"],
            "tap": s.tap_hole_diameters["Soft"], "tap_hard": s.tap_hole_diameters["Hard"]}


@functools.lru_cache(maxsize=None)
def insert_data(spec: str) -> dict:
    import bd_warehouse.fastener as F

    maker, size = spec.split(" ", 1)
    n = F.HeatSetNut(size, fastener_type=maker, simple=True)
    return {"length": float(n.nut_data["m"]), "outer": float(n.nut_data["s"]), "hole": float(n.nut_data["dc"]),
            "wall": float(n.nut_data["material_thickness"])}


def _cylinder_solid(p0, axis, r, length):
    from build123d import Cylinder, Location, Plane

    axis = np.asarray(axis, float)
    centre = np.asarray(p0, float) + axis * length / 2
    x = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
    return Location(Plane(origin=tuple(map(float, centre)), x_dir=tuple(map(float, x)), z_dir=tuple(map(float, axis)))) \
        * Cylinder(r, length)


class _Part:
    """A part's solids with their boxes, computed once: build123d's bounding_box() costs up to 80 ms on a maker's
    detailed model, and the check asks for each part's box once per screw (5 of the checklist's 9 minutes)."""

    def __init__(self, solid):
        self.solid = solid
        self.pieces = [(_box(s), s) for s in (solid.solids() or [solid])]
        self.box = (np.min([b[0] for b, _ in self.pieces], 0), np.max([b[1] for b, _ in self.pieces], 0))


def _box(solid):
    bb = solid.bounding_box(optimal=False)     # a prefilter only needs a box that contains the part
    return np.array([bb.min.X, bb.min.Y, bb.min.Z]), np.array([bb.max.X, bb.max.Y, bb.max.Z])


def _hits(box, p0, p1, r) -> bool:
    lo = np.minimum(p0, p1) - r
    hi = np.maximum(p0, p1) + r
    return not ((box[1] < lo).any() or (box[0] > hi).any())


def _overlap(a, part: "_Part", p0, p1, r) -> float:
    """Volume a cylinder (from p0 to p1, radius r) shares with a part: only the part's solids whose boxes reach it are
    intersected, which also keeps a maker's model whose solids overlap each other from confusing the boolean."""
    v = 0.0
    for box, piece in part.pieces:
        if not _hits(box, p0, p1, r):
            continue
        try:
            common = a & piece
            v += 0.0 if common is None else float(common.volume)
        except Exception:
            pass
    return v


def coaxial(holes, start, axis):
    """Holes whose axis lies on the fastener's axis; returns (hole, t0, t1) with t measured from `start` along `axis`."""
    out = []
    for h in holes:
        if abs(abs(float(h.axis @ axis)) - 1) > 1 - math.cos(math.radians(ANGLE_TOL)):
            continue
        off = h.point - start
        if np.linalg.norm(off - (off @ axis) * axis) > AXIS_TOL:
            continue
        s = float(off @ axis)
        sign = 1.0 if float(h.axis @ axis) > 0 else -1.0
        t0, t1 = sorted((s + sign * h.t0, s + sign * h.t1))
        out.append((h, t0, t1))
    return out


@functools.lru_cache(maxsize=None)
def nut_data(spec: str) -> dict:
    import bd_warehouse.fastener as F

    standard, size = spec.split(" ", 1)
    n = F.HexNut(size, fastener_type=standard, simple=True)
    return {"m": float(n.nut_data["m"]), "s": float(n.nut_data["s"])}


def check_one(f: Fastener, parts: dict, holes: dict, printed: set | frozenset = frozenset(),
              printer: PrinterProfile = P1S, missing: list | None = None) -> list[Finding]:
    """Findings for one fastener. A part bd_warehouse lacks goes to `missing` as (what, checked on catalogue sizes)
    when it is given (check() sums them up into one finding), else it is a finding of this fastener's."""
    out = []
    def bad(msg: str, sev: str = "fail", point=None) -> None:
        """A finding at `point` (in the fastener's link frame), by default where the head bears."""
        out.append(Finding("fasteners", f.name, msg, severity=sev, link=f.link or None,
                           point=f.start if point is None else point))

    def lacks(what: str, checked: bool, detail: str) -> None:
        if missing is not None:
            missing.append((what, checked))
        else:
            bad(f"not in the library: {what}; {detail}")

    try:
        sd = screw_data(f.standard, f.size, f.length)
    except Exception as e:
        if not f.data:
            lacks(f"{f.standard} {f.size}", False, f"not checked: no catalogue sizes given ({e})")
            return out
        sd = f.data
        lacks(f"{f.standard} {f.size}", True, f"checked on its catalogue sizes ({sd.get('source', 'source not given')})")
    if float(f.length) not in sd["lengths"]:
        bad(f"{f.size} x {f.length} is not a standard {f.standard} length (have {sd['lengths']})")
    d, L = sd["d"], float(f.length)
    p0, ax = np.asarray(f.start, float), np.asarray(f.axis, float) / np.linalg.norm(f.axis)
    tip = p0 + ax * L
    for key in [*f.clamps, f.thread]:
        if key not in parts:
            bad(f"names a part that does not exist: {key}")
            return out
    # head: clear of everything, bearing on the first clamped part
    head = _cylinder_solid(p0 - ax * sd["head_h"], ax, sd["head_d"] / 2, sd["head_h"])
    h0, h1, hr = p0 - ax * sd["head_h"], p0, sd["head_d"] / 2
    for key, part in parts.items():
        if _hits(part.box, h0, h1, hr) and _overlap(head, part, h0, h1, hr) > CLASH_MM3:
            bad(f"head sinks into {key}", point=p0 - ax * sd["head_h"] / 2)
    first = (parts[f.clamps[0]] if f.clamps else parts[f.thread]).solid
    from build123d import Vertex

    # the bearing ring under the head, midway between the shank and the head's rim, must lie on the part
    u = np.cross(ax, [1, 0, 0] if abs(ax[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    r_ring = (d / 2 + sd["head_d"] / 2) / 2
    ring = [p0 + r_ring * (math.cos(a) * u + math.sin(a) * v) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    gaps = sorted(first.distance_to(Vertex(*map(float, p))) for p in ring)
    if gaps[len(gaps) // 2] > SEAT_TOL:
        bad(f"head does not sit on {f.clamps[0] if f.clamps else f.thread}: {gaps[len(gaps) // 2]:.2f} mm away")
    # shank: through clearance holes, touching nothing it does not thread into
    shank = _cylinder_solid(p0, ax, d / 2, L)
    for key, part in parts.items():
        if key in (f.thread, f.inserted) or not _hits(part.box, p0, tip, d / 2):
            continue
        v = _overlap(shank, part, p0, tip, d / 2)
        if v > CLASH_MM3:
            bad(f"shank cuts into {key} ({v:.2f} mm3): no clearance hole there")
    for key in f.clamps:
        ok = [(h, t0, t1) for h, t0, t1 in coaxial(holes[key], p0, ax) if t1 > 0 and t0 < L]
        if not ok:
            bad(f"no hole in {key} on the screw's axis")
            continue
        dia = 2 * max(h.radius for h, _, _ in ok)
        if dia < d + 0.1:
            bad(f"hole in {key} is {dia:.2f} mm: an {f.size} screw does not pass it")
        elif key in printed and printer.as_printed(dia, "hole") < d + printer.screw_play_mm - 1e-6:
            bad(f"hole in {key} is drawn {dia:.2f} mm and prints about {printer.as_printed(dia, 'hole'):.2f} mm: "
                f"less than the {d + printer.screw_play_mm:.2f} mm an {f.size} screw needs to pass a printed part")
        elif dia < sd["clear"] - 0.01:          # a bought board's own hole, say: the screw goes in, with little play
            bad(f"hole in {key} is {dia:.2f} mm, tighter than the {sd['clear']} mm close fit for {f.size}", "warn")
    # thread
    holes_t = [(h, t0, t1) for h, t0, t1 in coaxial(holes[f.thread], p0, ax) if t1 > 0 and t0 < L + 5]
    if not holes_t:
        bad(f"no hole in {f.thread} on the screw's axis: the thread is not aligned")
        return out
    if f.kind == "insert":
        try:
            ins = insert_data(f.insert)
        except Exception as e:
            ins = f.extra.get("insert_data")
            if not ins:
                lacks(f"insert {f.insert}", False, f"thread not checked: no catalogue sizes given ({e})")
                return out
            lacks(f"insert {f.insert}", True, f"checked on its catalogue sizes ({ins.get('source', 'source not given')})")
        match = [x for x in holes_t if abs(2 * x[0].radius - ins["hole"]) <= 0.15]
        if not match:
            bad(f"hole in {f.thread} is {2 * holes_t[0][0].radius:.2f} mm; the {f.insert} insert needs {ins['hole']} mm")
            return out
        h, t0, t1 = match[0]
        t_ins0, t_ins1 = t0, t0 + ins["length"]
        if t1 - t0 < ins["length"] - 0.01:
            bad(f"insert hole in {f.thread} is {t1 - t0:.2f} mm deep; the insert is {ins['length']} mm long")
        engage = max(0.0, min(L, t_ins1) - max(0.0, t_ins0))
        need = f.min_engagement or 0.8 * ins["length"]
        thread_end = t1
    elif f.kind == "nut":
        try:
            nut = nut_data(f.insert)
        except Exception as e:
            lacks(f"nut {f.insert}", False, f"thread not checked ({e})")
            return out
        match = [x for x in holes_t if 2 * x[0].radius < d - 0.02]          # the nut's threaded bore
        if not match:
            bad(f"no threaded bore in the nut {f.thread} on the screw's axis")
            return out
        h, t0, t1 = match[0]
        engage = max(0.0, min(L, t1) - max(0.0, t0))
        need = f.min_engagement or nut["m"] - 0.05                            # the full nut height
        thread_end = float("inf")                                            # a through nut: the tip may stand out
    else:
        match = [x for x in holes_t if sd["tap"] - 0.15 <= 2 * x[0].radius <= sd["tap_hard"] + 0.15]
        if not match:
            bad(f"hole in {f.thread} is {2 * holes_t[0][0].radius:.2f} mm; a {f.size} tapped thread needs "
                f"{sd['tap']}-{sd['tap_hard']} mm")
            return out
        h, t0, t1 = match[0]
        engage = max(0.0, min(L, t1) - max(0.0, t0))
        need = f.min_engagement or 1.5 * d
        thread_end = t1
    if engage + 1e-6 < need:
        bad(f"engages {engage:.2f} mm of thread in {f.thread}; needs {need:.2f} mm")
    # bottoming out: past the end of a blind hole the screw would hit the thread part's material
    beyond = L - thread_end
    if beyond > 0.05:
        s0 = p0 + ax * thread_end
        stub = _cylinder_solid(s0, ax, d / 2 * 0.9, beyond)
        if _overlap(stub, parts[f.thread], s0, s0 + ax * beyond, d / 2 * 0.9) > CLASH_MM3:
            bad(f"too long: the tip runs {beyond:.2f} mm past the end of the hole in {f.thread}", point=tip)
    return out


def check(parts: dict, fasteners: list[Fastener], printed: set | frozenset = frozenset(),
          printer: PrinterProfile = P1S, missing: list | None = None) -> Result:
    """parts: name -> solid, all in the frame the fasteners are given in. printed: the keys of the parts that are
    printed, whose holes come out smaller than drawn on the printer. missing: a list shared by several calls (one per
    link) that collects what the library lacks, for the caller's one summary (`library_finding`); without it, this
    call adds the summary itself."""
    res = Result("fasteners")
    if not fasteners:
        res.summary = {"fasteners": 0, "failed": 0}
        return res
    holes = {k: merge_holes(cylinders(s)) for k, s in parts.items()}
    boxed = {k: _Part(s) for k, s in parts.items()}
    mine: list[tuple[str, bool]] = []
    for f in fasteners:
        res.findings += check_one(f, boxed, holes, printed, printer, mine)
    res.summary = {"fasteners": len(fasteners), "failed": len({x.part for x in res.failures}),
                   "not_in_library": len(mine)}
    if missing is not None:
        missing += mine
    elif mine:
        res.findings.append(library_finding(mine))
    return res


def library_finding(missing: list[tuple[str, bool]]) -> Finding:
    """The one failure for every fastener the library lacks."""
    return Finding("fasteners", "library", library_summary(missing), value=float(len(missing)))


def library_summary(missing: list[tuple[str, bool]]) -> str:
    """One line for every part bd_warehouse lacks: '207 not in the library (bd_warehouse): 189 x pt PT2.0, ...'."""
    from collections import Counter

    n = Counter(w for w, _ in missing)
    unchecked = Counter(w for w, ok in missing if not ok)
    rows = [f"{c} x {w}" + (f" ({unchecked[w]} unchecked: no catalogue sizes)" if unchecked[w] else "")
            for w, c in n.most_common()]
    return (f"{len(missing)} fastener(s) not in the library (bd_warehouse): " + ", ".join(rows) +
            ". Those with catalogue sizes were checked on them; extend the library or choose standard parts")
