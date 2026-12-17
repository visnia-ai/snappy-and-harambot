"""Check 7, holes: every hole or opening holds a fastener, or has a written reason for being there.

Holes. A hole is a group of coaxial cylindrical faces with the material outside them (up to MAX_RADIUS, going at
least MIN_ARC round its axis).

Openings of any other shape (a window, a slot, a pocket cut through a wall), in the printed parts: an inner boundary
loop of a face that (a) is not the rim of a round hole (no concave cylinder of the part runs along the loop's axis),
(b) leads through the part (the faces beyond the loop, flooded without crossing it, reach back round to the face: a
dimple or a boss footprint closes off instead) and (c) has air on both sides at its middle (a boss footprint has
material under it). (After Mico's hole_features.)

What the check is for: a hole cut into a part that nobody can explain (a cut left over from an earlier design, a hole
whose fastener was removed or moved, a tool that cut a window by accident). The space a ring, band, frame or open shell
goes round is the part's own shape, not a cut, so an opening that is the part's inner outline is reported for
information and needs no reason: its loop goes round the part's centre of mass (seen along the opening's normal) and
spans at least OUTLINE_SPAN of the part's extent both ways across it. A window in a plate fails the second test (even a
centred one, until it leaves only a frame), a slot near an edge the first.

A hole or opening is accounted for when:
- a fastener's axis runs along it (as a clearance hole, a tap hole or an insert hole), or
- it lies in the tool that cut it, recorded with its reason (checks.design.Bore: Mico's `bore(target, tool, reason)`):
  the opening's middle, or the hole's middle or its wall, is inside or on the tool, or
- the list of reasoned holes names it (HOLE_REASONS: a point on its axis, and why it is there: a lens opening, cable
  exit, servo hub clearance, microphone port): the fallback for CAD without bore().
"""

from __future__ import annotations

import math

import numpy as np

from .common import Finding, Result, cylinders, faces_of_edges, merge_holes
from .fasteners import coaxial

MAX_RADIUS = 15.0          # larger round openings are features, not holes
MIN_ARC = 170.0            # a concave face going less far round its axis is a rounded inside corner, not a hole
TOOL_TOL = 0.05            # mm: a point this close to a bore tool's surface is on it
FLOOD_LIMIT = 400          # faces: a flood this big has reached the rest of the part
OUTLINE_SPAN = 0.6         # an opening spanning this share of its part both ways, round its centre, is its outline


def _classify(shape, point, tol: float = TOOL_TOL) -> bool:
    """Is a point inside or on a shape (any of its solids)?"""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON
    from OCP.gp import gp_Pnt

    p = gp_Pnt(*map(float, point))
    for s in (shape.solids() or [shape]):
        c = BRepClass3d_SolidClassifier(s.wrapped, p, tol)
        if c.State() in (TopAbs_IN, TopAbs_ON):
            return True
    return False


def _inside(shape, point, tol: float = 1e-6) -> bool:
    """Strictly inside the material (a point on the surface is not)."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Pnt

    p = gp_Pnt(*map(float, point))
    return any(BRepClass3d_SolidClassifier(s.wrapped, p, tol).State() == TopAbs_IN for s in (shape.solids() or [shape]))


def _key(s) -> int:
    return s.wrapped.__hash__() if hasattr(s, "wrapped") else s.__hash__()


def _loop_connects(emap, face, loop_edges) -> bool:
    """Flood the faces on the far side of a loop, never crossing its edges: do they come back round to `face`?"""
    from build123d.topology.kernel import list_shapes
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer

    loop = {e.__hash__() for e in loop_edges}
    fkey = face.__hash__()
    todo, seen = [], set()
    for e in loop_edges:
        if emap.Contains(e):
            todo += [g for g in list_shapes(emap.FindFromKey(e)) if not g.IsSame(face)]
    while todo:
        g = todo.pop()
        k = g.__hash__()
        if k in seen:
            continue
        if k == fkey and g.IsSame(face):
            return True
        seen.add(k)
        if len(seen) > FLOOD_LIMIT:
            return True
        ex = TopExp_Explorer(g, TopAbs_EDGE)
        while ex.More():
            e = ex.Current()
            ex.Next()
            if e.__hash__() in loop or not emap.Contains(e):
                continue
            for h in list_shapes(emap.FindFromKey(e)):
                if h.__hash__() not in seen:
                    todo.append(h)
    return False


def openings(solid, bores_of_part: list | None = None) -> list[dict]:
    """Openings of a part that are not round holes: [{"centre", "normal", "across", "span", "outline"}] (see the
    module's docstring; "outline": the opening is the part's own inner outline, "span" the shares it spans)."""
    from build123d import CenterOf, Vector

    concave = [c for c in cylinders(solid) if c.hole]
    emap = faces_of_edges(solid.wrapped)
    out = []
    cloud = centre = None
    for f in solid.faces():
        inner = f.inner_wires()
        if not inner:
            continue
        for w in inner:
            c = w.center(CenterOf.MASS)                         # the middle of the loop (by its length)
            c = np.array([c.X, c.Y, c.Z])
            owned = False
            for b in concave:                                   # the rim of a round hole (any size): not an opening
                d = c - b.point
                along = float(d @ b.axis)
                radial = float(np.linalg.norm(d - along * b.axis))
                if radial < max(0.3, 0.3 * b.radius) and b.t0 - 0.5 <= along <= b.t1 + 0.5:
                    owned = True
                    break
            if owned:
                continue
            ns = []
            for v in w.vertices()[:6]:
                try:
                    n = f.normal_at(Vector(v.X, v.Y, v.Z))
                    ns.append(np.array([n.X, n.Y, n.Z]))
                except Exception:
                    pass
            if not ns:
                continue
            n = np.sum(ns, axis=0)
            n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-9 else ns[0]
            if not _loop_connects(emap, f.wrapped, [e.wrapped for e in w.edges()]):
                continue                                         # closes off beyond the loop: a dimple or a boss
            if any(_inside(solid, c + n * k) for k in (-1.0, -0.3, 0.0, 0.3, 1.0)):
                continue                                         # material under the loop: a boss footprint
            bb = w.bounding_box()
            same = [o for o in out if abs(abs(float(o["normal"] @ n)) - 1) < 1e-3
                    and np.linalg.norm(np.cross(c - o["centre"], n)) < 0.3]
            if same:                                             # the far end of an opening already found
                continue
            if cloud is None:
                cloud, centre = _cloud(solid), solid.center(CenterOf.MASS)
                centre = np.array([centre.X, centre.Y, centre.Z])
            span, round_centre = _outline(w, c, n, cloud, centre)
            out.append({"centre": c, "normal": n, "across": float(bb.diagonal), "span": span,
                        "outline": round_centre and min(span) >= OUTLINE_SPAN})
    return out


def _plane(n):
    u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _cloud(solid) -> np.ndarray:
    """Points on the part's edges (8 along each): its extent in any direction, without meshing it."""
    pts = []
    for e in solid.edges():
        try:
            pts += [(q.X, q.Y, q.Z) for q in e.positions([i / 7 for i in range(8)])]
        except Exception:
            pass
    return np.array(pts or [(v.X, v.Y, v.Z) for v in solid.vertices()], float)


def _outline(wire, c, n, cloud, centre) -> tuple[tuple[float, float], bool]:
    """How much of the part's extent an opening's loop spans, both ways across it (the loop's own principal
    directions), and whether the loop goes round the part's centre of mass, seen along the normal."""
    try:
        loop = np.array([(q.X, q.Y, q.Z) for q in wire.positions([i / 199 for i in range(200)])], float)   # in order
    except Exception:
        return (0.0, 0.0), False
    u, v = _plane(n)
    flat = lambda X: np.c_[(X - c) @ u, (X - c) @ v]            # noqa: E731
    lp = flat(loop)
    axes = np.linalg.svd(lp - lp.mean(0), full_matrices=False)[2]     # the loop's long and short directions
    span = np.ptp(lp @ axes.T, 0) / np.maximum(np.ptp(flat(cloud) @ axes.T, 0), 1e-9)
    return (round(float(span[0]), 3), round(float(span[1]), 3)), _in_polygon(flat(centre[None])[0], lp)


def _in_polygon(pt, poly) -> bool:
    x, y = pt
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, 1, 0)):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _wall_points(h, n: int = 8) -> np.ndarray:
    a = h.axis / np.linalg.norm(h.axis)
    u = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    mid = h.point + a * (h.t0 + h.t1) / 2
    return np.array([mid + h.radius * (math.cos(t) * u + math.sin(t) * v) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)])


def _bore_reason(tools: list, centre, wall=None) -> str | None:
    """The reason of the first bore tool that contains the middle of a hole or opening, or its wall (>= 3 of 8 points:
    the wall of a ring groove lies on its tool, round a middle that does not)."""
    for tool, reason in tools:
        if _classify(tool, centre):
            return reason
        if wall is not None and sum(_classify(tool, p) for p in wall) >= 3:
            return reason
    return None


def check(parts: dict, fasteners: list, reasons: dict | None = None, tol: float = 0.3, bores: list | None = None,
          printed: set | frozenset | None = None) -> Result:
    """parts: name -> solid in the fasteners' frame. reasons: name -> list of (point, reason); a hole whose axis
    passes within `tol` of the point is explained. bores: checks.design.Bore (or (part, tool, reason)), tools in the
    same frame. printed: the parts searched for openings of any shape (default: none, round holes only)."""
    res = Result("holes")
    counts = {}
    tools = tools_by_part(bores)
    for key, solid in parts.items():
        f, counts[key] = check_part(key, solid, fasteners_of(key, fasteners), (reasons or {}).get(key, []),
                                    tools.get(key, []), printed is not None and key in printed, tol)
        res.findings += f
    res.summary = counts
    return res


def tools_by_part(bores: list | None) -> dict:
    """part key -> [(tool, reason)] of the bores (checks.design.Bore, or (part, tool, reason)) cut in it."""
    tools: dict[str, list] = {}
    for b in bores or []:
        part, tool, reason = (b.part, b.tool, b.reason) if hasattr(b, "reason") else b
        tools.setdefault(part, []).append((tool, reason))
    return tools


def fasteners_of(key: str, fasteners: list) -> list:
    """The fasteners that pass through, thread into or are inserted in a part."""
    return [f for f in fasteners if key in (*f.clamps, f.thread, getattr(f, "inserted", ""))]


def check_part(key: str, solid, mine: list, reasons: list, tools: list, printed: bool = False, tol: float = 0.3
               ) -> tuple[list[Finding], dict]:
    """One part: (findings, its row of the summary). mine: the fasteners in it (fasteners_of); reasons: [(point,
    reason)] for it; tools: [(tool, reason)] of its bores; printed: also look for openings of any shape."""
    out = []
    holes = [h for h in merge_holes(cylinders(solid)) if h.radius <= MAX_RADIUS and h.arc >= MIN_ARC]
    used = set()
    for f in mine:
        ax = np.asarray(f.axis, float) / np.linalg.norm(f.axis)
        for h, _, _ in coaxial(holes, np.asarray(f.start, float), ax):
            used.add(id(h))
    unexplained, by_tool, by_list = [], 0, 0
    for h in holes:
        if id(h) in used:
            continue
        why = None
        for p, reason in reasons:
            off = np.asarray(p, float) - h.point
            if np.linalg.norm(off - (off @ h.axis) * h.axis) <= tol:
                why = reason
                by_list += 1
                break
        if why is None and tools:
            why = _bore_reason(tools, h.point + h.axis * (h.t0 + h.t1) / 2, _wall_points(h))
            by_tool += why is not None
        if why is None:
            unexplained.append(h)
    for h in unexplained:
        mid = h.point + h.axis * (h.t0 + h.t1) / 2
        out.append(Finding("holes", key, f"{2 * h.radius:.2f} mm hole at ({mid[0]:.1f}, {mid[1]:.1f}, "
                           f"{mid[2]:.1f}) holds no fastener and has no reason", value=2 * h.radius, point=mid))
    row = {"holes": len(holes), "fastened": len(used), "by_bore": by_tool, "by_list": by_list,
           "unexplained": len(unexplained)}
    if printed:
        ops = openings(solid)
        bad, outlines = [], []
        for o in ops:
            if _on_fastener(o["centre"], o["normal"], mine):
                continue
            if o["outline"]:
                outlines.append(o)
                continue
            if tools and _bore_reason(tools, o["centre"]):
                continue
            if any(np.linalg.norm(np.cross(np.asarray(p, float) - o["centre"], o["normal"])) <= max(tol, 0.25 * o["across"])
                   for p, _ in reasons):
                continue
            bad.append(o)
        for o in bad:
            c = o["centre"]
            out.append(Finding("holes", key, f"opening about {o['across']:.1f} mm across at ({c[0]:.1f}, "
                               f"{c[1]:.1f}, {c[2]:.1f}) holds no fastener and has no reason",
                               value=o["across"], point=c))
        for o in outlines:
            c = o["centre"]
            out.append(Finding("holes", key, f"opening about {o['across']:.1f} mm across at ({c[0]:.1f}, "
                               f"{c[1]:.1f}, {c[2]:.1f}) is the part's own outline (it goes round the "
                               f"part's centre and spans {o['span'][0]:.0%} x {o['span'][1]:.0%} of it): "
                               f"a ring, frame or shell's mouth, not a hole cut into it", "info",
                               value=o["across"], point=c))
        row.update(openings=len(ops), openings_unexplained=len(bad), outlines=len(outlines))
    return out, row


def _on_fastener(centre, normal, fasteners: list, tol: float = 0.3) -> bool:
    """An opening on a fastener's axis, from 40 mm above its head (a counterbore) to its tip (as Mico's _on_screw)."""
    for f in fasteners:
        ax = np.asarray(f.axis, float) / np.linalg.norm(f.axis)
        d = np.asarray(centre, float) - np.asarray(f.start, float)
        along = float(d @ ax)
        if np.linalg.norm(d - along * ax) < tol and -40 <= along <= f.length + 1:
            return True
    return False
