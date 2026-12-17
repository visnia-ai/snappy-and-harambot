"""Check 5, manufacturability for FDM printing, held to the printer in checks/printer.py (the Bambu Lab P1S):
thinnest wall, area that needs support, bridges, size against the build volume, smallest hole, and colours
against the AMS.

Each printed part is tried in the six axis-aligned orientations (or only the one it is declared to print in).
A down-facing surface needs support when it is steeper than the printer's overhang angle from vertical (45
degrees: its normal points within 45 degrees of straight down) and it is not lying on the bed. The
orientation with the least such area is reported, with the bed contact area, and the rest is checked in it:
- the thinnest wall, against two lines of the nozzle;
- the part's size, against the build volume (and the corner the AMS's filament cutter takes);
- every flat ceiling, as a bridge: its span (twice the farthest it reaches from a wall under it) against
  the filament's maximum bridging length;
- every hole, against the smallest hole the printer makes to size;
- the colours of a part printed in several (one print group), against the AMS's slots.
"""

from __future__ import annotations

import numpy as np
import trimesh

from .common import Finding, Result, cylinders, merge_holes, to_mesh
from .printer import P1S, PrinterProfile

OVERHANG_DEG = P1S.overhang_deg
SUPPORT_WARN_MM2 = P1S.support_warn_mm2
HOLE_MAX_RADIUS, HOLE_MIN_ARC = 15.0, 170.0      # as checks/holes.py: larger openings and rounded corners are not holes
ORIENT = {"+z": np.eye(3), "-z": np.diag([1, -1, -1]),
          "+x": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]), "-x": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
          "+y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), "-y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])}


def support_area(mesh, R: np.ndarray, bed_tol: float = 0.2, overhang_deg: float = OVERHANG_DEG) -> tuple[float, float]:
    """(area needing support, area on the bed) with the part rotated by R so that +z is up."""
    v = mesh.vertices @ R.T
    tri = v[mesh.faces]
    n = mesh.face_normals @ R.T
    zmin = v[:, 2].min()
    on_bed = (tri[:, :, 2].max(1) < zmin + bed_tol) & (n[:, 2] < -0.99)
    down = n[:, 2] < -np.cos(np.radians(overhang_deg))
    a = mesh.area_faces
    return float(a[down & ~on_bed].sum()), float(a[on_bed].sum())


def bridge_spans(mesh, R: np.ndarray, bed_tol: float = 0.2, samples: int = 1500) -> list[tuple[float, np.ndarray]]:
    """Flat ceilings off the bed with the part rotated by R, as (span, a point on it in the part's frame). A ceiling is
    held along the edges of its outline where a wall goes down from it; its span is twice the farthest any point of it
    lies from such an edge: a bridge's length between two walls, or twice a ledge's reach from one wall. A ceiling held
    by no wall (it hangs from a slope) is measured against its whole outline."""
    v = mesh.vertices @ R.T
    tri = v[mesh.faces]
    n = mesh.face_normals @ R.T
    zmin = v[:, 2].min()
    sel = np.where((n[:, 2] < -0.99) & (tri[:, :, 2].max(1) >= zmin + bed_tol))[0]
    if not len(sel):
        return []
    mask = np.zeros(len(mesh.faces), bool)
    mask[sel] = True
    adj = mesh.face_adjacency
    pairs = adj[mask[adj[:, 0]] & mask[adj[:, 1]]]
    # the faces on each edge of the mesh, to find what lies across a ceiling's outline: every (edge, face) of the mesh
    # sorted by the edge, so the faces on a set of edges are one searchsorted away (no Python loop over the mesh)
    nv = len(mesh.vertices)
    ekey = mesh.edges_sorted[:, 0].astype(np.int64) * nv + mesh.edges_sorted[:, 1]
    order = np.argsort(ekey, kind="stable")
    ekey, eface = ekey[order], np.asarray(mesh.edges_face)[order]
    face_zmin = tri[:, :, 2].min(1)
    out = []
    for comp in trimesh.graph.connected_components(pairs, nodes=sel, min_len=1):
        comp = np.asarray(comp)
        if mesh.area_faces[comp].sum() < 1.0:
            continue
        inside = np.zeros(len(mesh.faces), bool)
        inside[comp] = True
        faces = mesh.faces[comp]
        e = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        uniq, count = np.unique(e, axis=0, return_counts=True)
        outline = uniq[count == 1]
        # an outline edge is held where a face across it, not in the ceiling, reaches more than 0.05 mm below it
        okey = outline[:, 0].astype(np.int64) * nv + outline[:, 1]
        lo, hi = np.searchsorted(ekey, okey, "left"), np.searchsorted(ekey, okey, "right")
        rows = np.repeat(np.arange(len(outline)), hi - lo)              # outline edge of each (edge, face) entry
        f = eface[np.arange(len(rows)) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo) + np.repeat(lo, hi - lo)]
        held = np.zeros(len(outline), bool)
        held[rows[~inside[f] & (face_zmin[f] < v[outline[rows, 0], 2] - 0.05)]] = True
        edge = outline[held] if held.any() else outline
        a, b = v[edge[:, 0], :2], v[edge[:, 1], :2]
        sub = trimesh.Trimesh(mesh.vertices, faces, process=False)
        pts, _ = trimesh.sample.sample_surface_even(sub, samples, seed=0)
        p = (pts @ R.T)[:, :2]
        ab = b - a
        t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
        d = np.linalg.norm(p[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)
        k = int(d.argmax())
        out.append((2 * float(d[k]), pts[k]))
    return out


def holes_of(solid) -> list:
    return [h for h in merge_holes(cylinders(solid)) if h.radius <= HOLE_MAX_RADIUS and h.arc >= HOLE_MIN_ARC]


def fits_bed(size, printer: PrinterProfile = P1S) -> bool:
    X, Y, Z = printer.build_volume_mm
    a, b = sorted(size[:2])
    return size[2] <= Z and a <= min(X, Y) and b <= max(X, Y)


def clears_cutter(size, printer: PrinterProfile = P1S) -> bool:
    """Whether the footprint fits beside or behind the corner the filament cutter's stopper takes."""
    X, Y, _ = printer.build_volume_mm
    cx, cy = printer.cutter_corner_mm
    return any(w <= X - cx or d <= Y - cy for w, d in (size[:2], size[1::-1]))


def colours(groups: dict, printer: PrinterProfile = P1S) -> list[Finding]:
    """groups: print group -> the colours (RGBA) of its pieces. A group printed in more colours than the AMS holds fails."""
    out = []
    for g, cols in groups.items():
        n = len({tuple(round(float(c), 3) for c in col[:3]) for col in cols})
        if n > printer.colours:
            out.append(Finding("printability", g, f"printed in {n} colours; {printer.ams_units} AMS hold "
                               f"{printer.colours} (up to {printer.ams_max_units} AMS, {printer.ams_slots * printer.ams_max_units} "
                               "colours, on a P1S)", value=n))
    return out


def check(parts: dict, orientation: dict | None = None, printer: PrinterProfile = P1S,
          groups: dict | None = None, walls: dict | None = None) -> Result:
    """parts: name -> solid. orientation: name -> one of ORIENT's keys, the side that faces up on the printer.
    groups: print group -> colours of its pieces (a multi-colour print). printer: the limits (checks/printer.py).
    walls: name -> (thinnest wall mm, where) as the geometry check measured them (geometry.walls() and thinnest()): one
    set of rays serves both checks; a part without one is measured here the same way."""
    res = Result("printability")
    table = {}
    for name, solid in parts.items():
        f, row = check_part(name, solid, (orientation or {}).get(name), printer, (walls or {}).get(name))
        res.findings += f
        table[name] = row
    res.findings += colours(groups or {}, printer)
    res.summary = table
    return res


def check_part(name: str, solid, up: str | None = None, printer: PrinterProfile = P1S, wall: tuple | None = None
               ) -> tuple[list[Finding], dict]:
    """One printed part: (findings, its row of the summary). up: the side it must print facing up (else the orientation
    needing least support). wall: (thinnest wall mm, where) from geometry.walls() and thinnest(); None measures it."""
    from .geometry import thinnest, walls

    out = []
    mesh = to_mesh(solid, 0.08, 0.3)
    options = {k: ORIENT[k] for k in ([up] if up else ORIENT)}
    scored = {k: support_area(mesh, R, overhang_deg=printer.overhang_deg) for k, R in options.items()}
    best = min(scored, key=lambda k: (scored[k][0], -scored[k][1]))
    sup, bed = scored[best]
    R = ORIENT[best]
    wall, wall_at = thinnest(walls(solid)) if wall is None else wall
    v = mesh.vertices @ R.T
    size = v.max(0) - v.min(0)
    spans = bridge_spans(mesh, R)
    holes = holes_of(solid)
    small = min((2 * h.radius for h in holes), default=float("nan"))
    row = {"up": best, "support_mm2": round(sup, 1), "bed_mm2": round(bed, 1), "min_wall_mm": round(wall, 2),
           "size_mm": [round(float(s), 1) for s in size],
           "longest_bridge_mm": round(max((s for s, _ in spans), default=0.0), 1),
           "smallest_hole_mm": round(small, 2)}
    if wall < printer.min_wall_mm:
        out.append(Finding("printability", name, f"thinnest wall {wall:.2f} mm, below the {printer.min_wall_mm} mm "
                           f"(two lines) a {printer.nozzle_mm} mm nozzle prints", value=wall, point=wall_at))
    if not fits_bed(size, printer):
        other = [k for k in ORIENT if fits_bed(np.ptp(mesh.vertices @ ORIENT[k].T, axis=0), printer)]
        X, Y, Z = printer.build_volume_mm
        out.append(Finding("printability", name, f"{size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm with {best} "
                           f"up does not fit the {X:.0f} x {Y:.0f} x {Z:.0f} mm the printer prints"
                           + (f"; it fits with {', '.join(other)} up" if other else " in any orientation"),
                           value=float(size.max())))
    elif not clears_cutter(size, printer):
        out.append(Finding("printability", name, f"{size[0]:.0f} x {size[1]:.0f} mm footprint reaches the "
                           f"{printer.cutter_corner_mm[0]:.0f} x {printer.cutter_corner_mm[1]:.0f} mm corner the "
                           "filament cutter takes: print without the AMS", severity="warn", value=float(size[:2].max())))
    if sup > printer.support_warn_mm2:
        out.append(Finding("printability", name, f"needs support under {sup:.0f} mm2 printed with {best} up",
                           severity="warn", value=sup, point=support_centre(mesh, R, printer.overhang_deg)))
    for span, p in spans:
        if span > printer.bridge_max_mm:
            out.append(Finding("printability", name, f"bridge spans {span:.0f} mm at ({p[0]:.1f}, {p[1]:.1f}, "
                               f"{p[2]:.1f}) with {best} up, more than the {printer.bridge_max_mm:.0f} mm PLA "
                               "bridges without support", severity="warn", value=span, point=p))
    for h in holes:
        if 2 * h.radius < printer.min_hole_mm:
            mid = h.point + h.axis * (h.t0 + h.t1) / 2
            out.append(Finding("printability", name, f"{2 * h.radius:.2f} mm hole at ({mid[0]:.1f}, {mid[1]:.1f}, "
                               f"{mid[2]:.1f}): below the {printer.min_hole_mm} mm the printer makes to size",
                               value=2 * h.radius, point=mid))
    if bed < 1.0:
        out.append(Finding("printability", name, f"almost no flat face to stand on ({bed:.1f} mm2 with "
                           f"{best} up)", severity="warn", value=bed))
    return out, row


def support_centre(mesh, R: np.ndarray, overhang_deg: float = OVERHANG_DEG, bed_tol: float = 0.2) -> tuple:
    """The area-weighted centre, in the part's own frame, of the surface support_area() counts as needing support."""
    v = mesh.vertices @ R.T
    tri = v[mesh.faces]
    n = mesh.face_normals @ R.T
    on_bed = (tri[:, :, 2].max(1) < v[:, 2].min() + bed_tol) & (n[:, 2] < -0.99)
    sel = (n[:, 2] < -np.cos(np.radians(overhang_deg))) & ~on_bed
    a = mesh.area_faces[sel]
    return tuple(float(c) for c in (mesh.triangles_center[sel] * a[:, None]).sum(0) / max(float(a.sum()), 1e-12))
