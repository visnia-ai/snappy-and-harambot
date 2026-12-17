"""Check 3, geometry: slivers, tiny faces, short edges, thin walls, and parts that should be symmetric.

- A face is a sliver when its effective width (2 x area / perimeter) is below MIN_FACE_WIDTH.
- A face is tiny when its area is below MIN_FACE_AREA.
- An edge is short when it is shorter than MIN_EDGE.
- Wall thickness is measured by casting rays: from points spread evenly over the surface,
  straight inward along the surface normal, to where the ray leaves the material again. The
  thinnest wall allowed is the printer's (checks/printer.py): two full lines of the nozzle.
- A part declared symmetric is mirrored about its plane and compared with itself.
- A printed part is one solid: pieces that only touch (along an edge, at a point) stay separate solids after a fuse
  and would print loose. A bought part may be several (`multi`, a maker's STEP model).
- Every solid is closed: an edge that bounds only one face is a hole in the surface (an open shell).
- Left/right twins (opt-in, `twins` in the design): a part named with one side's token (" L", "left") is mirrored
  onto the part named with the other's, and a part on the mirror plane onto itself, and their exact mass properties
  (volume, centre of mass, inertia tensor) must agree within TWIN_TOL. (After Mico's check_symmetry.)
"""

from __future__ import annotations

import numpy as np
import trimesh

from OCP.TopoDS import TopoDS

from .common import EdgeFaceMap, Finding, Result, at, first_hits, surface_distance, to_mesh
from .printer import P1S, PrinterProfile

MIN_FACE_WIDTH = 0.25      # mm
MIN_FACE_AREA = 0.05       # mm^2
MIN_EDGE = 0.1             # mm
MIN_WALL = P1S.min_wall_mm  # mm: two lines of the P1S's 0.4 mm nozzle, 0.8
SYM_TOL = 0.1              # mm, including tessellation
TWIN_TOL = 1e-3            # relative: volume, centre (share of the part's size) and inertia of mirrored twins
CENTRED_TOL = 0.1          # mm: a part whose box is centred on the mirror plane this well should be symmetric itself


def face_and_edge_issues(name: str, solid) -> list[Finding]:
    out = []
    for f in solid.faces():
        area = f.area
        perim = sum(e.length for e in f.edges())
        width = 2 * area / perim if perim > 0 else 0.0
        c = f.center()
        where = f"({c.X:.1f}, {c.Y:.1f}, {c.Z:.1f})"
        if area < MIN_FACE_AREA:
            out.append(Finding("geometry", name, f"tiny face, {area:.3f} mm2 at {where}", value=area, point=at(c)))
        elif width < MIN_FACE_WIDTH:
            out.append(Finding("geometry", name, f"sliver face, {width:.3f} mm wide at {where}", value=width, point=at(c)))
    seen = set()
    for e in solid.edges():
        h = e.wrapped.__hash__()
        if h in seen:
            continue
        seen.add(h)
        if e.length < MIN_EDGE:
            c = e.center()
            out.append(Finding("geometry", name, f"short edge, {e.length:.3f} mm at ({c.X:.1f}, {c.Y:.1f}, {c.Z:.1f})",
                               value=e.length, point=at(c)))
    return out


def wall_thickness(mesh: trimesh.Trimesh, samples: int = 4000, seed: int = 0) -> dict:
    """Thickness of the material under evenly spread surface points, by rays cast inward along the normal."""
    rng = np.random.default_rng(seed)
    pts, fidx = trimesh.sample.sample_surface(mesh, samples, seed=int(rng.integers(1 << 31)))
    normals = mesh.face_normals[fidx]
    origins = pts - normals * 1e-3
    locs, ray_idx, tri_idx = first_hits(mesh, origins, -normals)       # mesh.ray.intersects_location's first hits
    thick = np.full(len(pts), np.nan)
    # A wall is measured where the ray meets the far face roughly head-on. A ray that grazes out
    # through a side face (from a narrow end face, such as the 1 mm rim of a shell) measures the
    # face's width along the wall, not the wall's thickness, and is left out.
    facing = (mesh.face_normals[tri_idx] * normals[ray_idx]).sum(1) < -0.5      # far face points the other way
    # measured from the surface point, not from the ray's origin 1e-3 mm inside it (which read every wall 1e-3 mm thin,
    # and a wall drawn at the printer's 0.8 mm as too thin once printability used these rays)
    thick[ray_idx[facing]] = np.linalg.norm(locs[facing] - origins[ray_idx[facing]], axis=1) + 1e-3
    ok = ~np.isnan(thick)
    area_per_sample = mesh.area / samples
    return {"thickness": thick, "points": pts, "min": float(np.nanmin(thick)) if ok.any() else float("nan"),
            "p01": float(np.nanpercentile(thick, 1)) if ok.any() else float("nan"),
            "hit_share": float(ok.mean()), "area_per_sample": area_per_sample}


WALL_RAYS = 8000           # rays per part: the geometry check's, and the printability check's thinnest wall


def walls(solid) -> dict:
    """The wall measurement both the geometry and the printability check use, made once per part: WALL_RAYS rays on a
    fine mesh (0.01 mm: on a 1 mm curved wall, coarse facets misread thickness). See wall_thickness()."""
    return wall_thickness(to_mesh(solid, 0.01, 0.05), samples=WALL_RAYS)


def thinnest(w: dict) -> tuple[float, tuple | None]:
    """(thinnest wall, mm, and where: a point on the surface the ray left from) of a wall measurement."""
    t = w["thickness"]
    if not np.isfinite(t).any():
        return float("nan"), None
    return w["min"], tuple(float(v) for v in w["points"][int(np.nanargmin(t))])


def thin_walls(name: str, mesh: trimesh.Trimesh | None, limit: float = MIN_WALL, min_area: float = 0.5,
               w: dict | None = None) -> tuple[list[Finding], dict]:
    """Walls thinner than `limit` over at least `min_area` mm2, measured on `mesh` (or given as `w`, from walls())."""
    w = wall_thickness(mesh, samples=WALL_RAYS) if w is None else w
    thin = w["thickness"] < limit
    area = float(thin.sum() * w["area_per_sample"])
    out = []
    if thin.sum() >= 3 and area >= min_area:
        p = w["points"][thin][np.nanargmin(w["thickness"][thin])]
        out.append(Finding("geometry", name, f"wall thinner than {limit} mm over about {area:.1f} mm2; thinnest "
                           f"{w['min']:.2f} mm at ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})", value=w["min"], point=p))
    if w["hit_share"] < 0.6:
        out.append(Finding("geometry", name, f"only {w['hit_share']:.0%} of thickness rays found the far side: "
                           "the part's surface is not closed", severity="warn"))
    return out, {"min_wall": w["min"], "wall_p01": w["p01"], "thin_area_mm2": area, "thinnest_at": thinnest(w)[1]}


def symmetry(name: str, solid, point, normal, tol: float = SYM_TOL, samples: int = 4000) -> list[Finding]:
    """Mirror a part about a plane and measure how far its surface lands from itself.

    Uses a very fine tessellation (0.005 mm), so that meshing error, which on curved faces is not
    itself mirror-symmetric, stays far below the tolerance; points are spread over the whole surface,
    including the walls of holes."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    p0 = np.asarray(point, float)
    mesh = to_mesh(solid, 0.005, 0.05)
    pts, _ = trimesh.sample.sample_surface(mesh, samples, seed=1)
    mirrored = pts - 2 * ((pts - p0) @ n)[:, None] * n
    dist = surface_distance(mesh, mirrored)                 # trimesh.proximity.closest_point's distances, through FCL
    worst = float(dist.max())
    if worst > tol:
        p = pts[int(dist.argmax())]
        return [Finding("geometry", name, f"not symmetric about the plane through {tuple(float(v) for v in np.round(p0, 1))} "
                        f"normal {tuple(float(v) for v in np.round(n, 2))}: up to {worst:.2f} mm off, near "
                        f"({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})", value=worst, point=p)]
    return []


def solids_and_shells(name: str, solid, multi: bool = False) -> list[Finding]:
    """One closed solid per printed part: loose pieces and open shells."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED
    from OCP.TopExp import TopExp, TopExp_Explorer

    out = []
    sols = solid.solids()
    if not sols:
        out.append(Finding("geometry", name, "no solid at all: an open shell or loose faces"))
    elif len(sols) > 1 and not multi:
        vols = ", ".join(f"{v:.0f}" for v in sorted((s.volume for s in sols), reverse=True))
        out.append(Finding("geometry", name, f"{len(sols)} separate solids (volumes {vols} mm3): pieces not joined to "
                           "the part would print loose", value=len(sols)))
    for s in sols or [solid]:
        emap = EdgeFaceMap()
        TopExp.MapShapesAndAncestors_s(s.wrapped, TopAbs_EDGE, TopAbs_FACE, emap)
        # an edge on the boundary of exactly one face, counting each face's boundary uses (a seam is used twice by its
        # own face; an INTERNAL or EXTERNAL edge, such as a line a fuse left inside a face, bounds nothing)
        uses, edge_of = {}, {}
        fx = TopExp_Explorer(s.wrapped, TopAbs_FACE)
        while fx.More():
            ex = TopExp_Explorer(fx.Current(), TopAbs_EDGE)
            fx.Next()
            while ex.More():
                e = ex.Current()
                ex.Next()
                if e.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED) or BRep_Tool.Degenerated_s(TopoDS.Edge(e)):
                    continue
                k = e.__hash__()
                uses[k] = uses.get(k, 0) + 1
                edge_of[k] = e
        free = [edge_of[k] for k, n in uses.items() if n == 1]
        if free:
            from build123d import Edge

            gaps = [e for e in free if not _on_another_face(s, emap, e)]
            c = Edge(TopoDS.Edge((gaps or free)[0])).center()
            if gaps:
                out.append(Finding("geometry", name, f"open shell: {len(gaps)} edges bound only one face and no other "
                                   f"face closes them, first at ({c.X:.1f}, {c.Y:.1f}, {c.Z:.1f})", value=len(gaps),
                                   point=at(c)))
            else:
                out.append(Finding("geometry", name, f"{len(free)} edges bound only one face but lie on a neighbouring "
                                   f"face (a T-junction: closed in shape, not in topology; sewing mends it), first at "
                                   f"({c.X:.1f}, {c.Y:.1f}, {c.Z:.1f})", "warn", value=len(free), point=at(c)))
            break
    return out


def _on_another_face(solid, emap, edge, tol: float = 1e-3) -> bool:
    """Does the middle of a free edge lie on a face of the solid other than its own (a T-junction, not a gap)?"""
    from build123d.topology.kernel import list_shapes
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    owners = list_shapes(emap.FindFromKey(edge))
    own = owners[0]
    c = BRepAdaptor_Curve(TopoDS.Edge(edge))
    mid = BRepBuilderAPI_MakeVertex(c.Value((c.FirstParameter() + c.LastParameter()) / 2)).Vertex()
    ex = TopExp_Explorer(solid.wrapped, TopAbs_FACE)
    while ex.More():
        f = ex.Current()
        ex.Next()
        if f.IsSame(own):
            continue
        d = BRepExtrema_DistShapeShape(mid, f)
        if d.IsDone() and d.Value() <= tol:
            return True
    return False


def mass_props(solid) -> tuple[float, np.ndarray, np.ndarray]:
    """(volume, centre, inertia tensor about the centre at unit density) of a shape, summed over its solids, exact."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    for s in solid.solids() or [solid]:
        p = GProp_GProps()
        BRepGProp.VolumeProperties_s(s.wrapped, p)
        g.Add(p)
    c, M = g.CentreOfMass(), g.MatrixOfInertia()
    I = np.array([[M.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    return float(g.Mass()), np.array([c.X(), c.Y(), c.Z()]), I


def _moved(props, T):
    v, c, I = props
    R = np.asarray(T, float)[:3, :3]
    return v, R @ c + np.asarray(T, float)[:3, 3], R @ I @ R.T


def _mirrored(props, point, normal):
    v, c, I = props
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    M = np.eye(3) - 2 * np.outer(n, n)
    return v, c - 2 * ((c - np.asarray(point, float)) @ n) * n, M @ I @ M


def mismatch(a, b, size: float) -> float:
    """Largest relative difference of volume, centre of mass and inertia between two mass properties: 0 for copies."""
    (va, ca, Ia), (vb, cb, Ib) = a, b
    return max(abs(va - vb) / va, float(np.linalg.norm(ca - cb)) / size, float(np.abs(Ia - Ib).max() / np.abs(Ia).max()))


def twin_cases(names: dict, boxes: dict, pairs: list, point, normal, ok: dict | None = None) -> list[tuple]:
    """(label, key a, key b): left/right pairs by name, and parts centred on the plane (b = a). names: key -> part
    name; boxes: key -> (lo, hi) world box at the standing pose."""
    by_name = {}
    for k, n in names.items():
        by_name.setdefault(n, k)
    n_ = np.asarray(normal, float) / np.linalg.norm(normal)
    out = []
    tokens = [t for pair in pairs for t in pair]
    for k, n in names.items():
        if k in (ok or {}):
            continue
        for a, b in pairs:
            if a in n:
                m = n.replace(a, b)
                if m in by_name and by_name[m] not in (ok or {}):
                    out.append((f"{k} <-> {by_name[m]}", k, by_name[m]))
                break
        if not any(t in n for t in tokens) and k in boxes:
            lo, hi = boxes[k]
            off = ((np.asarray(lo) + np.asarray(hi)) / 2 - np.asarray(point, float)) @ n_
            if abs(off) * 2 < CENTRED_TOL:                  # (Mico: |x lo + x hi| < 0.1)
                out.append((f"{k} (about the mirror plane)", k, k))
    return out


def twins(parts: dict, T: dict, pairs: list, point, normal, ok: dict | None = None, tol: float = TWIN_TOL) -> list[Finding]:
    """parts: key -> solid in its link frame; T: key -> link-to-world transform at the standing pose. Mirror twins and
    centred parts compared by exact mass properties (Mico's method), with the volume they do not share on failure."""
    props, boxes, size = {}, {}, {}
    for k, s in parts.items():
        props[k] = _moved(mass_props(s), T[k])
        bb = s.bounding_box()
        corners = np.array([[x, y, z] for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y) for z in (bb.min.Z, bb.max.Z)])
        w = corners @ np.asarray(T[k])[:3, :3].T + np.asarray(T[k])[:3, 3]
        boxes[k] = (w.min(0), w.max(0))
        size[k] = float(bb.diagonal)
    out = []
    for k, why in (ok or {}).items():
        if k in parts:
            out.append(Finding("geometry", k, f"not held to mirror symmetry: {why}", "info"))
    for label, a, b in twin_cases({k: k.split("/", 1)[-1] for k in parts}, boxes, pairs, point, normal, ok):
        mm = mismatch(props[a], _mirrored(props[b], point, normal), size[a])
        if mm > tol:
            d = _volume_difference(parts[a], T[a], parts[b], T[b], point, normal)
            extra = f" (volume not shared {100 * d:.2f} %)" if d is not None else ""
            out.append(Finding("geometry", label, f"not mirror-symmetric: mass properties differ by {100 * mm:.3f} %"
                               f"{extra}", value=mm, point=props[a][1], frame="world"))
        else:
            out.append(Finding("geometry", label, f"mirror-symmetric (mass properties within {100 * mm:.4f} %)", "info",
                               value=mm, point=props[a][1], frame="world"))
    return out


def _volume_difference(a, Ta, b, Tb, point, normal) -> float | None:
    """Share of a's volume that the mirrored b does not share (exact boolean; None when it fails)."""
    try:
        from build123d import Plane

        wa, wb = _world(a, Ta), _world(b, Tb).mirror(Plane(origin=tuple(map(float, point)), z_dir=tuple(map(float, normal))))
        common = wa & wb
        vc = 0.0 if common is None else float(common.volume)
        return (wa.volume + wb.volume - 2 * vc) / max(wa.volume, 1e-9)
    except Exception:
        return None


def _world(solid, T):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    from build123d import Shape

    T = np.asarray(T, float)
    t = gp_Trsf()
    t.SetValues(*T[0, :4], *T[1, :4], *T[2, :4])
    return Shape.cast(BRepBuilderAPI_Transform(solid.wrapped, t, True).Shape())


def check(parts: dict, symmetric: dict | None = None, printer: PrinterProfile = P1S, multi: set | frozenset = frozenset()
          ) -> Result:
    """parts: name -> build123d solid. symmetric: name -> (point, normal) of the plane it must be symmetric about.
    printer: whose thinnest wall the parts are held to. multi: parts that may be several solids."""
    res = Result("geometry")
    measured = {}
    for name, solid in parts.items():
        f, w = check_part(name, solid, (symmetric or {}).get(name), printer, name in multi)
        res.findings += f
        measured[name] = w
    res.summary = summary(measured)
    return res


def check_part(name: str, solid, plane=None, printer: PrinterProfile = P1S, multi: bool = False,
               w: dict | None = None) -> tuple[list[Finding], dict]:
    """One part: (findings, its walls: min_wall, wall_p01, thin_area_mm2, thinnest_at). plane: (point, normal) it must
    be symmetric about, or None. w: its wall measurement (walls()), when made already."""
    out = solids_and_shells(name, solid, multi)
    out += face_and_edge_issues(name, solid)
    f, row = thin_walls(name, None, printer.min_wall_mm, w=walls(solid) if w is None else w)
    out += f
    if plane is not None:
        out += symmetry(name, solid, *plane)
    return out, row


def summary(measured: dict) -> dict:
    return {"parts": len(measured), "walls": {k: round(v["min_wall"], 2) for k, v in measured.items()}}
