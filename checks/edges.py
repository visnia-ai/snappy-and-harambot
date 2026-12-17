"""Check 4, edges: every edge of a printed part has a radius, unless it is on the list of permitted sharp edges.

An edge counts as sharp when the two faces meeting at it are not tangent: their normals at
the edge's midpoint differ by more than SHARP_DEG. The two boundaries of a fillet are tangent
to their neighbours, so a filleted edge passes. A permitted sharp edge is named by the part,
a point it passes near, and a reason, for example a face that must sit flat against a servo.

Three kinds of sharp edge are permitted by category (approved by the user on 2026-10-15), each counted in the report:
  - "hole rim": the rim of a hole, counterbore or countersink: one face a concave cylinder or cone (the part lies
    outside it) of radius up to HOLE_R_MAX;
  - "seat": an edge of a flat face that seats on a bought part of the same link (a good part of the face within
    SEAT_GAP of it), where the edge lies at that part (within SEAT_EDGE of it): outline beyond the contact is rounded;
  - "bed": an edge of the face the part stands on, printed in the orientation the printability check uses.
Every other sharp edge needs a radius, or a named entry on the permitted list (the "strict" rule).

The "reference" rule (the user, 2026-10-18: well-built reference robots must count as passing;
robots/crab-hd1910-hang/analysis/reference_edges.py measures them) permits three more kinds, which is where Pollen's
Microduck and the like leave their printed parts' sharp edges (96-97 % of them, with the hole rims):
  - "inside corner": a concave edge, the part's material on the outside of the corner;
  - "recessed": an edge more than RECESS inside the part's convex hull (in a slot, a pocket, under a lip);
  - "flat outline": an edge of a flat face of at least FLAT_AREA (a plate's outline, a rim's);
and what is left (outside corners between curved faces, on the outside: 0.54 mm per cm2 of printed surface on
Microduck, measured on its meshes at 30 deg) fails only where the whole robot has more than ALLOWANCE of it;
under that, each part's remaining sharp edges are reported as warnings.
"""

from __future__ import annotations

import numpy as np

from build123d.topology.kernel import list_shapes
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane

from .common import Finding, Result, as_edge, as_face, face_normal_at, faces_of_edges, to_mesh

SHARP_DEG = 10.0
HOLE_R_MAX = 12.0          # mm: a concave cylinder this small is a hole (a 22 mm bearing seat counts)
SEAT_GAP = 0.25            # mm: a face this close to a bought part seats on it (pockets have 0.2 mm clearance)
SEAT_SHARE = 0.3           # ... over at least this share of its points
SEAT_EDGE = 0.75           # mm: an edge of a seat this close to the bought part is the contact's own edge
BED_TOL = 0.05             # mm
RULES = ("strict", "reference")
RECESS = 1.0               # mm inside the part's convex hull: a recessed edge ("reference" rule)
FLAT_AREA = 2.0            # mm2: a flat face this large has an outline ("reference" rule)
ALLOWANCE = 1.0            # mm of the remaining sharp edges per cm2 of printed surface, over the whole robot ("reference":
                           # Microduck 0.54)


def sharp_edges(solid, angle_deg: float = SHARP_DEG) -> list[dict]:
    """Every sharp edge: {"mid", "length", "angle", "faces"} (faces: the two B-rep faces meeting there)."""
    emap = faces_of_edges(solid.wrapped)
    out = []
    for i in range(1, emap.Extent() + 1):
        faces = list_shapes(emap.FindFromIndex(i))
        if len(faces) != 2 or faces[0].IsSame(faces[1]):
            continue                                            # seam or free edge
        from build123d import Edge

        edge = Edge(as_edge(emap.FindKey(i)))
        if edge.length < 1e-6:
            continue
        mid = edge.position_at(0.5)
        mid = np.array([mid.X, mid.Y, mid.Z])
        n1, n2 = face_normal_at(as_face(faces[0]), mid), face_normal_at(as_face(faces[1]), mid)
        if n1 is None or n2 is None:
            continue
        angle = float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1))))
        if angle > angle_deg:
            out.append({"mid": mid, "length": edge.length, "angle": angle, "faces": (as_face(faces[0]), as_face(faces[1])),
                        "edge": edge.wrapped})
    return out


def edge_convexity(solid) -> dict:
    """hash(edge) -> [(TopoDS edge, convex?)] for every edge between two faces: convex (an outside corner) where, going
    from the edge into one face (n x t, t the edge's direction as that face's wire runs it, n the face's outward normal),
    that face falls away below the other face's outward side."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer

    sides = {}
    fx = TopExp_Explorer(solid.wrapped, TopAbs_FACE)
    while fx.More():
        f = as_face(fx.Current())
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            e = as_edge(ex.Current())
            c = BRepAdaptor_Curve(e)
            u = 0.5 * (c.FirstParameter() + c.LastParameter())
            pt, d = gp_Pnt(), gp_Vec()
            c.D1(u, pt, d)
            t = np.array([d.X(), d.Y(), d.Z()])
            if np.linalg.norm(t) > 1e-12:
                t = t / np.linalg.norm(t) * (-1.0 if e.Orientation() == TopAbs_REVERSED else 1.0)
                n = face_normal_at(f, np.array([pt.X(), pt.Y(), pt.Z()]))
                if n is not None:
                    sides.setdefault(hash(e), []).append((e, np.cross(n, t), n))
            ex.Next()
        fx.Next()
    out = {}
    for h, ss in sides.items():
        if len(ss) == 2:
            (e, in1, _), (_, _, n2) = ss
            out.setdefault(h, []).append((e, float(in1 @ n2) < 0))
    return out


def is_convex(convexity: dict, edge) -> bool:
    """Whether a TopoDS edge is an outside corner, by edge_convexity()'s map (an edge it has not seen counts as one)."""
    return next((cv for w, cv in convexity.get(hash(edge), ()) if w.IsSame(edge)), True)


def reference_category(e: dict, convexity: dict, hull, area) -> str | None:
    """The "reference" rule's own categories for a sharp edge (see the module's docstring), or None. hull: the part's
    convex hull (a mesh); area: face -> its area."""
    import trimesh

    if not is_convex(convexity, e["edge"]):
        return "inside corner"
    if float(trimesh.proximity.signed_distance(hull, e["mid"][None])[0]) > RECESS:
        return "recessed"
    if any(_is_plane(f) and area(f) >= FLAT_AREA for f in e["faces"]):
        return "flat outline"
    return None


def _area(face) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g)
    return float(g.Mass())


def _is_hole_face(face, point) -> bool:
    """A concave cylinder or cone of radius up to HOLE_R_MAX at `point`: the part lies outside it (a hole's wall)."""
    s = BRepAdaptor_Surface(face)
    kind = s.GetType()
    if kind == GeomAbs_Cylinder:
        ax, r = s.Cylinder().Axis(), s.Cylinder().Radius()
    elif kind == GeomAbs_Cone:
        ax, r = s.Cone().Axis(), None
    else:
        return False
    o, d = ax.Location(), ax.Direction()
    o, d = np.array([o.X(), o.Y(), o.Z()]), np.array([d.X(), d.Y(), d.Z()])
    radial = (point - o) - ((point - o) @ d) * d
    rr = float(np.linalg.norm(radial))
    if rr < 1e-9 or (r if r is not None else rr) > HOLE_R_MAX:
        return False
    n = face_normal_at(face, point)
    return n is not None and float(n @ (radial / rr)) < 0.0       # the outward normal points at the axis: a hole


def _face_points(points: np.ndarray, tris: np.ndarray, n: int = 24) -> np.ndarray:
    """Points spread over a face: its mesh's vertices and triangle centres, n of them evenly through that list."""
    v = np.asarray(points, float).reshape(-1, 3)
    if len(tris):
        v = np.vstack([v, v[np.asarray(tris)].mean(1)])
    if len(v) > n:
        v = v[np.linspace(0, len(v) - 1, n).astype(int)]
    return v


def plane_points(solid, tolerance: float = 0.1, angular: float = 0.3) -> list[tuple[object, np.ndarray]]:
    """(face, points spread over it) for each flat face of a solid, from a mesh within `tolerance` mm of the surface
    made afresh on a copy of the solid (as common.triangles meshes): the same points whatever was meshed before."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    copy = BRepBuilderAPI_Copy(solid.wrapped, False, False).Shape()     # same faces, in the same order, no mesh
    BRepTools.Clean_s(copy)
    BRepMesh_IncrementalMesh(copy, tolerance, False, angular, True)     # False: the tolerance in mm
    out, ours, theirs = [], TopExp_Explorer(solid.wrapped, TopAbs_FACE), TopExp_Explorer(copy, TopAbs_FACE)
    seen = set()
    while ours.More() and theirs.More():
        f, g = TopoDS.Face(ours.Current()), TopoDS.Face(theirs.Current())
        ours.Next()
        theirs.Next()
        if f.__hash__() in seen or not _is_plane(f):
            continue
        seen.add(f.__hash__())
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(g, loc)
        if poly is None:
            out.append((f, np.zeros((0, 3))))
            continue
        trsf = loc.Transformation()
        pts = np.array([[q.X(), q.Y(), q.Z()] for q in (poly.Node(i).Transformed(trsf)
                                                        for i in range(1, poly.NbNodes() + 1))], float)
        tris = np.array([poly.Triangle(i).Get() for i in range(1, poly.NbTriangles() + 1)], int).reshape(-1, 3) - 1
        if g.Orientation() == TopAbs_REVERSED:
            tris = tris[:, ::-1]
        out.append((f, _face_points(pts, tris)))
    return out


def _is_plane(face) -> bool:
    return BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane


def seat_faces(solid, bought: list):
    """(the flat faces of `solid` lying within SEAT_GAP of the bought-part meshes over SEAT_SHARE of their points, a
    function giving the distance of points from those meshes) - or (empty, None) with no bought parts."""
    import trimesh

    from .common import surface_distance

    if not bought:
        return [], None
    near = trimesh.util.concatenate(list(bought))

    def dist(points):                                   # unsigned, as abs(trimesh's signed_distance)
        return surface_distance(near, points)

    out = []
    lo, hi = near.bounds[0] - 1.0, near.bounds[1] + 1.0
    for f, pts in plane_points(solid):
        if not len(pts):
            continue
        inside = ((pts >= lo) & (pts <= hi)).all(1)
        if inside.mean() < SEAT_SHARE:
            continue
        d = dist(pts)
        if float((d <= SEAT_GAP).mean()) >= SEAT_SHARE:
            out.append(f)
    return out, dist


def bed_faces(solid, up: str | None) -> set:
    """The flat faces the part stands on with `up` (printability's orientation key) facing up."""
    from .printability import ORIENT

    if up is None:
        return set()
    R = ORIENT[up]
    zs = [np.asarray([[p.X, p.Y, p.Z] for p in f.vertices()]) @ R.T for f in solid.faces()]
    zmin = min(float(z[:, 2].min()) for z in zs if len(z))
    out = set()
    for f, z in zip(solid.faces(), zs):
        if len(z) and _is_plane(f.wrapped) and float(z[:, 2].max()) <= zmin + BED_TOL:
            out.add(f.wrapped)
    return out


def classify(e: dict, seats, bed, dist=None) -> str | None:
    """The category that permits a sharp edge, or None. dist: points -> distance from the bought parts (seat_faces)."""
    f1, f2 = e["faces"]
    if _is_hole_face(f1, e["mid"]) or _is_hole_face(f2, e["mid"]):
        return "hole rim"
    if dist is not None and any(f1.IsSame(s) or f2.IsSame(s) for s in seats) \
            and float(dist(e["mid"][None])[0]) <= SEAT_EDGE:
        return "seat"
    if any(f1.IsSame(b) or f2.IsSame(b) for b in bed):
        return "bed"
    return None


def print_orientation(solid, forced: str | None = None) -> str:
    """The side the printability check stands the part on (its least-support orientation, unless one is forced)."""
    from .printability import ORIENT, support_area

    if forced:
        return forced
    mesh = to_mesh(solid, 0.08, 0.3)
    scored = {k: support_area(mesh, R) for k, R in ORIENT.items()}
    return min(scored, key=lambda k: (scored[k][0], -scored[k][1]))


def check(parts: dict, permitted: dict | None = None, bought: dict | None = None, print_up: dict | None = None,
          categories: bool = True, rule: str = "strict") -> Result:
    """parts: name -> solid. permitted: name -> list of (point, radius, reason): a sharp edge whose midpoint lies
    within `radius` of `point` is allowed, for that reason. bought: name -> meshes of the bought parts in the same link
    (for "seat"). print_up: name -> orientation key (else the least-support one, as printability picks). rule: "strict"
    or "reference" (the module's docstring)."""
    res = Result("edges")
    rows = {}
    for name, solid in parts.items():
        f, rows[name] = check_part(name, solid, (permitted or {}).get(name, []), (bought or {}).get(name, []),
                                   (print_up or {}).get(name), categories, rule)
        res.findings += f
    res.findings = allowance(res.findings, rows, rule)
    res.summary = summary(rows, rule)
    return res


def allowance(findings: list[Finding], rows: dict, rule: str = "strict") -> list[Finding]:
    """Under the "reference" rule: the parts' remaining sharp edges are warnings while the whole robot has at most
    ALLOWANCE mm of them per cm2 of printed surface, failures past it; a line says which."""
    if rule != "reference":
        return findings
    left = sum(r.get("left_mm", 0.0) for r in rows.values())
    area = sum(r.get("area_mm2", 0.0) for r in rows.values()) / 100.0
    density = left / area if area else 0.0
    ok = density <= ALLOWANCE
    out = []
    for f in findings:
        if f.check == "edges" and f.severity == "fail" and ok:
            f.severity = "warn"
        out.append(f)
    out.append(Finding("edges", "(all printed parts)",
                       f"outside corners between curved faces left sharp: {left:.0f} mm on {area:.0f} cm2 of printed "
                       f"surface, {density:.2f} mm/cm2 against the {ALLOWANCE} allowed (Microduck 0.54)",
                       severity="info" if ok else "fail", value=density))
    return out


def check_part(name: str, solid, allowed: list, bought: list, up: str | None = None, categories: bool = True,
               rule: str = "strict") -> tuple[list[Finding], dict]:
    """One part: (findings, its row: sharp edges, those left, those permitted by category, the length left and the
    part's area). allowed: [(point, radius, reason)]; bought: the meshes of the bought parts in its link; up: the side
    it prints facing up; rule: "strict" or "reference"."""
    if rule not in RULES:
        raise ValueError(f"edge rule {rule!r}: one of {RULES}")
    sharp = sharp_edges(solid)
    listed = [e for e in sharp if any(np.linalg.norm(e["mid"] - np.asarray(p)) <= r for p, r, _ in allowed)]
    rest = [e for e in sharp if not any(e is l for l in listed)]
    cats = {}
    if categories and rest:
        seats, dist = seat_faces(solid, bought)
        bed = bed_faces(solid, print_orientation(solid, up))
        kept = []
        for e in rest:
            c = classify(e, seats, bed, dist)
            if c:
                cats[c] = cats.get(c, 0) + 1
            else:
                kept.append(e)
        rest = kept
    if categories and rest and rule == "reference":
        convexity, hull, kept = edge_convexity(solid), to_mesh(solid, 0.1, 0.5).convex_hull, []
        areas = {}

        def area(f):
            h = hash(f)
            if h not in areas:
                areas[h] = _area(f)
            return areas[h]
        for e in rest:
            c = reference_category(e, convexity, hull, area)
            if c:
                cats[c] = cats.get(c, 0) + 1
            else:
                kept.append(e)
        rest = kept
    out = []
    if rest:
        total = sum(e["length"] for e in rest)
        worst = max(rest, key=lambda e: e["angle"])
        m = worst["mid"]
        out.append(Finding("edges", name, f"{len(rest)} sharp edges without a radius ({total:.0f} mm in all), "
                           f"e.g. a {worst['angle']:.0f} deg edge at ({m[0]:.1f}, {m[1]:.1f}, {m[2]:.1f})",
                           value=len(rest), point=m))
    return out, {"sharp": len(sharp), "left": len(rest), "by_category": {"listed": len(listed), **cats},
                 "left_mm": float(sum(e["length"] for e in rest)), "area_mm2": float(solid.area)}


def summary(rows: dict, rule: str = "strict") -> dict:
    out = {"rule": rule, "sharp_edges": {k: v["left"] for k, v in rows.items()},
           "permitted": {k: v["sharp"] - v["left"] for k, v in rows.items()},
           "permitted_by_category": {k: v["by_category"] for k, v in rows.items()}}
    if rule == "reference":
        area = sum(v.get("area_mm2", 0.0) for v in rows.values()) / 100.0
        out["left_mm_per_cm2"] = (sum(v.get("left_mm", 0.0) for v in rows.values()) / area) if area else 0.0
        out["allowance_mm_per_cm2"] = ALLOWANCE
    return out
