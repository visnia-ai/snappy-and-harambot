"""Shared pieces of the design checks: findings, parts as meshes, B-rep helpers.

Every check returns a Result: a list of Findings and a short summary. A finding is a
"fail" (the design breaks a rule), a "warn" (worth a look, not a rule) or an "info".
Checks take plain inputs (solids, meshes, lists of fasteners) so that each one can be
tested on a part with a known error before it is trusted on the design.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp_Face
from OCP.gp import gp_Pnt, gp_Vec
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap


@dataclass
class Finding:
    """One thing a check found. `part` is "link/part" for a part (a fastener's, fit's or joint's own name where the
    finding is about that). Where the checker knows the place, `point` says it (mm) and `link` whose frame it is in:
    the frame the link's parts are given in (DesignInputs.links), so a viewer can put a marker on the part at any pose.
    A point the check measured on the whole robot at the standing pose, in no link's frame, has link None and
    frame "world" (the frame DesignInputs.transforms maps links into)."""
    check: str
    part: str
    message: str
    severity: str = "fail"          # fail | warn | info
    value: float | None = None
    link: str | None = None         # the link the finding is on (whose frame `point` is in, unless frame is "world")
    point: tuple[float, float, float] | None = None    # where, mm
    frame: str | None = None        # None: `point` is in `link`'s frame; "world": the world frame at the standing pose

    def __post_init__(self):
        if self.point is not None:                      # plain floats, so report.json holds a list of three numbers
            self.point = tuple(float(v) for v in np.asarray(self.point, float).reshape(3))

    def __str__(self) -> str:
        return f"[{self.severity}] {self.check} {self.part}: {self.message}"


def at(p) -> tuple[float, float, float]:
    """A point as three plain floats (from a numpy array, a build123d Vector or a tuple)."""
    if hasattr(p, "X"):
        return (float(p.X), float(p.Y), float(p.Z))
    return tuple(float(v) for v in np.asarray(p, float).reshape(3))


@dataclass
class Result:
    check: str
    findings: list[Finding] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    @property
    def failures(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "fail"]

    @property
    def passed(self) -> bool:
        return not self.failures


def triangulate(shape, tolerance: float = 0.05, angular: float = 0.2) -> tuple[np.ndarray, np.ndarray, int]:
    """Vertices and triangles of a build123d shape, face by face. A face OpenCascade cannot mesh (a degenerate sliver
    in a maker's model, say) is skipped and counted, where build123d's tessellate() would stop with an error."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(shape.wrapped, tolerance, True, angular, True)
    verts, tris, offset, skipped = [], [], 0, 0
    for f in shape.faces():
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(f.wrapped, loc)
        if poly is None:
            skipped += 1
            continue
        trsf = loc.Transformation()
        for i in range(1, poly.NbNodes() + 1):
            q = poly.Node(i).Transformed(trsf)
            verts.append((q.X(), q.Y(), q.Z()))
        flip = f.wrapped.Orientation() == TopAbs_REVERSED
        for i in range(1, poly.NbTriangles() + 1):
            a, b, c = poly.Triangle(i).Get()
            tris.append((a - 1 + offset, c - 1 + offset, b - 1 + offset) if flip else (a - 1 + offset, b - 1 + offset, c - 1 + offset))
        offset += poly.NbNodes()
    return np.array(verts, float).reshape(-1, 3), np.array(tris, int).reshape(-1, 3), skipped


def _stl_triangles(shape) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of the mesh an OpenCascade shape holds, read back through OpenCascade's own STL writer
    instead of a per-node Python loop (140 s for the Pi camera's 16 485 faces through build123d; about a second this
    way). A face that holds no triangles is left out."""
    import os
    import tempfile

    from OCP.StlAPI import StlAPI_Writer

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shape.stl")
        writer = StlAPI_Writer()
        writer.ASCIIMode = False
        writer.Write(shape, path)                           # False when some face has no triangles; those are left out
        data = np.fromfile(path, dtype=np.uint8) if os.path.exists(path) else np.zeros(84, np.uint8)
    n = int(np.frombuffer(data[80:84].tobytes(), "<u4")[0])
    rec = np.frombuffer(data[84:84 + 50 * n].tobytes(), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    corners = rec["v"].reshape(-1, 3)
    verts, inverse = np.unique(corners, axis=0, return_inverse=True)   # faces share their edges' nodes exactly
    return verts.astype(float), inverse.reshape(-1, 3)


def fast_triangles(shape, tolerance: float = 0.05, angular: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a build123d shape: OpenCascade's mesher as build123d's tessellate() runs it (the
    tolerance a share of each edge's and face's size, on the shape itself, keeping a finer mesh it already holds),
    read back fast (_stl_triangles). A face the mesher cannot handle has no triangles and is left out, as in
    triangulate(). The designs' CAD uses this for the meshes it exports; the checks mesh with triangles()."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools

    if not BRepTools.Triangulation_s(shape.wrapped, tolerance):
        BRepMesh_IncrementalMesh(shape.wrapped, tolerance, True, angular, True)
    return _stl_triangles(shape.wrapped)


def triangles(shape, tolerance: float = 0.05, angular: float = 0.2) -> tuple[np.ndarray, np.ndarray, int]:
    """Vertices and triangles of a build123d shape, in mm, and the number of faces OpenCascade could not mesh (left
    out, as in triangulate()): the mesh lies nowhere more than `tolerance` mm from the surface, and neighbouring facets
    turn by at most `angular` rad.

    OpenCascade meshes a copy of the shape's faces and edges (sharing their geometry, not their mesh), so every call
    meshes afresh and the shape is left as it was. build123d's tessellate() (and fast_triangles()) does neither: it
    reads the tolerance as a share of each edge's and face's size, which leaves the angular limit to decide the mesh,
    and it keeps any mesh the shape already holds that is finer, so a coarse mesh asked for after a fine one is the
    fine one."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location

    copy = BRepBuilderAPI_Copy(shape.wrapped, False, False).Shape()     # new faces and edges, same surfaces, no mesh
    BRepTools.Clean_s(copy)                         # in case the copy shares a mesh with the shape (OCCT versions differ)
    BRepMesh_IncrementalMesh(copy, tolerance, False, angular, True)     # False: the tolerance in mm, not relative
    unmeshed, faces = 0, TopExp_Explorer(copy, TopAbs_FACE)
    while faces.More():
        unmeshed += BRep_Tool.Triangulation_s(TopoDS.Face(faces.Current()), TopLoc_Location()) is None
        faces.Next()
    verts, tris = _stl_triangles(copy)
    return verts, tris, unmeshed


MESH_LOG: dict[str, dict] = {}      # "tolerance/angular" -> meshes made at that level (and loaded from the cache),
#                                     their triangles, faces left out, s
CACHE = None                        # a checks.cache.Store that keeps meshes by the B-rep's hash (checks.run sets it)


def to_mesh(solid, tolerance: float = 0.05, angular: float = 0.2) -> trimesh.Trimesh:
    """A watertight-as-possible triangle mesh of a build123d shape, in mm, within `tolerance` mm of its surface and
    made afresh (see triangles()), or the same mesh from CACHE. Each mesh is counted in MESH_LOG."""
    t = time.perf_counter()
    log = MESH_LOG.setdefault(f"{tolerance:g}/{angular:g}", {"meshes": 0, "cached": 0, "triangles": 0,
                                                             "faces_left_out": 0, "s": 0.0})
    key = None
    if CACHE is not None and CACHE.folder is not None:
        from .cache import shape_hash

        key = CACHE.key("mesh", "common", shape_hash(solid), float(tolerance), float(angular))
        hit = CACHE.get("mesh", key)
        if hit is not None:
            verts, faces, unmeshed = hit
            mesh = trimesh.Trimesh(verts, faces, process=False)
            log["cached"] += 1
            log["triangles"] += len(mesh.faces)
            log["faces_left_out"] += unmeshed
            log["s"] += time.perf_counter() - t
            return mesh
    verts, tris, unmeshed = triangles(solid, tolerance, angular)
    mesh = trimesh.Trimesh(verts, tris, process=True)
    mesh.merge_vertices()
    if key is not None:
        CACHE.put("mesh", key, (np.asarray(mesh.vertices), np.asarray(mesh.faces), unmeshed))
    log["meshes"] += 1
    log["triangles"] += len(mesh.faces)
    log["faces_left_out"] += unmeshed
    log["s"] += time.perf_counter() - t
    return mesh


_BVHS: dict[int, tuple] = {}


def _bvh(mesh) -> "object":
    """An FCL collision object for a mesh's triangles, built once per mesh (and forgotten with it)."""
    import weakref

    import fcl

    hit = _BVHS.get(id(mesh))
    if hit is not None and hit[0]() is mesh:
        return hit[1]
    bvh = fcl.BVHModel()
    bvh.beginModel(len(mesh.vertices), len(mesh.faces))
    bvh.addSubModel(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    bvh.endModel()
    obj = fcl.CollisionObject(bvh, fcl.Transform())
    key = id(mesh)
    _BVHS[key] = (weakref.ref(mesh, lambda _: _BVHS.pop(key, None)), obj)
    return obj


def surface_distance(mesh, points) -> np.ndarray:
    """Distance (mm) from each point to the nearest point of a mesh's surface, exact: as trimesh.proximity.closest_point
    measures it (to within 1e-9 mm), through FCL's bounding-volume tree, 100-200 times faster (8 s for 3000 points on
    an 85k-triangle mesh in trimesh; 0.05 s here). Each point is a triangle shrunk to the point, measured against the
    mesh with FCL's exact triangle-to-triangle distance (its distance from a sphere goes through GJK and is not exact)."""
    import fcl

    obj = _bvh(mesh)
    dot = fcl.BVHModel()
    dot.beginModel(3, 1)
    dot.addSubModel(np.zeros((3, 3)), np.array([[0, 1, 2]], np.int32))
    dot.endModel()
    probe = fcl.CollisionObject(dot, fcl.Transform())
    req = fcl.DistanceRequest(enable_nearest_points=False)
    pts = np.asarray(points, float).reshape(-1, 3)
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        probe.setTranslation(p)
        out[i] = max(0.0, fcl.distance(obj, probe, req, fcl.DistanceResult()))
    return out


def first_hits(mesh, origins, directions, reach=(3.0, 12.0, 48.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first triangle each ray hits: (locations, ray index, triangle index), as trimesh's
    mesh.ray.intersects_location(origins, directions, multiple_hits=False) returns them, through trimesh's own
    ray-triangle test (so the same hits), but each ray looks for candidate triangles only `reach` mm ahead first, then
    farther for the rays that found nothing: trimesh boxes each ray to the far side of the mesh's bounds and tests every
    triangle in that box, which on a fine mesh is most of them. A ray whose nearest hit lies within the reach of a
    round has every triangle that could be hit nearer among its candidates, so it is settled in that round."""
    from trimesh import grouping, intersections, util
    from trimesh import triangles as tri_mod
    from trimesh.constants import tol

    origins = np.asarray(origins, float)
    directions = np.asarray(directions, float)
    tree, triangles, normals = mesh.triangles_tree, mesh.triangles, mesh.face_normals
    todo = np.arange(len(origins))
    got_loc, got_ray, got_tri = [], [], []
    for L in (*reach, None):
        if not len(todo):
            break
        o, d = origins[todo], directions[todo]
        if L is None:                                   # what is left: trimesh's own boxes, to the mesh's far side
            from trimesh.ray.ray_triangle import ray_triangle_candidates
            cand, rid = ray_triangle_candidates(o, d, tree)
        else:
            a, b = o + d * 1e-5, o + d * L              # trimesh starts its boxes 1e-5 ahead of the origin, padded 1e-5
            lo, hi = np.minimum(a, b) - 1e-5, np.maximum(a, b) + 1e-5
            cand, counts = tree.intersection_v(lo, hi)
            cand = np.asarray(cand, np.int64)
            rid = np.repeat(np.arange(len(o)), np.asarray(counts, np.int64))
        settled = np.zeros(len(o), bool) if L is not None else np.ones(len(o), bool)
        if len(cand):
            # trimesh.ray.ray_triangle.ray_triangle_id, from its candidates on
            tc = triangles[cand]
            loc, valid = intersections.planes_lines(plane_origins=tc[:, 0, :], plane_normals=normals[cand],
                                                    line_origins=o[rid], line_directions=d[rid])
            if valid.any():
                bary = tri_mod.points_to_barycentric(tc[valid], loc)
                hit = (bary > -tol.zero).all(axis=1) & (bary < 1 + tol.zero).all(axis=1)
                it, ir, loc = cand[valid][hit], rid[valid][hit], loc[hit]
                dist = util.diagonal_dot(loc - o[ir], d[ir])
                fwd = dist > -1e-6
                it, ir, loc, dist = it[fwd], ir[fwd], loc[fwd], dist[fwd]
                if len(ir):
                    first = np.array([g[dist[g].argmin()] for g in grouping.group(ir)])
                    keep = np.ones(len(first), bool) if L is None else dist[first] <= L
                    first = first[keep]
                    settled[ir[first]] = True
                    got_loc.append(loc[first])
                    got_ray.append(todo[ir[first]])
                    got_tri.append(it[first])
        todo = todo[~settled]
    if not got_ray:
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.vstack(got_loc), np.concatenate(got_ray), np.concatenate(got_tri)


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def faces_of_edges(shape) -> EdgeFaceMap:
    """Map from every edge of a shape to the faces that share it."""
    emap = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    return emap


def face_normal_at(face, point) -> np.ndarray | None:
    """Outward unit normal of a B-rep face at the surface point nearest `point` (respects face orientation)."""
    surf = BRep_Tool.Surface_s(face)
    uv = ShapeAnalysis_Surface(surf).ValueOfUV(gp_Pnt(*map(float, point)), 1e-4)
    p, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal(uv.X(), uv.Y(), p, n)
    v = np.array([n.X(), n.Y(), n.Z()])
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else None


def as_face(shape):
    return TopoDS.Face(shape)


def as_edge(shape):
    return TopoDS.Edge(shape)


@dataclass
class Cylinder:
    """A cylindrical face of a part: axis point, unit direction, radius, extent along the axis, and whether it
    bounds a hole (the solid lies outside it) or a boss (the solid lies inside)."""
    point: np.ndarray
    axis: np.ndarray
    radius: float
    t0: float
    t1: float
    hole: bool
    arc: float = 360.0             # how far round the axis the face(s) go, degrees: a rounded inside corner is 90


def cylinders(solid) -> list[Cylinder]:
    from OCP.GeomAbs import GeomAbs_Cylinder

    out = []
    for f in solid.faces():
        ad = BRepAdaptor_Surface(f.wrapped)
        if ad.GetType() != GeomAbs_Cylinder:
            continue
        cyl = ad.Cylinder()
        ax = cyl.Axis()
        p0 = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
        d = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
        pts = np.array([[v.X, v.Y, v.Z] for v in f.vertices()]) if f.vertices() else np.zeros((0, 3))
        mid = f.center()
        mid = np.array([mid.X, mid.Y, mid.Z])
        ts = (np.vstack([pts, mid[None]]) - p0) @ d
        n = face_normal_at(f.wrapped, mid)
        radial = mid - (p0 + ((mid - p0) @ d) * d)
        hole = n is not None and float(n @ radial) < 0          # normal points at the axis: material is outside
        arc = math.degrees(ad.LastUParameter() - ad.FirstUParameter())
        out.append(Cylinder(p0, d, float(cyl.Radius()), float(ts.min()), float(ts.max()), hole, min(arc, 360.0)))
    return out


def merge_holes(cyls: list[Cylinder], tol: float = 0.02, angle_deg: float = 0.5) -> list[Cylinder]:
    """Group coaxial cylindrical faces of equal radius into single holes."""
    holes: list[Cylinder] = []
    for c in (c for c in cyls if c.hole):
        for h in holes:
            if abs(h.radius - c.radius) > tol or abs(abs(float(h.axis @ c.axis)) - 1) > 1 - math.cos(math.radians(angle_deg)):
                continue
            off = c.point - h.point
            if np.linalg.norm(off - (off @ h.axis) * h.axis) > tol:
                continue
            s = float((c.point - h.point) @ h.axis) * 1.0
            sign = 1.0 if float(h.axis @ c.axis) > 0 else -1.0
            lo, hi = sorted((s + sign * c.t0, s + sign * c.t1))
            side_by_side = hi > h.t0 + 1e-6 and lo < h.t1 - 1e-6          # sectors of one bore add up; stacked ones do not
            h.arc = min(360.0, h.arc + c.arc) if side_by_side else max(h.arc, c.arc)
            h.t0, h.t1 = min(h.t0, lo), max(h.t1, hi)
            break
        else:
            holes.append(Cylinder(c.point.copy(), c.axis.copy(), c.radius, c.t0, c.t1, True, c.arc))
    return holes
