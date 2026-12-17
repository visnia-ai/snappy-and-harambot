"""Rounding the printed parts' edges (checklist 4): every sharp edge gets a radius, except the three kinds the user
approved for every design (2026-10-15): a hole's, counterbore's or countersink's rim; an edge of a flat face where it
seats on a bought part of the same link; the outline of the face the part is printed standing on. The edges are
classified with the edge check's own functions (checks/edges.py), so what is rounded here is what the check asks for.

A fillet is kept only if it leaves the part as clean as it was: no more tiny faces, short edges or slivers by the
geometry check's own measure, no new opening, and no more of the link's bought parts (servos, screws) inside it (a
fillet in a counterbore's inside corner fills it under the screw's head), and no new round hole. The worker saves the
part after every fillet that works. Once a part is rounded it is measured whole, as the checks measure it: a wall
thinner than the printer's two lines (or the unrounded part's thinnest, if that is less), or a round hole it was not
drawn with, is traced by bisection over the saved steps to the fillet that made it; the part goes back to the step
before, that fillet is banned, and the rounding carries on from there (a few times at most; a part still bad after that
stays as drawn).

OpenCascade's fillet fails on some edges (next to tiny faces, where two fillets would cross) and on a few it crashes
the process. Each part is rounded in a worker process: the edges are tried all at once, then in groups (a face's
outline; a run of tangent edges, approved ones included, since a fillet that stops partway along a tangent run leaves a
sliver at its end; edges meeting at vertices), then one by one, at the radius asked for and then at smaller ones. A
shallow crease takes a larger radius (a fillet's face is r x the crease's turn wide, so 0.5 mm on a 20 deg crease is a
sliver), and a group that failed is not tried again at that radius until a fillet changes the part near it; the worker saves the part after every fillet that worked and
names the edges it is trying, so when it crashes it is started again from there without that edge (or, for a group,
without that group: its edges are still tried on their own). What cannot be
rounded is reported, not hidden. Results are cached by the part's shape and the parts near it (the bought and printed
parts within REACH of its surface: _reach): a rebuild rounds only the parts that changed, and a part whose shape is
the same but whose neighbours changed keeps its rounding once the new neighbours are checked against it (_reuse).
round_parts() runs the parts' workers side by side (6 at a time by default) and gives each part 90 s of fillet work: what is rounded by then is kept (so a cold build is bounded; the result can
depend on the machine's speed, and is cached).

    rounding.py --worker <state folder>      (run by round_part_safe)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "out" / "round_cache"
PY = sys.executable


def _f(v, d=6):
    """v to d decimals, with -0 written as 0 (a centre at -1e-12 one run and +1e-12 the next)."""
    return f"{(round(v, d) or 0.0):.{d}f}"


def _sig(solid):
    """The part's geometry, whatever order its faces come in: every face's kind, area and centre, sorted (a boolean can
    hand back the same faces in another order from run to run, so the B-rep's own bytes differ)."""
    rows = []
    for f in solid.faces():
        c = f.center()
        rows.append(f"{f.geom_type.name}|{_f(f.area)}|{_f(c.X)}|{_f(c.Y)}|{_f(c.Z)}")
    return hashlib.sha256(("\n".join(sorted(rows)) + f"|{_f(solid.volume)}").encode()).hexdigest()


def _tag(shape):
    bb = shape.bounding_box()
    return ",".join(_f(v, 4) for v in (bb.min.X, bb.min.Y, bb.min.Z, bb.max.X, bb.max.Y, bb.max.Z)) + \
        f"|{_f(shape.volume, 4)}|{len(shape.faces())}"


def tag(shape):
    """A bought part's shape in a few numbers that do not change from run to run (its B-rep's box, volume and face
    count; a mesh of it can be triangulated differently each time), kept by the shape's B-rep hash (cadcache: the
    exact box and the volume cost ~20 ms a part, 18 s a build for the ~450 bought parts; the hash ~5 ms)."""
    from cadcache import memo
    return memo("tags", shape, _tag)


def _key(solid, r, up, tags):
    h = hashlib.sha256()
    h.update(_sig(solid).encode())
    h.update(f"{r:.3f}|{up}|v17".encode())
    for t_ in sorted(tags):                          # the nearby bought parts
        h.update(t_.encode())
    return h.hexdigest()[:32]


def _convexity(solid):
    """hash(edge) -> [(TopoDS edge, convex?)]: the edge check's own (checks/edges.py, edge_convexity)."""
    from checks.edges import edge_convexity
    return edge_convexity(solid)


def unrounded(solid, bought, up, skip=()):
    """The sharp edges no approved category covers (build123d Edges of `solid`), less those whose midpoints are in skip."""
    from build123d import Edge
    from build123d.topology.kernel import list_shapes

    from checks.common import as_edge, as_face, face_normal_at, faces_of_edges
    from checks.edges import SHARP_DEG, bed_faces, classify, seat_faces

    seats, dist = seat_faces(solid, bought)
    bed = bed_faces(solid, up)
    emap = faces_of_edges(solid.wrapped)
    cvx = _convexity(solid)
    skip = np.asarray(skip, float).reshape(-1, 3)
    out = []
    for i in range(1, emap.Extent() + 1):
        faces = list_shapes(emap.FindFromIndex(i))
        if len(faces) != 2 or faces[0].IsSame(faces[1]):
            continue
        edge = Edge(as_edge(emap.FindKey(i)))
        if edge.length < 1e-6:
            continue
        p = edge.position_at(0.5)
        mid = np.array([p.X, p.Y, p.Z])
        if len(skip) and np.min(np.linalg.norm(skip - mid, axis=1)) < 0.02:
            continue
        n1, n2 = face_normal_at(as_face(faces[0]), mid), face_normal_at(as_face(faces[1]), mid)
        if n1 is None or n2 is None:
            continue
        turn = float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1))))
        if turn <= SHARP_DEG:
            continue
        if classify({"mid": mid, "faces": (as_face(faces[0]), as_face(faces[1]))}, seats, bed, dist) is None:
            edge.turn = turn                              # degrees between the two faces' normals
            edge.convex = next((cv for w, cv in cvx.get(hash(edge.wrapped), ()) if w.IsSame(edge.wrapped)), False)
            out.append(edge)
    return out


def _mid(e):
    p = e.position_at(0.5)
    return [p.X, p.Y, p.Z]


def _groups(solid, todo):
    """The edges to try together, largest first: all of them; the sharp edges round each face's outline (a loop of
    tangent arcs and lines fillets as one); each tangent run, whole; the chains of edges meeting at vertices; then each
    edge alone. (Through OpenCascade's maps: it runs after every fillet that works.)"""
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
    from OCP.TopExp import TopExp, TopExp_Explorer

    from checks.common import EdgeFaceMap
    from build123d.topology.kernel import list_shapes
    index = {}                                          # hash -> [(todo position, TopoDS edge)]
    for k, e in enumerate(todo):
        index.setdefault(hash(e.wrapped), []).append((k, e.wrapped))

    def find(sh):
        for k, w in index.get(hash(sh), ()):
            if w.IsSame(sh):
                return k
        return None
    seen, out = set(), []

    def add(g):
        key = tuple(sorted(id(e) for e in g))
        if g and key not in seen:
            seen.add(key)
            out.append(g)
    add(list(todo))
    for f in solid.faces():
        for w in [f.outer_wire()] + list(f.inner_wires()):
            ks, ex = set(), TopExp_Explorer(w.wrapped, TopAbs_EDGE)
            while ex.More():
                k = find(ex.Current())
                if k is not None:
                    ks.add(k)
                ex.Next()
            add([todo[k] for k in sorted(ks)])
    cvx = None
    for run in tangent_runs(solid, todo):               # tangent runs, whole (approved edges in them too)
        cvx = cvx or _convexity(solid)
        for e in run:
            if not hasattr(e, "convex"):
                e.convex = next((cv for w, cv in cvx.get(hash(e.wrapped), ()) if w.IsSame(e.wrapped)), False)
        add(run)
    v2e = EdgeFaceMap()                                 # chains: sharp edges joined at their vertices (union-find)
    TopExp.MapShapesAndAncestors_s(solid.wrapped, TopAbs_VERTEX, TopAbs_EDGE, v2e)
    root = list(range(len(todo)))

    def top(k):
        while root[k] != k:
            root[k] = root[root[k]]
            k = root[k]
        return k
    for i in range(1, v2e.Extent() + 1):
        ks = [k for k in (find(x) for x in list_shapes(v2e.FindFromIndex(i))) if k is not None]
        for k in ks[1:]:
            root[top(k)] = top(ks[0])
    chains = {}
    for k in range(len(todo)):
        chains.setdefault(top(k), []).append(todo[k])
    for ch in chains.values():
        add(ch)
    for e in todo:
        add([e])
    return sorted(out, key=len, reverse=True)


def tangent_runs(solid, todo, tol_deg=3.0, most=40):
    """For each of the edges in todo, the run of edges joined to it, vertex to vertex, where two edges run on tangent
    (an outline of tangent arcs and lines, a hull of circles, is one run), as build123d Edges; seams and edges with one
    face left out, runs longer than `most` edges dropped."""
    from build123d import Edge
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from build123d.topology.kernel import list_shapes

    from checks.common import EdgeFaceMap, as_edge   # OCP's indexed map of shapes to lists of shapes
    v2e, e2f = EdgeFaceMap(), EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(solid.wrapped, TopAbs_VERTEX, TopAbs_EDGE, v2e)
    TopExp.MapShapesAndAncestors_s(solid.wrapped, TopAbs_EDGE, TopAbs_FACE, e2f)

    def fillable(e):
        fs = list_shapes(e2f.FindFromKey(e)) if e2f.Contains(e) else []
        return len(fs) == 2 and not fs[0].IsSame(fs[1])

    def tan(e, v):
        c = BRepAdaptor_Curve(e)
        u = BRep_Tool.Parameter_s(v, e)
        p, d = gp_Pnt(), gp_Vec()
        c.D1(u, p, d)
        n = d.Magnitude()
        return None if n < 1e-12 else np.array([d.X(), d.Y(), d.Z()]) / n

    cos_tol = np.cos(np.radians(tol_deg))
    out = []
    for e0 in todo:
        run, queue = [e0.wrapped], [e0.wrapped]
        while queue and len(run) <= most:
            x = as_edge(queue.pop())
            for v in (TopExp.FirstVertex_s(x), TopExp.LastVertex_s(x)):
                if not v2e.Contains(v):
                    continue
                tx = tan(x, v)
                for y in list_shapes(v2e.FindFromKey(v)):
                    if any(y.IsSame(z) for z in run) or not fillable(y):
                        continue
                    ty = tan(as_edge(y), v)
                    if tx is not None and ty is not None and abs(float(tx @ ty)) > cos_tol:
                        run.append(y)
                        queue.append(y)
        if 1 < len(run) <= most:
            out.append([Edge(as_edge(z)) for z in run])
    return out


def shallow_r(edges, r, most=3.0):
    """The radius to try on these edges: r, or more where every one of them is a shallow crease (its fillet's face,
    r x the turn wide, must clear the geometry check's narrowest face by 30 %); None when even `most` would not."""
    from checks.geometry import MIN_FACE_WIDTH
    turns = [getattr(e, "turn", 90.0) for e in edges]
    if max(turns) > 40.0:
        return r
    need = 1.3 * MIN_FACE_WIDTH / np.radians(min(turns))
    return r if need <= r else (round(float(need), 2) if need <= most else None)


def _region(edges, r, solid=None):
    """The box a fillet of radius r on these edges can change: the edges' box and, given the solid, every face that
    meets them at an edge or a vertex (a fillet reshapes those faces wherever they reach: a lip's end face trimmed by
    a fillet along its bottom edge split off a sliver 8 mm away), r + 0.5 mm round it."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    boxes = [e.bounding_box(optimal=False) for e in edges]
    if solid is not None:
        vs = [v for e in edges for v in e.vertices()]
        for f in solid.faces():
            if any(e.is_same(x) for x in f.edges() for e in edges) or any(v.is_same(u) for u in f.vertices() for v in vs):
                boxes.append(f.bounding_box(optimal=False))
    for bb in boxes:
        lo = np.minimum(lo, [bb.min.X, bb.min.Y, bb.min.Z])
        hi = np.maximum(hi, [bb.max.X, bb.max.Y, bb.max.Z])
    return lo - (r + 0.5), hi + (r + 0.5)


def _state(solid, near, region, probe=None):
    """What a fillet must not make worse, in the region it changes: the geometry check's findings there (tiny faces,
    slivers and short edges, by its own limits), the openings (faces' inner wires), and how many of the nearby bought
    parts' vertices there lie inside the part (OpenCascade's point classifier). Outside the region nothing changes."""
    from build123d import Vector
    from checks.geometry import MIN_EDGE, MIN_FACE_AREA, MIN_FACE_WIDTH
    lo, hi = region

    def hit(bb):
        return bb.min.X <= hi[0] and bb.max.X >= lo[0] and bb.min.Y <= hi[1] and bb.max.Y >= lo[1] \
            and bb.min.Z <= hi[2] and bb.max.Z >= lo[2]
    faces = [f for f in solid.faces() if hit(f.bounding_box(optimal=False))]
    issues, openings, seen = [], 0, set()           # where the geometry check's findings are
    for f in faces:
        area, perim = f.area, sum(e.length for e in f.edges())
        if area < MIN_FACE_AREA or (perim > 0 and 2 * area / perim < MIN_FACE_WIDTH):
            c = f.center()
            issues.append((c.X, c.Y, c.Z))
        openings += len(f.inner_wires())
        for e in f.edges():
            h = e.wrapped.__hash__()
            if h not in seen:
                seen.add(h)
                if e.length < MIN_EDGE:
                    c = e.center()
                    issues.append((c.X, c.Y, c.Z))
    return np.array(issues).reshape(-1, 3), openings, _inside(solid, _probe(near, region) if probe is None else probe)


def _probe(near, region, spacing=0.1, most=4000, edges=None, reach=None):
    """Points on the neighbours' surfaces in the region, about `spacing` apart (vertices alone miss a fillet that
    fills a counterbore's corner under a screw head), the same points for the part before and after a fillet; with
    `edges`, only those within `reach` of them (a fillet changes the part nowhere else)."""
    import trimesh
    from scipy.spatial import cKDTree
    lo, hi = region
    tree = None
    if edges:
        ep = np.vstack([[tuple(e.position_at(u)) for u in np.linspace(0, 1, max(2, int(e.length / 0.2) + 1))]
                        for e in edges])
        tree = cKDTree(ep)
    pts = []
    for m in near:
        keep = ((m.vertices[m.faces] >= lo) & (m.vertices[m.faces] <= hi)).all(axis=2).any(axis=1)
        if tree is not None and keep.any():           # and, with edges, only the triangles that come within reach
            tri = m.vertices[m.faces[keep]]
            size = np.linalg.norm(tri - tri.mean(axis=1, keepdims=True), axis=2).max(axis=1)
            near_ = tree.query(tri.mean(axis=1))[0] <= reach + size
            keep[np.flatnonzero(keep)[~near_]] = False
        if not keep.any():
            continue
        sub = trimesh.Trimesh(m.vertices, m.faces[keep], process=False)
        n = int(min(most, max(20, sub.area / spacing ** 2)))
        p, _ = trimesh.sample.sample_surface(sub, n, seed=0)
        q = np.vstack([p, sub.vertices[np.unique(sub.faces)]])
        if tree is not None:
            q = q[tree.query(q)[0] <= reach]
        pts.append(q)
    return np.vstack(pts) if pts else np.zeros((0, 3))


def _inside(solid, pts, tol=1e-4):
    """How many points lie strictly inside the solid (on its surface does not count: a seated part touches)."""
    if not len(pts):
        return 0
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    cl = BRepClass3d_SolidClassifier(solid.wrapped)
    n = 0
    for q in pts:
        cl.Perform(gp_Pnt(float(q[0]), float(q[1]), float(q[2])), tol)
        n += cl.State() == TopAbs_IN
    return int(n)


def _issue_points(solid):
    """Where the geometry check finds a tiny face, a sliver or a short edge on the part (all of it: a fillet can split
    a face far from its edges)."""
    from checks.geometry import face_and_edge_issues
    return np.array([f.point for f in face_and_edge_issues("part", solid)], float).reshape(-1, 3)


STEP_T = {}                                           # the last try's time in each step (CRAB_ROUND_TRACE)


def _try(solid, edges, r, base=None, near=(), cur_pts=None):
    t_ = time.time()
    STEP_T.clear()
    try:
        new = solid.fillet(r, edges)
    except Exception:
        return None
    finally:
        STEP_T["fillet"] = time.time() - t_
    if new is None or not new.is_valid or len(new.solids()) != 1:
        STEP_T["why: invalid"] = 0.0
        return None
    if abs(new.volume - solid.volume) > 0.08 * solid.volume:
        STEP_T["why: volume"] = 0.0
        return None
    if base is not None:
        reg = _region(edges, r, solid)
        # a fillet on outside corners only takes material away: it cannot put any into a neighbour (and the probe is
        # most of a try's time)
        t_ = time.time()
        pr = np.zeros((0, 3)) if all(getattr(e, "convex", False) for e in edges) else \
            _probe(near, _region(edges, r), edges=edges, reach=r + 0.3)
        STEP_T["probe"], t_ = time.time() - t_, time.time()
        if cur_pts is not None:                      # the geometry check's findings come from the whole part (below)
            o1, o0 = _openings(new, reg), _openings(solid, reg)
            i0 = i1 = np.zeros((0, 3))
        else:
            (i1, o1, _), (i0, o0, _) = _state(new, near, reg, ()), _state(solid, near, reg, ())
        n0, n1 = 0, _intrudes(new, solid, pr)
        everywhere = (np.full(3, -1e9), np.full(3, 1e9))  # (a hole's faces can come from two fillets far apart)
        if _round_holes(new, everywhere) > _round_holes(solid, everywhere):
            STEP_T["why: round hole"] = 0.0
            return None                              # inside fillets that met in a groove: the holes check sees a hole
        STEP_T[f"state ({len(pr)} points)"], t_ = time.time() - t_, time.time()
        if cur_pts is not None:                      # the whole part's findings, before and after
            i0, i1 = cur_pts, _issue_points(new)
        STEP_T["issues"] = time.time() - t_
        fresh = [q for q in i1 if not len(i0) or np.min(np.linalg.norm(i0 - q, axis=1)) > 0.5]
        if fresh or o1 > o0 or n1 > n0:
            STEP_T["why: " + ("sliver" if fresh else "opening" if o1 > o0 else "neighbour")] = 0.0
            return None                              # a new sliver or short edge, an opening, material in a neighbour
    return new


def _round_holes(solid, region):
    """How many round holes, by the holes check's own measure, have their axis's middle in the region."""
    from checks.common import cylinders, merge_holes
    from checks.holes import MAX_RADIUS, MIN_ARC
    lo, hi = region
    n = 0
    for h in merge_holes(cylinders(solid)):
        if h.radius <= MAX_RADIUS and h.arc >= MIN_ARC:
            m = h.point + h.axis * 0.5 * (h.t0 + h.t1)
            n += bool(((m >= lo) & (m <= hi)).all())
    return n


def _openings(solid, region):
    """How many openings (faces' inner wires) the faces in the region have."""
    lo, hi = region
    n = 0
    for f in solid.faces():
        bb = f.bounding_box(optimal=False)
        if bb.min.X <= hi[0] and bb.max.X >= lo[0] and bb.min.Y <= hi[1] and bb.max.Y >= lo[1] \
                and bb.min.Z <= hi[2] and bb.max.Z >= lo[2]:
            n += len(f.inner_wires())
    return n


def _intrudes(new, old, pts):
    """How many of the neighbours' points lie strictly inside what a fillet added to the part (new less old: a few mm3
    in inside corners, so far quicker to classify against than the whole part); points on its surface do not count."""
    if not len(pts):
        return 0
    try:
        added = new - old
    except Exception:
        return _inside(new, pts) - _inside(old, pts)
    if added is None or not added.solids() or added.volume < 1e-6:
        return 0
    bb = added.bounding_box(optimal=False)
    lo, hi = np.array([bb.min.X, bb.min.Y, bb.min.Z]) - 0.01, np.array([bb.max.X, bb.max.Y, bb.max.Z]) + 0.01
    pts = pts[((pts >= lo) & (pts <= hi)).all(axis=1)]
    return sum(_inside(s_, pts) for s_ in added.solids())


def _near(solid, bought, pad=1.0, index=False):
    """The bought parts whose boxes come within `pad` of the part's (or their indices)."""
    bb = solid.bounding_box(optimal=False)
    lo = np.array([bb.min.X, bb.min.Y, bb.min.Z]) - pad
    hi = np.array([bb.max.X, bb.max.Y, bb.max.Z]) + pad
    k = [i for i, m in enumerate(bought) if (m.bounds[0] <= hi).all() and (m.bounds[1] >= lo).all()]
    return k if index else [bought[i] for i in k]


HANG_S = 30.0       # s past its time a worker may take to return before it is stopped (its fillets so far kept): 60
                    # until 2026-10-27, when the shell dome's worker hung on every rebuild that changed its key
REACH = 1.5         # mm: a part this close to a part's surface is one its rounding can meet: a fillet moves the surface
                    # by at most its radius (0.8 here), a face seats on a bought part within 0.25 (checks.edges.SEAT_GAP);
                    # the rest covers the coarse mesh below (REACH_TOL)
REACH_TOL = 0.2     # mm: the part's mesh for that test


def _reach_memo(solid, meshes, tags):
    """_reach, kept by the part's B-rep hash and the tags of the parts whose boxes come near it (cadcache): a warm build
    needs neither the part's mesh nor FCL's trees (3 s a build)."""
    from cadcache import memo
    k = _near(solid, meshes, pad=REACH, index=True)
    if not k:
        return []
    sel = set(memo("reach", solid, lambda s: [tags[i] for i in _reach(s, meshes)],      # (kept as the parts' tags, not
                   extra=f"{REACH}|{REACH_TOL}|" + ";".join(tags[i] for i in k)))      # their places in the list)
    return [i for i in k if tags[i] in sel]


def _reach(solid, meshes):
    """The indices of the meshes (bought parts, or the link's other printed parts) within REACH of the part's surface:
    what the rounding can meet, so what its cache key and its worker take. Boxes first, then FCL's exact
    triangle-to-triangle distance against a coarse mesh of the part. (2026-10-23: both took every part whose box met the
    part's box, and the shell dome's box holds the whole body: any part added to the body re-rounded the dome.)"""
    k = _near(solid, meshes, pad=REACH, index=True)
    if not k:
        return []
    import fcl

    from checks.common import _bvh, to_mesh
    part = _bvh(to_mesh(solid, tolerance=REACH_TOL, angular=0.5))
    req = fcl.DistanceRequest()
    return [i for i in k if fcl.distance(part, _bvh(meshes[i]), req, fcl.DistanceResult()) <= REACH]


def _worker(state: Path):
    """Round state/in.brep, saving state/current.brep after each fillet that works and state/attempt.json before each
    try; state/done.json at the end."""
    import trimesh
    from build123d import export_brep, import_brep

    prm = json.loads((state / "params.json").read_text())
    src = state / "current.brep" if (state / "current.brep").exists() else state / "in.brep"
    solid = import_brep(str(src))
    bz = np.load(state / "bought.npz")
    bought = [trimesh.Trimesh(bz[f"v{k}"], bz[f"f{k}"], process=False) for k in range(int(bz["n"]))]
    oz = np.load(state / "others.npz") if (state / "others.npz").exists() else None
    others = [trimesh.Trimesh(oz[f"v{k}"], oz[f"f{k}"], process=False) for k in range(int(oz["n"]))] if oz is not None else []
    done, tries, radii = prm.get("done", 0), 0, prm.get("radii", [])
    rr, skip = prm.get("r_now", prm["r"]), prm.get("skip", [])
    t0, deadline = time.time(), float(prm.get("deadline_s", 1e9))
    trace = bool(os.environ.get("CRAB_ROUND_TRACE"))   # each try's time, to the worker's log
    steps_dir, sj = state / "steps", state / "steps.json"   # the part after each fillet that worked, and the fillets
    steps_dir.mkdir(exist_ok=True)
    steps = json.loads(sj.read_text()) if sj.exists() else []
    near = _near(solid, bought) + _near(solid, others)   # what a fillet must keep clear of: the link's other parts
    base = True                                      # guard every fillet (see _try)
    cur_pts = _issue_points(solid)
    ff = state / "failed.json"                       # (the group's edge midpoints, radius) that failed on the part as is,
    failed = ({(tuple(tuple(m) for m in g), r_) for g, r_ in json.loads(ff.read_text())}   # kept across restarts
              if ff.exists() else set())

    def keep_failed():
        ff.write_text(json.dumps([[list(map(list, g)), r_] for g, r_ in failed]))
    crashed = {tuple(sorted(tuple(float(v) for v in np.round(m, 2)) for m in g))     # groups that crashed it
               for g in prm.get("bad_groups", [])}
    ladder = [x for x in sorted({prm["r"], round(prm["r"] * 0.6, 3), 0.3, 0.2}, reverse=True)
              if x <= prm["r"] + 1e-9 and x >= prm["r_min"] - 1e-9]   # the radius tried, then smaller ones
    while rr >= prm["r_min"] and tries < prm["budget"] and time.time() - t0 < deadline:
        t_u = time.time()
        todo = unrounded(solid, bought, prm["up"], skip)
        if trace:
            print(f"{time.time() - t0:7.2f} s  {len(todo)} sharp at r {rr} ({time.time() - t_u:.2f} s)", file=sys.stderr, flush=True)
        if not todo:
            break
        progress = False
        for chunk in _groups(solid, todo):
            r_try = shallow_r(chunk, rr)
            if r_try is None:
                continue
            k_ = (tuple(sorted(tuple(float(v) for v in np.round(_mid(e), 2)) for e in chunk)), float(r_try))
            if k_ in failed or k_[0] in crashed:     # tried on this part as it is now: it would fail again
                continue
            tries += 1
            (state / "attempt.json").write_text(json.dumps({"mids": [_mid(e) for e in chunk], "r": r_try, "done": done,
                                                            "radii": radii}))
            t_try = time.time()
            new = _try(solid, chunk, r_try, base, near, cur_pts)
            if trace:
                print(f"{time.time() - t0:7.2f} s  try {len(chunk):3d} edges at {r_try}: "
                      f"{'ok' if new is not None else 'no'} in {time.time() - t_try:.2f} s "
                      f"({', '.join(f'{k} {v:.2f}' for k, v in STEP_T.items())})", file=sys.stderr, flush=True)
            if new is not None:
                n_new = len([e for e in chunk if any(e.is_same(x) for x in todo)])
                lo, hi = _region(chunk, r_try, solid)
                failed = {f_ for f_ in failed            # a fillet here may let a failed group near it work now
                          if not any(((np.array(m) >= lo) & (np.array(m) <= hi)).all() for m in f_[0])}
                keep_failed()
                solid, done, progress = new, done + n_new, True
                cur_pts = _issue_points(solid)
                if r_try not in radii:
                    radii.append(r_try)
                export_brep(solid, str(state / "current.brep"))
                steps.append({"mids": [_mid(e) for e in chunk], "r": r_try, "done": done, "radii": list(radii),
                              "r_now": rr})
                export_brep(solid, str(steps_dir / f"{len(steps):04d}.brep"))
                sj.write_text(json.dumps(steps))
                prm.update(done=done, radii=radii, r_now=rr)
                (state / "params.json").write_text(json.dumps(prm))
                break
            failed.add(k_)
            keep_failed()
            if tries >= prm["budget"] or time.time() - t0 >= deadline:
                break
        if not progress:
            lower = [x for x in ladder if x < rr - 1e-9]
            rr = lower[0] if lower else 0.0
            prm.update(r_now=rr)
            (state / "params.json").write_text(json.dumps(prm))
    export_brep(solid, str(state / "current.brep"))
    left = len(unrounded(solid, bought, prm["up"]))
    (state / "done.json").write_text(json.dumps({"done": done, "left": left, "radii": radii}))


def _bad(job, solid):
    """A wall thinner than the floor (the printer's two lines, or the unrounded part's thinnest), more round holes
    than the part was drawn with (two inside fillets meeting in a groove read as a hole), or a print mesh that does not
    close where the drawn part's did (a fillet that made two faces touch along a line: the upper arm's, 2026-10-27)."""
    _, spots, thick = _thin_spots(job["whole"](solid), job["floor"])
    if len(spots) and _new_thin(job, spots, thick):
        return True
    if _round_holes(solid, (np.full(3, -1e9), np.full(3, 1e9))) > job["holes"]:
        return True
    if "open0" not in job:
        job["open0"] = _open_mesh(job["solid"])
    return not job["open0"] and _open_mesh(solid)


def _open_mesh(solid):
    """Whether the part's print mesh does not close: meshed as analysis/export_print_parts.py meshes it and read back as
    an STL keeps it (float32 vertices, merged), an edge left with one triangle, or with more than two."""
    import trimesh

    from checks.common import triangles
    from checks.printfiles import mesh_faults
    v, f, _ = triangles(solid, 0.02, 0.1)
    m = trimesh.Trimesh(np.asarray(v, np.float32).astype(float), np.asarray(f), process=True)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    o, folded, _, _ = mesh_faults(m)
    return bool(o or folded)


def _new_thin(job, spots, thick):
    """Whether the rounding made any of these thin spots (thickness `thick` on the rounded part): off the drawn part's
    surface (where a fillet cut), or where the drawn part, measured there along its own normal with the same rays, was
    thicker by more than 0.05 mm (a fillet on the wall's far side thinned it). A spot as thin on the drawn part is the
    drawing's own (the rays are spread at random, so it can show up only in the rounded part's measurement)."""
    import trimesh

    from checks.common import first_hits, to_mesh
    if "mesh0" not in job:
        job["mesh0"] = to_mesh(job["whole"](job["solid"]), 0.01, 0.05)
    m0 = job["mesh0"]
    q, d, tri = trimesh.proximity.closest_point(m0, spots)
    if (d > 0.3).any():
        return True
    n = m0.face_normals[tri]
    origins = q - n * 1e-3
    locs, ray, hit = first_hits(m0, origins, -n)
    facing = (m0.face_normals[hit] * n[ray]).sum(1) < -0.5
    t0 = np.full(len(q), np.inf)
    t0[ray[facing]] = np.linalg.norm(locs[facing] - origins[ray[facing]], axis=1) + 1e-3
    return bool((t0 > np.asarray(thick) + 0.05).any())


def _first_bad(job, state, quick=False):
    """The number of the first saved step after which the part is bad (see _bad), by bisection over the steps the
    worker saved; None if the part as it stands is fine. quick: only whether it is bad now (1 if so)."""
    from build123d import import_brep
    if not _bad(job, import_brep(str(state / "current.brep"))):
        return None
    if quick:
        return 1
    steps = json.loads((state / "steps.json").read_text()) if (state / "steps.json").exists() else []
    lo, hi = 0, len(steps)                           # step lo is fine (0: the part as drawn), step hi is bad
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _bad(job, import_brep(str(state / "steps" / f"{mid:04d}.brep"))):
            hi = mid
        else:
            lo = mid
    return max(hi, 1)


def _roll_back(state, k):
    """Undo saved steps k and later; the fillet of step k is never tried again."""
    import shutil
    steps = json.loads((state / "steps.json").read_text()) if (state / "steps.json").exists() else []
    prm = json.loads((state / "params.json").read_text())
    if k <= len(steps):
        prm["bad_groups"] = prm.get("bad_groups", []) + [steps[k - 1]["mids"]]
    keep = steps[:k - 1]
    for f in (state / "steps").glob("*.brep"):
        if int(f.stem) >= k:
            f.unlink()
    (state / "steps.json").write_text(json.dumps(keep))
    if keep:
        shutil.copy(state / "steps" / f"{len(keep):04d}.brep", state / "current.brep")
        last = keep[-1]
        prm.update(done=last["done"], radii=last["radii"], r_now=last["r_now"])
    else:
        (state / "current.brep").unlink(missing_ok=True)
        prm.update(done=0, radii=[], r_now=prm["r"])
    for f in ("done.json", "attempt.json", "failed.json"):
        (state / f).unlink(missing_ok=True)
    (state / "params.json").write_text(json.dumps(prm))


def _thin_spots(solid, limit):
    """(the thinnest wall, the points on the part's surface where its wall is thinner than `limit`, the thickness at
    each), by the checks' own ray measurement."""
    from checks.geometry import walls
    w = walls(solid)
    t = np.nan_to_num(w["thickness"], nan=1e9)
    return w["min"], w["points"][t < limit], t[t < limit]


def _adopt(old, key):
    """The result cached under the key as it was until 2026-10-23 (every part whose box met the part's), taken for the
    key as it is now (the parts within REACH of its surface): the parts it no longer counts are out of every fillet's
    reach, so the rounding is the same (checked then on all 36 of crab-hd1910-hang's: the same sharp edges either way,
    the nearest part dropped 1.6 mm from the surface); a rebuild needs no rounding afresh for the change of key."""
    if old == key or not all((CACHE / f"{old}{ext}").exists() for ext in (".brep", ".json")):
        return
    for ext in (".brep", ".json"):
        src, dst = CACHE / f"{old}{ext}", CACHE / f"{key}{ext}"
        try:
            os.link(src, dst)                               # (the same file: no second copy on disk)
        except OSError:
            dst.write_bytes(src.read_bytes())


def _reuse(base, key, solid, near, up):
    """The part's last rounding when only its neighbours changed (the same shape, radius, side up and second colour:
    `base`), kept for the new key if the new neighbours change nothing it was judged by: none of their surface lies
    inside what its fillets added (the guard's own test), and no edge it left sharp as seated on a bought part needs a
    radius now. Then a change of the screws, say, re-rounds no part round them (2026-10-27: a change of screw heads
    re-rounded all 30 parts, 14 minutes). (the rounded solid, its meta) or None."""
    from build123d import import_brep
    last = CACHE / f"{base}.last"
    if not last.exists():
        return None
    old = last.read_text().strip()
    res, meta = CACHE / f"{old}.brep", CACHE / f"{old}.json"
    if old == key or not (res.exists() and meta.exists()):
        return None
    rounded, m = import_brep(str(res)), json.loads(meta.read_text())
    if m.get("done", 0) > 0:                         # (a part its rounding left as drawn has nothing to re-check)
        bb = solid.bounding_box(optimal=False)
        region = (np.array([bb.min.X, bb.min.Y, bb.min.Z]) - 1.0, np.array([bb.max.X, bb.max.Y, bb.max.Z]) + 1.0)
        if _intrudes(rounded, solid, _probe(near, region)) > 0:
            return None
        if m.get("left", -1) >= 0 and len(unrounded(rounded, near, up)) > m["left"]:
            return None
    _adopt(old, key)
    return rounded, m


def round_parts(jobs, workers=6, cap=90.0, r_min=0.2, budget=600, restarts=60, wall=0.8, rollbacks=4, log=print):
    """Round several parts side by side. jobs = {name: (solid, bought meshes of its link, print-up axis, radius,
    the bought parts' tags (tag(), in the same order), and optionally the link's other printed parts' meshes and tags
    (kept clear of, not seated on), and a solid printed with it in one piece (the other colour: walls are measured on
    the two together))};
    returns {name: (the rounded solid, edges rounded, edges left sharp, the radii used)}. Each part's workers get `cap`
    seconds of fillet work (crash restarts share it); a part that comes out with a wall below the printer's two lines (or
    the unrounded part's own thinnest) or a new round hole is rolled back to before the fillet that did it, which is
    banned, and carries on with what is left of its time (at least half of `cap`), at most `rollbacks` times; a part
    still bad after that stays as it was drawn."""
    from build123d import Vector, export_brep, import_brep

    CACHE.mkdir(parents=True, exist_ok=True)
    results, pending, same = {}, [], {}             # same: key -> the names of identical parts (rounded once)
    for name, job_ in jobs.items():
        solid, bought, up, r, tags = job_[:5]
        others, otags = (job_[5], job_[6]) if len(job_) > 6 else ([], [])
        mate = job_[7] if len(job_) > 7 else None
        ix = _reach_memo(solid, bought, tags)
        near = [bought[i] for i in ix]
        ox = _reach_memo(solid, others, otags)
        key = _key(solid, r, up, [tags[i] for i in ix] + [f"printed|{otags[i]}" for i in ox]
                   + ([f"printed with|{tag(mate)}"] if mate is not None else []))
        base = _key(solid, r, up, [f"printed with|{tag(mate)}"] if mate is not None else [])   # the part alone
        res, meta = CACHE / f"{key}.brep", CACHE / f"{key}.json"
        if not (res.exists() and meta.exists()):           # rounded before the key took only the parts within REACH
            _adopt(_key(solid, r, up, [tags[i] for i in _near(solid, bought, index=True)]
                        + [f"printed|{otags[i]}" for i in _near(solid, others, index=True)]
                        + ([f"printed with|{tag(mate)}"] if mate is not None else [])), key)
        if res.exists() and meta.exists():
            m = json.loads(meta.read_text())
            got_ = import_brep(str(res))
            if "closed" not in m:                    # rounded before the closed-mesh test (2026-10-27): tested once
                m["closed"] = not _open_mesh(got_) or _open_mesh(solid)
                meta.write_text(json.dumps(m))
            if m["closed"]:
                results[name] = (got_, m["done"], m["left"], m["radii"])
                (CACHE / f"{base}.last").write_text(key)
                continue
            log(f"rounding {name}: its cached rounding does not mesh closed; rounded again")
            res.unlink()
            meta.unlink()
        got = _reuse(base, key, solid, near + [others[i] for i in ox], up)
        if got is not None:                          # only its neighbours changed, and they change nothing
            results[name] = (got[0], got[1]["done"], got[1]["left"], got[1]["radii"])
            (CACHE / f"{base}.last").write_text(key)
            log(f"rounding {name}: kept (only the parts near it changed, and none of them meets its fillets)")
            continue
        if key in same:                             # an identical part (the left middle and rear calves) is already
            same[key].append(name)                  # queued: share its result, never two workers in one folder
            continue
        same[key] = [name]
        state = CACHE / f"{key}.work"
        state.mkdir(exist_ok=True)
        export_brep(solid, str(state / "in.brep"))
        np.savez(state / "bought.npz", n=len(near), **{f"v{k}": m.vertices for k, m in enumerate(near)},
                 **{f"f{k}": m.faces for k, m in enumerate(near)})
        oth = [others[i] for i in ox]
        np.savez(state / "others.npz", n=len(oth), **{f"v{k}": m.vertices for k, m in enumerate(oth)},
                 **{f"f{k}": m.faces for k, m in enumerate(oth)})
        whole = (lambda s_, m_=mate: s_ if m_ is None else s_.fuse(m_))   # the part as printed (with its other colour)
        floor = min(wall, _thin_spots(whole(solid), wall)[0] - 0.02)   # the unrounded part's thinnest, if under 0.8
        if not (state / "params.json").exists():
            (state / "params.json").write_text(json.dumps({"up": up, "r": r, "r_min": r_min, "budget": budget,
                                                           "skip": []}))
        pending.append({"name": name, "key": key, "base": base, "solid": solid, "near": near, "up": up, "r": r, "state": state,
                        "res": res, "meta": meta, "floor": floor, "spent": 0.0, "restarts": 0, "rollbacks": 0,
                        "whole": whole, "holes": _round_holes(solid, (np.full(3, -1e9), np.full(3, 1e9)))})

    def finish(job):
        state = job["state"]
        if (state / "done.json").exists():
            m = json.loads((state / "done.json").read_text())
        else:                                           # stopped at its time or after its crashes: what it got done
            m = {"done": json.loads((state / "params.json").read_text()).get("done", 0),
                 "left": len(unrounded(import_brep(str(state / "current.brep")), job["near"], job["up"]))
                 if (state / "current.brep").exists() else -1, "radii": json.loads((state / "params.json").read_text()).get("radii", [])}
        out = import_brep(str(state / "current.brep")) if (state / "current.brep").exists() else job["solid"]
        wl = state / "worker.log"
        if wl.exists() and "Traceback" in wl.read_text():           # this code's bug, not the part's: never cached
            log(f"rounding {job['name']}: the worker failed, see {wl}")
        else:
            export_brep(out, str(job["res"]))
            m["closed"] = not _open_mesh(out) or _open_mesh(job["solid"])
            job["meta"].write_text(json.dumps(m))
            (CACHE / f"{job['base']}.last").write_text(job["key"])
        for nm in same[job["key"]]:
            results[nm] = (out, m["done"], m["left"], m["radii"])
        log(f"rounded {job['name']}: {m['done']} of {m['done'] + max(m['left'], 0)} edges ({job['spent']:.0f} s)")

    running = {}
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            prm = json.loads((job["state"] / "params.json").read_text())
            prm["deadline_s"] = max(5.0, cap - job["spent"])
            (job["state"] / "params.json").write_text(json.dumps(prm))
            with open(job["state"] / "worker.log", "a") as wl:     # a worker's own error, for whoever looks
                pr = subprocess.Popen([PY, str(Path(__file__).resolve()), "--worker", str(job["state"])],
                                      stdout=subprocess.DEVNULL, stderr=wl)
            running[pr] = (job, time.time())
        time.sleep(0.3)
        for pr, (job, t0) in list(running.items()):
            hung = pr.poll() is None and time.time() - t0 > cap - job["spent"] + HANG_S
            if pr.poll() is None and not hung:
                continue
            if hung:                                    # one fillet that never returns: keep what it got done
                pr.kill()
                pr.wait()
            del running[pr]
            job["spent"] += time.time() - t0
            state = job["state"]
            if not (state / "done.json").exists():
                job["restarts"] += 1
                if not (hung or job["restarts"] > restarts or job["spent"] >= cap):      # crashes share its time
                    prm = json.loads((state / "params.json").read_text())   # it crashed: never try that edge again,
                    att = state / "attempt.json"                            # or that group (its edges may work alone)
                    if att.exists():
                        mids = json.loads(att.read_text())["mids"]
                        if len(mids) == 1:
                            prm["skip"] = prm.get("skip", []) + mids
                        else:
                            prm["bad_groups"] = prm.get("bad_groups", []) + [mids]
                    (state / "params.json").write_text(json.dumps(prm))
                    pending.append(job)
                    continue
            if (state / "current.brep").exists() and job["rollbacks"] < rollbacks:
                k_bad = _first_bad(job, state)          # however it ended: the first fillet that thinned a wall below
                if k_bad is not None:                   # the printer's lines or made a round hole, undone and banned
                    job["rollbacks"] += 1
                    _roll_back(state, k_bad)
                    job["spent"] = min(job["spent"], cap * 0.5)   # what is left of its time, and at least half
                    job["restarts"] = 0
                    pending.append(job)
                    continue
            elif (state / "current.brep").exists() and _first_bad(job, state, quick=True) is not None:
                (state / "current.brep").unlink()       # still bad after its roll-backs: the part stays as drawn
                (state / "done.json").write_text(json.dumps({  # (printable); the edges check reports its sharp edges
                    "done": 0, "left": len(unrounded(job["solid"], job["near"], job["up"])), "radii": [], "bad": True}))
            finish(job)
    return results


def round_part_safe(solid, bought, up, r=0.8, tags=None, **kw):
    """One part: (the rounded solid, edges rounded, edges left sharp, the radii used)."""
    tags = tags or [f"{len(m.vertices)}|{np.round(m.bounds, 3).tolist()}" for m in bought]
    return round_parts({"part": (solid, bought, up, r, tags)}, workers=1, **kw)["part"]


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--worker":
    sys.path.insert(0, str(HERE.parents[2]))
    _worker(Path(sys.argv[2]))
