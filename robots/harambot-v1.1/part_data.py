"""Per-part data the exports need (export_parts.py, export_mujoco.py), computed in parallel and cached.

    d = part_data([shape, ...], tol)[k]
    d["pts"], d["tris"]   # mesh: float64 (n, 3) mm, int64 (m, 3) indices into pts
    d["bbox"]             # shape.optimalBoundingBox(False, False): exact, not from the mesh
    d["volume"]           # shape.Volume                                                  (with props=True)
    d["solids"]           # [(Volume, CenterOfMass, MatrixOfInertia)] of each of shape.Solids (with props=True)
    d["key"]              # the shape's cache key (its exact geometry), to cache what callers derive from it

The values are exactly what those calls give on the shape itself (the mesh: MeshPart.meshFromShape in occ.py, with
linear deflection `tol` and angular deflection `ang`: faces in order, a reversed face's first two corners swapped for
outward winding, points shared between faces and numbered as they first appear). What's faster:
  - the triangles are read once per face and the points merged and numbered with numpy, not per corner in Python;
  - each solid's mass properties are computed once (each Volume / CenterOfMass / MatrixOfInertia call integrates the
    solid again);
  - meshes and boxes are made in parallel processes (MICO_JOBS, default: all cores), biggest first. The mass
    properties are computed in this process: on a shape read back from its pickle (as the workers get it) they
    can differ in the last bits for some solids, and the exports must not change;
  - each part's data is cached on disk (.cache/part_data/) by its exact geometry, so an unchanged part comes back at
    once, and the two exports share it. The key hashes the shape's binary BREP (exact, and ~10x faster to write
    than the text BREP a pickle holds); only the shapes to compute are pickled, each object once;
  - a few shapes to compute are done here: a process pool costs ~1 s to start.
"""
import hashlib
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, ".cache", "part_data")
with open(__file__, "rb") as _f:
    _SOURCE = _f.read()  # (part of every key: a change here recomputes everything)
SERIAL_JOBS, SERIAL_BYTES = 4, 10_000_000  # up to this many shapes to compute, or this much BREP: no process pool


def triangles(shape, tol, ang=0.5):
    """(points, triangles) of a shape meshed with deflections tol (mm) and ang (rad): see the module docstring."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    import occ

    BRepMesh_IncrementalMesh(shape.wrapped, tol, False, ang, True)
    corners = []
    for f in occ._sub(shape.wrapped, TopAbs_FACE):
        face = TopoDS.Face_s(f.wrapped)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        if loc.IsIdentity():
            nodes = np.array([tri.Node(i).Coord() for i in range(1, tri.NbNodes() + 1)], dtype=np.float64)
        else:  # (OpenCascade's own transform, so the points match MeshPart's to the last bit)
            tr = loc.Transformation()
            nodes = np.array([tri.Node(i).Transformed(tr).Coord() for i in range(1, tri.NbNodes() + 1)],
                             dtype=np.float64)
        t = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], dtype=np.int64) - 1
        if face.Orientation() == TopAbs_REVERSED:
            t[:, [0, 1]] = t[:, [1, 0]]
        corners.append(nodes[t])
    if not corners:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    c = np.concatenate(corners).reshape(-1, 3)
    # Merge corners whose coordinates agree to 1e-9 mm (+ 0.0: -0.0 and 0.0 are one point), numbered by first
    # appearance; each point keeps the coordinates of its first corner.
    keys = np.round(c, 9) + 0.0
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return c[first[order]], rank[inverse.reshape(-1)].reshape(-1, 3)


def _key(shape, tol, ang):
    """Cache key of a shape's data: its exact geometry (binary BREP, location included), tol, ang and this file."""
    import io

    from OCP.BinTools import BinTools

    buf = io.BytesIO()
    BinTools.Write_s(shape.wrapped, buf)
    h = hashlib.sha256(buf.getvalue())
    h.update(repr((tol, ang)).encode())
    h.update(_SOURCE)
    return h.hexdigest()[:32]


def measure(shape, tol, ang=0.5):
    """Box and mesh of one shape (see the module docstring); the box first, from the exact geometry."""
    d = {"bbox": shape.optimalBoundingBox(False, False)}
    d["pts"], d["tris"] = triangles(shape, tol, ang)
    return d


def write_if_changed(path, data):
    """Write bytes to path, whole (through a tmp file), unless it already holds exactly them: an unchanged export
    leaves its files and their times alone, so Studio doesn't reload. True if it wrote."""
    try:
        with open(path, "rb") as f:
            if f.read() == data:
                return False
    except FileNotFoundError:
        pass
    tmp = path + ".%d.tmp" % os.getpid()
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return True


def mass_props(shape):
    """Volume and per-solid (Volume, CenterOfMass, MatrixOfInertia) of a shape, each computed once."""
    return {"volume": shape.Volume, "solids": [(s.Volume, s.CenterOfMass, s.MatrixOfInertia) for s in shape.Solids]}


def _store(path, d):
    os.makedirs(CACHE_DIR, exist_ok=True)
    data = pickle.dumps(d, protocol=pickle.HIGHEST_PROTOCOL)
    tmp = path + ".%d.tmp" % os.getpid()
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return pickle.loads(data)  # (what a later run gets back from the cache)


def _path(key):
    return os.path.join(CACHE_DIR, key + ".pkl")


def _load(key):
    """The cached data under key, or None."""
    try:
        with open(_path(key), "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None


def _cached(job):
    """The data of one pickled shape, from the cache or computed (on the shape read back from its pickle) and stored."""
    key, blob, tol, ang = job
    d = _load(key)
    return d if d is not None else _store(_path(key), measure(pickle.loads(blob), tol, ang))


def part_data(shapes, tol, ang=0.5, props=False, jobs=None):
    """The data of each shape, in order: cached ones loaded, the others computed (meshes and boxes in parallel
    processes; with props, the mass properties too, in this process)."""
    import kernel

    if kernel.NAME != "occ":  # FreeCAD's kernel (checks/compare_kernels.py): its own mesher, one by one, no cache
        out = []
        for s in shapes:
            m = kernel.MeshPart.meshFromShape(Shape=s, LinearDeflection=tol, AngularDeflection=ang)
            pts, tris = m.Topology
            d = {"bbox": s.optimalBoundingBox(False, False), "key": None,
                 "pts": np.array([(q.x, q.y, q.z) for q in pts], dtype=np.float64).reshape(-1, 3),
                 "tris": np.array(tris, dtype=np.int64).reshape(-1, 3)}
            out.append(dict(d, **mass_props(s)) if props else d)
        return out
    memo = {}  # id(shape) -> key (the same object often comes several times)
    keys = [memo[id(s)] if id(s) in memo else memo.setdefault(id(s), _key(s, tol, ang)) for s in shapes]
    out, loaded, todo = [None] * len(shapes), {}, {}  # todo: key -> indices with that geometry
    for k, key in enumerate(keys):
        if key not in loaded and key not in todo:
            loaded[key] = _load(key)
        if loaded.get(key) is not None:
            out[k] = loaded[key]
        else:
            todo.setdefault(key, []).append(k)
    blobs = {key: pickle.dumps(shapes[ks[0]], protocol=pickle.HIGHEST_PROTOCOL) for key, ks in todo.items()}
    n = int(jobs or os.environ.get("MICO_JOBS", os.cpu_count() or 1))
    if todo and (n <= 1 or len(todo) <= SERIAL_JOBS or sum(map(len, blobs.values())) <= SERIAL_BYTES):
        done = {key: _cached((key, blobs[key], tol, ang)) for key in todo}
    elif todo:
        import concurrent.futures as cf
        import multiprocessing

        done = {}
        with cf.ProcessPoolExecutor(min(n, len(todo)), mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = {ex.submit(_cached, (key, blobs[key], tol, ang)): key
                    for key in sorted(todo, key=lambda key: len(blobs[key]), reverse=True)}  # biggest first
            for fu in cf.as_completed(futs):
                done[futs[fu]] = fu.result()
    for key, ks in todo.items():
        for k in ks:
            out[k] = done[key]
    if props:
        added = {}
        for k, (s, key) in enumerate(zip(shapes, keys)):
            if "solids" not in out[k]:
                if key not in added:
                    added[key] = _store(_path(key), dict(out[k], **mass_props(s)))
                out[k] = added[key]
    out = [dict(d, key=key) for d, key in zip(out, keys)]
    print("PART DATA %d shapes: %d from cache, %d computed" % (len(shapes), len(shapes) - sum(map(len, todo.values())),
                                                                len(todo)))
    return out
