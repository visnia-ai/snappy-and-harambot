"""What the crab's build asks OpenCascade and FCL again and again, asked once (2026-10-23; the repository's CLAUDE.md,
Performance: "Ask OpenCascade once"). A warm build spent ~96 s of ~200 in three calls, measured on its own lines:
FCL's bounding-volume trees rebuilt for every collision query of the range sweeps (41 s, 7,500 builds of ~500 meshes),
volume properties computed again for each of volume, centre and inertia (36 s), and exact bounding boxes (19 s).

- props(shape): volume, centre of mass and inertia from one BRepGProp call, kept by the shape's B-rep hash
  (checks.cache.shape_hash: geometry, topology and locations, without meshes) in memory and on disk
  (out/cad_cache/props.json), so an unchanged part costs a hash from one build to the next.
- memo(kind, shape, fn): any other value of a shape's geometry alone (the rounding cache's tags), kept the same way.
- reuse_bvh(): trimesh's CollisionManager builds FCL's tree for a mesh each time the mesh is added; from this call on,
  one tree per mesh object (the build's item meshes are kept for the whole run) is built once and shared.

Values are keyed by content, never by name, so nothing goes stale: a changed part has another hash. Writes are atomic
(a whole file renamed into place); two builds at once lose at most each other's new entries.
"""
from __future__ import annotations

import json
import os
import tempfile
import weakref
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "out" / "cad_cache"
_MEMO: dict[str, dict] = {}                # kind -> {shape hash: value}, as on disk
_NEW: set[str] = set()                     # kinds with entries not yet saved


def _load(kind):
    if kind not in _MEMO:
        try:
            _MEMO[kind] = json.loads((DIR / f"{kind}.json").read_text())
        except (OSError, ValueError):
            _MEMO[kind] = {}
    return _MEMO[kind]


def save():
    """Write the new entries (merged with what another build may have written meanwhile)."""
    DIR.mkdir(parents=True, exist_ok=True)
    for kind in sorted(_NEW):
        path = DIR / f"{kind}.json"
        try:
            disk = json.loads(path.read_text())
        except (OSError, ValueError):
            disk = {}
        disk.update(_MEMO[kind])
        fd, tmp = tempfile.mkstemp(dir=DIR, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(disk, f)
        os.replace(tmp, path)
    _NEW.clear()


def key(shape) -> str:
    from checks.cache import shape_hash
    return shape_hash(shape)


def memo(kind, shape, fn, extra=""):
    """fn(shape), a JSON value of the shape's geometry (and of `extra`, a string naming whatever else it depends on),
    kept by the shape's B-rep hash."""
    m, k = _load(kind), key(shape) + (f"|{extra}" if extra else "")
    if k not in m:
        m[k] = fn(shape)
        if not _NEW:
            import atexit
            atexit.register(save)                  # (once: the new entries are written when the process ends)
        _NEW.add(kind)
    return m[k]


def _props(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(getattr(shape, "wrapped", shape), g)
    c, M = g.CentreOfMass(), g.MatrixOfInertia()
    return [g.Mass(), [c.X(), c.Y(), c.Z()], [[M.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]]


def props(shape):
    """(volume mm3, centre of mass (3,) mm, inertia about the centre of mass (3, 3) mm5 at unit density): one
    BRepGProp call, as build123d's volume, center(CenterOf.MASS) and matrix_of_inertia each make."""
    v, c, M = memo("props", shape, _props)
    return v, np.array(c), np.array(M)


def volume(shape) -> float:
    return props(shape)[0]


_TREES: dict[int, tuple] = {}


def reuse_bvh():
    """From now on, trimesh's collision managers share one FCL object (tree or convex) per mesh, built once, instead of
    building it at every add_object (the range sweeps add the same item meshes thousands of times). A mesh is known by
    its object and its content (trimesh's hash of its arrays: a mesh changed in place gets a new tree); a manager that
    already holds the shared object under another name gets its own (trimesh names its objects by the object's id)."""
    import trimesh.collision as tc
    cm = tc.CollisionManager
    if getattr(cm._get_fcl_obj, "_shared", False):
        return
    build = cm._get_fcl_obj

    def shared(self, mesh):
        hit = _TREES.get(id(mesh))
        if hit is None or hit[0]() is not mesh or hit[1] != hash(mesh):
            hit = (weakref.ref(mesh), hash(mesh), build(self, mesh))
            _TREES[id(mesh)] = hit
        return build(self, mesh) if id(hit[2]) in self._names else hit[2]

    shared._shared = True
    cm._get_fcl_obj = shared


def triangles(shape, tol, ang, make):
    """make(shape, tol, ang)'s (vertices, triangles), kept on disk by the shape's B-rep hash, the tolerances and the
    tessellator (out/cad_cache/meshes/): an unchanged part is not meshed again (the MJCF's fine meshes and the link
    exports mesh every part each build). The arrays come back as make gave them."""
    import hashlib
    k = hashlib.sha256(f"{key(shape)}|{tol}|{ang}|{make.__module__}.{make.__qualname__}".encode()).hexdigest()[:32]
    path = DIR / "meshes" / f"{k}.npz"
    try:
        with np.load(path) as z:
            return z["v"], z["f"]
    except (OSError, ValueError, KeyError):
        pass
    out = make(shape, tol, ang)
    v, f = np.asarray(out[0]), np.asarray(out[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    with os.fdopen(fd, "wb") as fh:
        np.savez(fh, v=v, f=f)
    os.replace(tmp, path)
    return v, f


def _geometry(shape):
    """What a part measures: volume, centre of mass and inertia (props), and its counts of solids, faces, edges and
    vertices. The same for a part whose B-rep came out encoded differently (2026-10-23: the hub's capacitor and the
    UBEC get a new B-rep hash every build), different for any real change of shape or place."""
    v, c, M = props(shape)
    counts = [len(shape.solids()), len(shape.faces()), len(shape.edges()), len(shape.vertices())]
    return f"{v:.6g}|{np.round(c, 6).tolist()}|{np.round(M, 3).tolist()}|{counts}"


def parts_key(shapes, *extra) -> str:
    """A key for a file made from these shapes (what each measures: _geometry; their colours and labels) and the extra
    values: a file is written again when a part in it changed, not when a part's B-rep is only encoded anew."""
    import hashlib
    h = hashlib.sha256()
    for s in shapes:
        c = getattr(s, "color", None)
        rgba = None if c is None else tuple(round(float(x), 6) for x in c)       # (Color iterates as r, g, b, a)
        h.update(f"{memo('geometry', s, _geometry)}|{rgba}|{getattr(s, 'label', '')}\n".encode())
    h.update(repr(extra).encode())
    return h.hexdigest()[:32]


def fresh(path, k) -> bool:
    """Is the file at path the one made under key k (it exists and was written under that key)?"""
    return Path(path).exists() and _load("files").get(str(Path(path).name)) == k


def made(path, k):
    """Record that the file at path was written under key k."""
    m = _load("files")
    if m.get(str(Path(path).name)) != k:
        m[str(Path(path).name)] = k
        if not _NEW:
            import atexit
            atexit.register(save)
        _NEW.add("files")
