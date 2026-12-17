"""Caches that make the second run of the checks cheap, and never wrong.

Two kinds, both under the design's out*/checks/cache/ (generated, never committed; delete the folder to start afresh):

1. The build (cache/build/). checks.run builds a design by importing its checks_config and calling inputs(): the
   design's whole CAD, 25 s for the crab Mini and 8-15 minutes for Mico. The DesignInputs it returns is pickled, with
   a manifest of everything the build depended on, and loaded instead while none of it changed:
   - every Python module loaded at the end of the build that is not part of Python or an installed package (the
     design's own modules, the checks package, anything else in the repository), by content;
   - every file the build opened for reading through Python (summary.json, a design's own build cache, ...), and the
     vendor models it says it loaded (DesignInputs.models_loaded: a STEP file read by OpenCascade's own C++ reader is
     invisible to Python), by content;
   - every file in the design's folder that git does not ignore (a model or table read some other way), by content;
   - the versions of Python and of the packages the checks depend on (OCP, build123d, numpy, trimesh, ...);
   - the environment variables the design names by prefix (load_build's env_prefixes, e.g. "CRAB_" for the HD-1910
     crabs, whose CRAB_ROUND=0 leaves the edges unrounded): a build made under other values is not loaded.
   A design's own build may store itself here (load_build with rebuild=True after it has run, as crab-hd1910-hang's
   does), so checks.run and tools.export_parts load it instead of building the CAD again.
   A file's content hash is kept with its size and modification time, so an unchanged file is not read again.
   DesignInputs.transforms (a function of the design's) is stored as a LinkChain: the same transforms rebuilt from the
   links, used only after it has reproduced the design's own at the standing pose and at random poses; a design whose
   transforms are not its link chain is not cached (the report says why). CHECKS_REBUILD=1 or --rebuild builds afresh.

2. Results (cache/results/<kind>/). A check whose answer depends on one part (geometry, edges, printability, holes,
   the part's picture, its meshes and wall rays), on one link (fasteners, fits, interference, the MJCF body) or on the
   whole robot (motion) is stored under a key made of:
   - the content hash of every part it looks at: OpenCascade's binary B-rep of the shape (BinTools, without meshes);
   - the source of the checker's module and of every module of this package it imports, transitively (any edit to the
     checker or to common.py re-runs it);
   - every other input it is given (printer profile, permitted sharp edges, hole reasons, bore tools, fasteners, ...),
     by value;
   - the package versions above.
   A key that matches gives back the stored findings; a part's findings carry the part's current name and link, so
   two parts with the same shape in the same circumstances share an entry. Writes are atomic (a whole file renamed into
   place), so parallel runs and parallel workers can share a cache.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

VERSION = "checks-cache-1"          # bump when what the caches hold changes shape
PACKAGE = Path(__file__).resolve().parent
PACKAGES = ("cadquery-ocp-novtk", "cadquery-ocp", "build123d", "bd_warehouse", "numpy", "scipy", "trimesh",
            "python-fcl", "rtree", "mujoco", "matplotlib")


# ------------------------------------------------------------------ hashing
@functools.lru_cache(maxsize=None)
def env_salt() -> str:
    """Python's version and the versions of the packages the checks compute with."""
    import importlib.metadata as md

    out = [VERSION, sys.version]
    for p in PACKAGES:
        try:
            out.append(f"{p}={md.version(p)}")
        except md.PackageNotFoundError:
            pass
    return "|".join(out)


_SHAPES: dict[int, tuple[object, str]] = {}


def shape_hash(shape) -> str:
    """Content hash of a shape's B-rep: geometry, topology, tolerances, locations and orientations, as OpenCascade
    writes them (BinTools), without meshes, and with the flags meshing or checking a shape sets (Checked, Modified)
    cleared on a copy first: a shape meshed in place hashes as it did before."""
    w = getattr(shape, "wrapped", shape)
    hit = _SHAPES.get(id(w))
    if hit is not None and hit[0] is w:
        return hit[1]
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.TopoDS import TopoDS_Iterator

    c = BRepBuilderAPI_Copy(w, False, False).Shape()     # the same geometry and locations, its own topology
    todo, seen = [c], set()
    while todo:
        s = todo.pop()
        if s.__hash__() in seen:
            continue
        seen.add(s.__hash__())
        s.Checked(False)
        s.Modified(False)
        it = TopoDS_Iterator(s, False, False)
        while it.More():
            todo.append(it.Value())
            it.Next()
    raw = _raw(c)
    h = hashlib.sha1(raw).hexdigest()
    _SHAPES[id(w)] = (w, h)                     # the shape is kept, so its id is not reused for another while cached
    _SIZES[h] = len(raw)
    return h


_SIZES: dict[str, int] = {}


def shape_size(shape) -> int:
    """How big a shape's B-rep is (bytes), a measure of how long meshing it takes."""
    return _SIZES.get(shape_hash(shape), 0)


def _feed(h, x) -> None:
    """Feed a value into a hash, the same way on every run: no ids, no set or dict ordering."""
    if x is None or isinstance(x, (bool, int, str)):
        h.update(f"{type(x).__name__}:{x!r};".encode())
    elif isinstance(x, float):
        h.update(f"f:{x!r};".encode())
    elif isinstance(x, bytes):
        h.update(b"b:" + hashlib.sha1(x).digest())
    elif isinstance(x, np.generic):
        _feed(h, x.item())
    elif isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        h.update(f"a:{a.dtype.str}{a.shape};".encode())
        h.update(hashlib.sha1(a.tobytes()).digest())
    elif isinstance(x, (list, tuple)):
        h.update(f"{type(x).__name__}[{len(x)}:".encode())
        for v in x:
            _feed(h, v)
        h.update(b"]")
    elif isinstance(x, dict):
        items = sorted((digest(k), v) for k, v in x.items())
        h.update(f"d[{len(items)}:".encode())
        for k, v in items:
            h.update(k.encode())
            _feed(h, v)
        h.update(b"]")
    elif isinstance(x, (set, frozenset)):
        h.update(f"s[{len(x)}:".encode() + "".join(sorted(digest(v) for v in x)).encode() + b"]")
    elif isinstance(x, Path):
        _feed(h, str(x))
    elif hasattr(x, "wrapped") or type(x).__name__.startswith("TopoDS_"):
        if _COLLECT is not None:                        # verifying a pickled build: the shapes are compared apart
            _COLLECT.append(x)
            h.update(f"shape#{len(_COLLECT)};".encode())
        else:
            h.update(f"shape:{shape_hash(x)};".encode())
    elif type(x).__name__ == "Trimesh":
        h.update(b"mesh:")
        _feed(h, np.asarray(x.vertices))
        _feed(h, np.asarray(x.faces))
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        h.update(f"dc:{type(x).__module__}.{type(x).__qualname__}(".encode())
        for f in dataclasses.fields(x):
            h.update(f.name.encode() + b"=")
            _feed(h, getattr(x, f.name))
        h.update(b")")
    else:
        raise TypeError(f"cannot hash a {type(x).__name__} for a cache key")


def digest(*xs) -> str:
    h = hashlib.sha1()
    for x in xs:
        _feed(h, x)
    return h.hexdigest()


_COLLECT: list | None = None


def _raw(w) -> bytes:
    from OCP.BinTools import BinTools, BinTools_FormatVersion

    bio = io.BytesIO()
    BinTools.Write_s(w, bio, False, False, BinTools_FormatVersion.BinTools_FormatVersion_CURRENT)
    return bio.getvalue()


def same_shape(a, b, tol: float = 1e-9) -> bool:
    """Is b the shape a, read back from its B-rep? OpenCascade writes a location's matrix exactly but reads it back
    through gp_Trsf.SetValues, which divides it by its own scale and so moves it by a unit in the last place; so: the
    same class, the same B-rep under the top location and that location to 1e-12, or else (locations inside, as in a
    maker's assembly) the same topology, volume (to `tol`, relative) and box (to 1e-6 mm)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location

    if type(a) is not type(b):
        return False
    wa, wb = getattr(a, "wrapped", a), getattr(b, "wrapped", b)
    if wa is None or wb is None:
        return wa is None and wb is None
    ta, tb = wa.Location().Transformation(), wb.Location().Transformation()
    if max(abs(ta.Value(i, j) - tb.Value(i, j)) for i in (1, 2, 3) for j in (1, 2, 3, 4)) > 1e-12:
        return False
    if _raw(wa.Located(TopLoc_Location())) == _raw(wb.Located(TopLoc_Location())):
        return True

    def counts(w):                                      # distinct solids, faces, edges and vertices
        out = []
        for kind in (TopAbs_SOLID, TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX):
            seen, ex = set(), TopExp_Explorer(w, kind)
            while ex.More():
                seen.add(ex.Current().__hash__())
                ex.Next()
            out.append(len(seen))
        return out

    def volume(w):
        g = GProp_GProps()
        BRepGProp.VolumeProperties_s(w, g)
        return g.Mass()

    def box(w):
        bb = Bnd_Box()
        BRepBndLib.Add_s(w, bb, False)
        lo, hi = bb.CornerMin(), bb.CornerMax()
        return np.array([lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()])

    va, vb = volume(wa), volume(wb)
    return counts(wa) == counts(wb) and abs(va - vb) <= tol * max(abs(va), 1.0) \
        and float(np.abs(box(wa) - box(wb)).max()) <= 1e-6


def _verify(d, e) -> tuple[bool | None, str]:
    """Is e (a DesignInputs read back from its pickle) the build d? (None: it holds a value that cannot be hashed.)"""
    global _COLLECT
    try:
        _COLLECT = []
        da, sa = digest(dataclasses.replace(d, transforms=None)), _COLLECT
        _COLLECT = []
        db, sb = digest(dataclasses.replace(e, transforms=None)), _COLLECT
    except TypeError as x:
        return None, str(x)
    finally:
        _COLLECT = None
    if da != db or len(sa) != len(sb):
        return False, "a value other than a shape differs"
    bad = sum(not same_shape(a, b) for a, b in zip(sa, sb))
    return (True, f"{len(sa)} shapes the same") if not bad else (False, f"{bad} of {len(sa)} shapes differ")


def _imports(path: Path) -> set[str]:
    """The modules of this package a module of it imports (anywhere in it, functions included)."""
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1:                         # from .x import y / from . import x, y
                out |= {node.module} if node.module else {a.name for a in node.names}
            elif node.module and node.module.split(".")[0] == "checks":
                parts = node.module.split(".")
                out |= {parts[1]} if len(parts) > 1 else {a.name for a in node.names}
        elif isinstance(node, ast.Import):
            out |= {a.name.split(".")[1] for a in node.names if a.name.startswith("checks.")}
    return {m.split(".")[0] for m in out if (PACKAGE / f"{m.split('.')[0]}.py").exists()}


_SOURCES: dict[str, str] = {}


def source_hash(module: str) -> str:
    """Hash of a checks module's source and of every module of the package it imports, transitively."""
    name = module.rsplit(".", 1)[-1]
    if name in _SOURCES:
        return _SOURCES[name]
    seen, todo = set(), [name]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        todo += sorted(_imports(PACKAGE / f"{m}.py") - seen)
    h = hashlib.sha1()
    for m in sorted(seen):
        h.update(m.encode() + b"\0" + (PACKAGE / f"{m}.py").read_bytes())
    _SOURCES[name] = h.hexdigest()
    return _SOURCES[name]


# ------------------------------------------------------------------ the result store
class Store:
    """Pickled results on disk, by kind and key. A Store without a folder remembers nothing (every get misses)."""

    def __init__(self, folder: Path | None):
        self.folder = Path(folder) if folder else None
        self.stats: dict[str, list[int]] = {}             # kind -> [hits, misses]
        self.salt = env_salt()

    def key(self, kind: str, module: str, *inputs) -> str:
        return digest(kind, self.salt, source_hash(module) if module else "", *inputs)

    def _path(self, kind: str, key: str) -> Path:
        return self.folder / "results" / kind / key[:2] / f"{key}.pkl"

    def get(self, kind: str, key: str):
        """The stored value, or None."""
        s = self.stats.setdefault(kind, [0, 0])
        if self.folder is not None:
            p = self._path(kind, key)
            try:
                with open(p, "rb") as f:
                    value = pickle.load(f)
                s[0] += 1
                try:
                    os.utime(p)                             # used: kept by prune()
                except OSError:
                    pass
                return value
            except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError):
                pass
        s[1] += 1
        return None

    def has(self, kind: str, key: str) -> bool:
        return self.folder is not None and self._path(kind, key).exists()

    def put(self, kind: str, key: str, value) -> None:
        if self.folder is None:
            return
        _atomic_write(self._path(kind, key), dumps(value))

    def report(self) -> dict:
        return {k: {"hits": h, "misses": m} for k, (h, m) in sorted(self.stats.items())}

    def prune(self, days: float = 14.0) -> int:
        """Remove results not used for `days`: the cache otherwise keeps every part's every past version."""
        if self.folder is None or not (self.folder / "results").exists():
            return 0
        cut, n = time.time() - days * 86400, 0
        for p in (self.folder / "results").glob("*/*/*.pkl"):
            try:
                if p.stat().st_mtime < cut:
                    p.unlink()
                    n += 1
            except OSError:
                pass
        return n


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ------------------------------------------------------------------ pickling OpenCascade's small objects exactly
def _trsf_values(t) -> tuple:
    return tuple(t.Value(i, j) for i in (1, 2, 3) for j in (1, 2, 3, 4))


def _make_trsf(values):
    from OCP.gp import gp_Trsf

    t = gp_Trsf()
    t.SetValues(*values)
    return t


def _make_location(values):
    from OCP.TopLoc import TopLoc_Location

    return TopLoc_Location() if values is None else TopLoc_Location(_make_trsf(values))


def _make_rgba(r, g, b, a):
    from OCP.Quantity import Quantity_ColorRGBA

    return Quantity_ColorRGBA(r, g, b, a)


def _make_rgb(r, g, b):
    from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor

    return Quantity_Color(r, g, b, Quantity_TypeOfColor.Quantity_TOC_RGB)


def _make_xyz(cls, x, y, z):
    import OCP.gp

    return getattr(OCP.gp, cls)(x, y, z)


def _reducers() -> dict:
    """Exact reductions for the OpenCascade values a design's shapes carry besides their B-rep (build123d pickles a
    location in single precision, and a colour not at all)."""
    import copyreg

    from OCP.gp import gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    from OCP.Quantity import Quantity_Color, Quantity_ColorRGBA
    from OCP.TopLoc import TopLoc_Location

    def rgb(c):
        return c.Red(), c.Green(), c.Blue()

    def xyz(p):
        return _make_xyz, (type(p).__name__, p.X(), p.Y(), p.Z())

    return {**copyreg.dispatch_table,
            TopLoc_Location: lambda loc: (_make_location, (None if loc.IsIdentity() else _trsf_values(loc.Transformation()),)),
            gp_Trsf: lambda t: (_make_trsf, (_trsf_values(t),)),
            Quantity_ColorRGBA: lambda c: (_make_rgba, (*rgb(c.GetRGB()), c.Alpha())),
            Quantity_Color: lambda c: (_make_rgb, rgb(c)),
            gp_Pnt: xyz, gp_Vec: xyz, gp_Dir: xyz}


_BASE_ATTRS = {"_NodeMixin__children", "_NodeMixin__parent", "_color", "_history", "_material", "_wrapped",
               "for_construction", "joints", "label", "topo_path", "_parent"}


def _make_shape(cls, data, label, rgba, extras=None, h=None):
    """A build123d shape from its B-rep (BinTools), of its own class, with its label, colour and plain attributes (a
    Box's sizes): the state build123d gives a shape it casts from that B-rep, under the shape's own class. h: the
    shape_hash the sender knew it by, kept for it (a worker process then files meshes and results under the same keys
    as the process that sent it the shape, though OpenCascade reads a rotated location back a unit in the last place
    away)."""
    from build123d import Color, Shape
    from build123d.persistence import deserialize_shape

    w = deserialize_shape(data)
    s = Shape.cast(w)
    if type(s) is not cls:
        t = cls.__new__(cls)
        t.__dict__.update(vars(s))
        s = t
    s.__dict__.update(extras or {})
    if label:
        s.label = label
    if rgba is not None:
        s.color = Color(*rgba)
    if h is not None:
        _SHAPES[id(s.wrapped)] = (s.wrapped, h)
    return s


_REGISTERED = False


def _reduce_shape(obj):
    from build123d.persistence import serialize_shape

    if obj.wrapped is None:
        return type(obj), ()
    c = getattr(obj, "color", None)
    rgba = tuple(float(v) for v in c) if c is not None else None
    extras = {}
    for k, v in vars(obj).items():                      # a subclass's own plain values (a Box's length, its mode)
        if k not in _BASE_ATTRS:
            try:
                pickle.dumps(v)
                extras[k] = v
            except Exception:
                pass
    known = _SHAPES.get(id(obj.wrapped))
    h = known[1] if known is not None and known[0] is obj.wrapped and _SEND_HASHES else None
    return _make_shape, (type(obj), serialize_shape(obj.wrapped), getattr(obj, "label", "") or "", rgba, extras, h)


_SEND_HASHES = False                # pickles to worker processes carry each shape's known hash (see _make_shape)


class sending:
    """with cache.sending(): pickles made inside carry the shapes' known hashes (for worker processes, not for disk)."""

    def __enter__(self):
        global _SEND_HASHES
        self.was, _SEND_HASHES = _SEND_HASHES, True

    def __exit__(self, *exc):
        global _SEND_HASHES
        _SEND_HASHES = self.was


def register() -> None:
    """Make build123d's shapes picklable, as their B-rep (exact), label and colour: build123d 0.13 cannot pickle a
    shape a boolean made (its build history) or a coloured one, and what else it hangs on a shape (history, joints,
    parents) is not the checks'. Also OpenCascade's small values, exactly (build123d pickles a location in single
    precision). For this process's pickles: the build cache, the result cache and the worker processes' arguments."""
    import copyreg

    import build123d
    from build123d import Shape

    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    todo, seen = [Shape], set()
    while todo:
        cls = todo.pop()
        if cls in seen:
            continue
        seen.add(cls)
        copyreg.pickle(cls, _reduce_shape)
        todo += cls.__subclasses__()
    for cls, red in _reducers().items():
        if getattr(cls, "__module__", "").startswith("OCP"):
            copyreg.pickle(cls, red)
    del build123d


def dumps(obj) -> bytes:
    """pickle.dumps, exactly for OpenCascade's values and build123d's shapes (see register())."""
    register()
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


# ------------------------------------------------------------------ the build
@dataclasses.dataclass
class LinkChain:
    """DesignInputs.transforms rebuilt from the links (picklable): the root placed where the design places it, each
    other link at its parent's transform times its joint's (rotation about the axis by the joint angle, then the
    origin), as every design's own transforms() does. Used only once it has reproduced the design's own."""
    order: list
    joints: dict                                    # link -> (parent, joint, origin mm, axis)
    root: np.ndarray                                # 4x4, the root link's transform

    @classmethod
    def of(cls, d) -> "LinkChain":
        return cls(list(d.order), {n: (d.links[n].parent, d.links[n].joint, tuple(map(float, d.links[n].origin)),
                                       tuple(map(float, d.links[n].axis))) for n in d.order if d.links[n].parent},
                   np.asarray(d.transforms(d.home)[d.order[0]], float))

    def __call__(self, pose: dict) -> dict:
        import trimesh

        T = {self.order[0]: self.root.copy()}
        for n in self.order[1:]:
            parent, joint, origin, axis = self.joints[n]
            A = trimesh.transformations.rotation_matrix(pose.get(joint, 0.0), axis)
            A[:3, 3] = origin
            T[n] = T[parent] @ A
        return T


def _chain_of(d) -> tuple[LinkChain | None, str]:
    """A LinkChain for d, checked against d.transforms at the standing pose and 8 random poses (1e-6 mm), or why not."""
    try:
        chain = LinkChain.of(d)
        rng = np.random.default_rng(0)
        poses = [d.home, {}] + [{j: float(rng.uniform(*r)) for j, r in d.declared.items()} for _ in range(8)]
        for q in poses:
            mine, theirs = chain(q), d.transforms(q)
            for n in d.order:
                if np.abs(np.asarray(theirs[n], float) - mine[n]).max() > 1e-6:
                    return None, f"transforms() is not the link chain (link {n} at pose {q})"
        return chain, ""
    except Exception as e:
        return None, f"transforms() could not be checked against the link chain ({e!r})"


_READS: list | None = None                         # files opened for reading while a build is being recorded


def _audit(event: str, args) -> None:
    if _READS is None or event != "open":
        return
    path, mode, flags = (tuple(args) + (None, None, None))[:3]
    if isinstance(path, int):
        return
    if mode is None:                                # os.open: read only unless written to
        if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR):
            return
    elif any(c in str(mode) for c in "wax+"):
        return
    try:
        _READS.append(os.fsdecode(path))
    except TypeError:
        pass


_HOOKED = False


def _system_dirs() -> list[str]:
    import site
    import sysconfig

    dirs = {sys.prefix, sys.base_prefix, sys.exec_prefix, sysconfig.get_paths()["stdlib"],
            sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}
    try:
        dirs |= set(site.getsitepackages())
    except AttributeError:
        pass
    return sorted({os.path.realpath(p) + os.sep for p in dirs if p})


def _ours(path: str, system: list[str]) -> bool:
    """A file that is the user's (the repository's), not Python's or an installed package's."""
    p = os.path.realpath(path)
    return os.path.isfile(p) and not any(p.startswith(s) for s in system)


class Files:
    """Content hashes of files, remembered with their size and modification time (a stat is enough to reuse one)."""

    def __init__(self, memo: Path | None):
        self.memo_path = memo
        self.memo: dict = {}
        if memo is not None and memo.exists():
            try:
                self.memo = json.loads(memo.read_text())
            except (OSError, ValueError):
                self.memo = {}

    def sig(self, path: str) -> str:
        """sha1 of the file's content, or "missing"."""
        try:
            st = os.stat(path)
        except OSError:
            return "missing"
        stamp = [st.st_size, st.st_mtime_ns]
        m = self.memo.get(path)
        if m and m[:2] == stamp:
            return m[2]
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        self.memo[path] = [*stamp, h.hexdigest()]
        return h.hexdigest()

    def save(self) -> None:
        if self.memo_path is not None:
            try:
                _atomic_write(self.memo_path, json.dumps(self.memo).encode())
            except OSError:
                pass


def design_files(design_dir: Path) -> list[str]:
    """Every file of a design's folder that git does not ignore (its sources, tables and models), or, outside git,
    every file but generated outputs (out*/), caches and hidden folders."""
    try:
        r = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z", "."], cwd=design_dir,
                           capture_output=True, timeout=60, check=True)
        names = [n for n in r.stdout.decode().split("\0") if n]
        return sorted(str((design_dir / n).resolve()) for n in names if (design_dir / n).is_file())
    except (OSError, subprocess.SubprocessError):
        out = []
        for root, dirs, files in os.walk(design_dir):
            dirs[:] = [x for x in dirs if not (x.startswith((".", "out")) or x == "__pycache__")]
            out += [str(Path(root, f).resolve()) for f in files if not f.endswith(".pyc")]
        return sorted(out)


def _fingerprint(design_dir: Path, recorded: list[str], files: Files) -> dict:
    """path -> content hash of what a build depends on: the checks package, the design's folder, and the files the
    build was seen to read (recorded at its last build)."""
    paths = set(design_files(design_dir)) | {str(p) for p in PACKAGE.glob("*.py")} | set(recorded)
    return {p: files.sig(p) for p in sorted(paths)}


def _manifests(design_dir: Path) -> list[Path]:
    return sorted(design_dir.glob("out*/**/cache/build/manifest.json"))


def _env(prefixes, ignore=()) -> dict:
    """The environment variables whose names start with one of the prefixes, but those in ignore, by name."""
    prefixes = tuple(prefixes)
    return {k: v for k, v in sorted(os.environ.items()) if prefixes and k.startswith(prefixes) and k not in ignore}


def load_build(design_dir: Path, build, rebuild: bool = False, log=print, env_prefixes=(),
               env_ignore=()) -> tuple[object, dict]:
    """(DesignInputs, what happened): from the build cache when nothing the last build depended on has changed,
    else from build() (which imports the design and calls inputs()), recorded and stored for the next run.
    env_prefixes: the environment variables that shape the build (stored with it; a stored build is loaded only
    under the same values of those its manifest names); env_ignore: those of them that do not (a worker count)."""
    global _READS, _HOOKED
    design_dir = Path(design_dir).resolve()
    salt = env_salt()
    rebuild = rebuild or bool(os.environ.get("CHECKS_REBUILD"))
    info = {"cached": False}
    for man in ([] if rebuild else _manifests(design_dir)):
        t = time.perf_counter()
        try:
            m = json.loads(man.read_text())
            files = Files(man.parent / "files.json")
            if m.get("salt") != salt:
                info["why_rebuilt"] = "a package or the cache's version changed"
                continue
            now_env = _env(m.get("env_prefixes", ()), m.get("env_ignore", ()))
            if now_env != m.get("env", {}):
                info["why_rebuilt"] = f"the environment differs: {now_env} now, {m.get('env', {})} when it was built"
                continue
            now = _fingerprint(design_dir, m["recorded"], files)
            if now != m["files"]:
                changed = sorted(set(now.items()) ^ set(m["files"].items()))
                info["why_rebuilt"] = f"{len({p for p, _ in changed})} files changed, e.g. {changed[0][0]}"
                continue
            with open(man.parent / m["pickle"], "rb") as f:
                d = pickle.load(f)
            files.save()
            info.update(cached=True, file=str(man.parent / m["pickle"]), checked_files=len(now),
                        s=round(time.perf_counter() - t, 1))
            log(f"build: loaded from the build cache ({len(now)} files unchanged) in {info['s']:.1f} s")
            return d, info
        except Exception as e:                                  # an unreadable cache is rebuilt, never trusted
            info["why_rebuilt"] = f"the build cache could not be read ({e!r})"
    if rebuild:
        info["why_rebuilt"] = "asked for (--rebuild or CHECKS_REBUILD)"
    if not _HOOKED:
        sys.addaudithook(_audit)
        _HOOKED = True
    _READS = []
    try:
        d = build()
        reads = list(_READS)
    finally:
        _READS = None
    system = _system_dirs()
    recorded = {os.path.realpath(m.__file__) for m in list(sys.modules.values())
                if getattr(m, "__file__", None) and _ours(m.__file__, system)}
    recorded |= {os.path.realpath(p) for p in reads if _ours(p, system)}
    root = Path(getattr(d, "root", None) or design_dir)
    recorded |= {str((root / f).resolve()) for f in (getattr(d, "models_loaded", None) or ())}
    return _store_build(design_dir, d, sorted(recorded), salt, info, log, env_prefixes, env_ignore), info


def _store_build(design_dir: Path, d, recorded: list[str], salt: str, info: dict, log, env_prefixes=(), env_ignore=()):
    """Store a build in the build cache; returns what was stored, read back (so this run checks the very shapes a later
    run will load: OpenCascade reads a location back a unit in the last place away), or d when it is not stored."""
    out = Path(d.out_dir).resolve()
    folder = out / "cache" / "build"
    if not any(out.is_relative_to(p) for p in design_dir.glob("out*")):
        info["not_stored"] = f"the design's out_dir {out} is not in an out*/ folder of the design"
        return d
    chain, why = _chain_of(d)
    if chain is None:
        info["not_stored"] = why
        log(f"build: not cached: {why}")
        return d
    try:
        t = time.perf_counter()
        files = Files(folder / "files.json")
        fp = _fingerprint(design_dir, recorded, files)
        data = dumps(dataclasses.replace(d, transforms=chain))
        back = pickle.loads(data)
        # the stored build must be the build: read back, every value is the same, every part's B-rep included
        ok, why = _verify(d, back)
        info["verified"] = why
        if ok is False:
            info["not_stored"] = f"the pickled build differs from the build: {why}"
            log(f"build: not cached: {info['not_stored']}")
            return d
        name = f"{digest(fp)[:16]}.pkl"
        for old in folder.glob("*.pkl"):                      # one build per design is kept
            if old.name != name:
                old.unlink(missing_ok=True)
        _atomic_write(folder / name, data)
        files.save()
        _atomic_write(folder / "manifest.json", json.dumps({"salt": salt, "pickle": name, "recorded": recorded,
                                                            "files": fp, "env_prefixes": list(env_prefixes),
                                                            "env_ignore": list(env_ignore),
                                                            "env": _env(env_prefixes, env_ignore)}, indent=0).encode())
        info.update(stored=str(folder / name), mb=round(len(data) / 1e6, 1), files=len(fp),
                    store_s=round(time.perf_counter() - t, 1))
        log(f"build: stored in the build cache ({info['mb']} MB, {len(fp)} files watched)")
        return back
    except Exception as e:
        info["not_stored"] = f"could not be pickled, read back or compared ({e!r})"
        log(f"build: not cached: {info['not_stored']}")
        return d
