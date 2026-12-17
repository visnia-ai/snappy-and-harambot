"""Geometry kernels shared by the checkers: tessellation, ray casting, voxels, edge sharpness.

Needs the geometry kernel (../kernel.py: FreeCAD or OpenCascade) and numpy. All lengths in mm.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernel import Part, Vector  # noqa: E402  (FreeCAD or OpenCascade: ../kernel.py)

EPS = 1e-9


# ---------------------------------------------------------------------------------------------
# Meshes and rays
# ---------------------------------------------------------------------------------------------

def mesh(shape, tol=0.05):
    """(V (n,3), F (m,3)) triangles of a shape, outward winding (as OCC tessellates solids)."""
    pts, tris = shape.tessellate(tol)
    V = np.array([(p.x, p.y, p.z) for p in pts], float).reshape(-1, 3)
    F = np.array(tris, int).reshape(-1, 3)
    return V, F


def tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, EPS)[:, None], a / 2


def voxels_cached(shape, h=0.5, cache_dir=None):
    """Voxels of a shape, cached on disk by its exact geometry (parts rarely change between runs)."""
    import hashlib
    import os

    if cache_dir is None:
        return Voxels(shape, h)
    key = hashlib.sha1(shape.exportBrepToString().encode() + str(h).encode() + b"vox2").hexdigest()
    path = os.path.join(cache_dir, key + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        vx = Voxels.__new__(Voxels)
        vx.h, vx.o, vx.n, vx.occ = h, d["o"], d["n"], d["occ"]
        return vx
    vx = Voxels(shape, h)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(path, o=vx.o, n=vx.n, occ=vx.occ)
    return vx


class RayCaster:
    """Vectorised Moller-Trumbore against one triangle soup."""

    def __init__(self, V, F):
        self.v0 = V[F[:, 0]]
        self.e1 = V[F[:, 1]] - self.v0
        self.e2 = V[F[:, 2]] - self.v0
        lo, hi = np.minimum.reduce([V[F[:, i]] for i in range(3)]), np.maximum.reduce([V[F[:, i]] for i in range(3)])
        self.lo, self.hi = lo, hi

    def first_hit(self, O, D, t_min=1e-4, chunk=4_000_000):
        """Distance to the first triangle along each ray (inf if none). O, D: (n,3), D unit."""
        O, D = np.asarray(O, float), np.asarray(D, float)
        out = np.full(len(O), np.inf)
        m = len(self.v0)
        step = max(1, chunk // max(m, 1))
        for i in range(0, len(O), step):
            o, d = O[i:i + step, None, :], D[i:i + step, None, :]
            p = np.cross(d, self.e2[None])
            det = np.einsum("ijk,jk->ij", p, self.e1)
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            s = o - self.v0[None]
            u = np.einsum("ijk,ijk->ij", s, p) * inv
            q = np.cross(s, self.e1[None])
            w = np.einsum("ijk,ijk->ij", d, q) * inv
            t = np.einsum("ijk,jk->ij", q, self.e2) * inv
            hit = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9) & (t > t_min)
            t = np.where(hit, t, np.inf)
            out[i:i + step] = t.min(axis=1)
        return out


    def all_hits(self, o, d, merge=1e-6):
        """All distances (sorted, coincident hits merged) where one ray o + t d crosses the triangles."""
        o, d = np.asarray(o, float), np.asarray(d, float)
        p = np.cross(d, self.e2)
        det = np.einsum("ij,ij->i", p, self.e1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - self.v0
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, self.e1)
        w = (q @ d) * inv
        t = np.einsum("ij,ij->i", q, self.e2) * inv
        hit = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
        t = np.sort(t[hit])
        if len(t):
            t = t[np.r_[True, np.diff(t) > merge]]
        return t


def thickness_samples(shape, n_max=4000, tol=0.05, seed=0, max_t=8.0, cell=8.0):
    """Wall thickness by casting a ray from surface samples straight into the part (along the inward normal):
    the distance to the opposite wall. Walls thicker than max_t read max_t (they are thick enough for every
    rule). Rays are binned by cell and tested only against triangles within max_t of their cell.
    Returns (points, thickness, triangle areas they stand for)."""
    V, F = mesh(shape, tol)
    N, A = tri_normals(V, F)
    C = V[F].mean(axis=1)
    keep = A > 1e-6
    C, N, A = C[keep], N[keep], A[keep]
    # Triangles in a canonical order (by centroid), so the sample doesn't depend on the order the kernel lists the
    # faces in (FreeCAD and plain OpenCascade return equal solids with their faces in different orders).
    o = np.lexsort(np.round(C, 6).T[::-1])
    C, N, A = C[o], N[o], A[o]
    if len(C) > n_max:  # area-weighted subsample
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(C), n_max, replace=False, p=A / A.sum())
        C, N, A = C[idx], N[idx], A[idx] * (A.sum() / A[idx].sum())
    rc = RayCaster(V, F)
    O, D = C - N * 1e-3, -N
    t = np.full(len(O), np.inf)
    key = np.floor(O / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    for g in range(inv.max() + 1):
        idx = np.flatnonzero(inv == g)
        lo, hi = O[idx].min(axis=0) - max_t, O[idx].max(axis=0) + max_t
        near = np.all((rc.hi >= lo) & (rc.lo <= hi), axis=1)
        if not near.any():
            continue
        sub = RayCaster.__new__(RayCaster)
        sub.v0, sub.e1, sub.e2, sub.lo, sub.hi = rc.v0[near], rc.e1[near], rc.e2[near], rc.lo[near], rc.hi[near]
        t[idx] = sub.first_hit(O[idx], D[idx])
    # no wall within max_t: thick (an open shell is caught by rays that never hit anything at all, below)
    far = ~(t < max_t)
    probe = np.flatnonzero(far)[:64]
    if len(probe):
        tp = rc.first_hit(O[probe], D[probe])
        t[probe] = np.where(np.isfinite(tp), max_t, np.inf)
    t[far & np.isfinite(t)] = max_t
    rest = np.flatnonzero(far)[64:]
    t[rest] = max_t
    return C, t, A


# ---------------------------------------------------------------------------------------------
# Voxels: the simple shapes used for the motion check
# ---------------------------------------------------------------------------------------------

class Voxels:
    """Occupancy grid of a solid (cell centres inside the solid), built with vertical rays (crossing parity),
    fully vectorised."""

    def __init__(self, shape, h=0.5, tol=0.05):
        self.h = h
        V, F = mesh(shape, tol)
        lo_, hi_ = (V.min(axis=0), V.max(axis=0)) if len(V) else (np.zeros(3), np.zeros(3))
        # Grid from the mesh itself (deterministic), offset by a fraction of a cell so rays never run exactly
        # along mesh edges.
        self.o = lo_ - h * np.array([0.5137, 0.4721, 0.4813])
        self.n = np.maximum(1, np.ceil((hi_ - self.o) / h).astype(int) + 1)
        self.occ = np.zeros(self.n, bool)
        if len(F) == 0:
            return
        T = V[F]  # (m,3,3)
        nx, ny, nz = self.n
        # Columns covered by each triangle's xy bounding box, as one flat list of (triangle, column) pairs.
        lo = np.floor((T[:, :, :2].min(axis=1) - self.o[:2]) / h - 0.5).astype(int)
        hi = np.ceil((T[:, :, :2].max(axis=1) - self.o[:2]) / h - 0.5).astype(int)
        lo = np.clip(lo, 0, [nx - 1, ny - 1])
        hi = np.clip(hi, 0, [nx - 1, ny - 1])
        cnt_i, cnt_j = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1
        cnt = cnt_i * cnt_j
        tk = np.repeat(np.arange(len(T)), cnt)
        local = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ci = lo[tk, 0] + local // cnt_j[tk]
        cj = lo[tk, 1] + local % cnt_j[tk]
        px = self.o[0] + (ci + 0.5) * h
        py = self.o[1] + (cj + 0.5) * h
        a, b, c = T[tk, 0], T[tk, 1], T[tk, 2]
        # 2D barycentric of the column point in the projected triangle.
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(d) > 1e-14
        d = np.where(ok, d, 1.0)
        l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / d
        l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / d
        l3 = 1 - l1 - l2
        ins = ok & (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        z = l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2]
        ci, cj, z = ci[ins], cj[ins], z[ins]
        if len(z) == 0:
            return
        key = ci * ny + cj
        order = np.lexsort((z, key))
        key, z = key[order], z[order]
        # merge duplicate hits (shared triangle edges) within a column
        keep = np.r_[True, (np.diff(z) > 1e-7) | (np.diff(key) != 0)]
        key, z = key[keep], z[keep]
        # an odd number of hits in a column: drop its last one (as the pairing did)
        first = np.r_[True, key[1:] != key[:-1]]
        start = np.flatnonzero(first)
        counts = np.diff(np.r_[start, len(key)])
        rank = np.arange(len(key)) - np.repeat(start, counts)
        n_in_col = np.repeat(counts, counts)
        keep = ~((n_in_col % 2 == 1) & (rank == n_in_col - 1))
        key, z = key[keep], z[keep]
        # each crossing toggles every cell centre above it: parity of the toggles below a centre = inside
        s = np.clip(np.ceil((z - self.o[2]) / h - 0.5).astype(int), 0, nz)  # first centre with zc > z
        zc_at = self.o[2] + (s + 0.5) * h
        s = np.where(zc_at > z, s, s + 1)  # strict: a centre exactly on a crossing stays out
        s = np.clip(s, 0, nz)
        cols, inv = np.unique(key, return_inverse=True)
        tog = np.zeros((len(cols), nz + 1), np.int8)
        np.add.at(tog, (inv, s), 1)
        inside = (np.cumsum(tog, axis=1)[:, :nz] % 2).astype(bool)
        self.occ[cols // ny, cols % ny] = inside

    def centres(self):
        idx = np.argwhere(self.occ)
        return self.o + (idx + 0.5) * self.h

    @property
    def volume(self):
        return self.occ.sum() * self.h ** 3

    def contains(self, P):
        """Boolean per point: inside an occupied cell."""
        idx = np.floor((P - self.o) / self.h).astype(int)
        ok = np.all((idx >= 0) & (idx < self.n), axis=1)
        out = np.zeros(len(P), bool)
        i = idx[ok]
        out[ok] = self.occ[i[:, 0], i[:, 1], i[:, 2]]
        return out


def rot_matrix(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


# ---------------------------------------------------------------------------------------------
# B-rep queries
# ---------------------------------------------------------------------------------------------

def _face_normal_at(face, p):
    u, v = face.Surface.parameter(p)
    n = face.normalAt(u, v)
    return np.array([n.x, n.y, n.z])


def edge_angle(shape, edge, samples=(0.25, 0.5, 0.75)):
    """Largest angle (deg) between the normals of the two faces meeting at an edge, or None when the edge
    bounds only one face (seam, free edge)."""
    faces = shape.ancestorsOfType(edge, Part.Face)
    uniq = []
    for f in faces:
        if not any(f.isSame(g) for g in uniq):
            uniq.append(f)
    if len(uniq) != 2:
        return None
    worst = 0.0
    a, b = edge.ParameterRange
    for s in samples:
        p = edge.valueAt(a + (b - a) * s)
        try:
            n1, n2 = _face_normal_at(uniq[0], p), _face_normal_at(uniq[1], p)
        except Exception:
            continue
        c = float(np.clip(np.dot(n1, n2), -1, 1))
        worst = max(worst, math.degrees(math.acos(c)))
    return worst


def sharp_edges(shape, limit_deg=10.0, min_len=1e-3):
    """Edges whose faces meet at a crease (normals differ by more than limit_deg): not rounded."""
    out = []
    for e in shape.Edges:
        if e.Length < min_len:
            continue
        ang = edge_angle(shape, e)
        if ang is not None and ang > limit_deg:
            out.append((e, ang))
    return out


def concave_cylinders(shape, r_max=None):
    """Hole-like faces: cylinders whose material is outside the axis (a bore). Returns
    [(face, radius, axis point, axis dir, length along axis)]."""
    out = []
    for f in shape.Faces:
        s = f.Surface
        if s.TypeId != "Part::GeomCylinder":
            continue
        if r_max is not None and s.Radius > r_max:
            continue
        u0, u1, v0, v1 = f.ParameterRange
        p = f.valueAt((u0 + u1) / 2, (v0 + v1) / 2)
        n = f.normalAt((u0 + u1) / 2, (v0 + v1) / 2)
        a = Vector(s.Axis).normalize()
        foot = s.Center + a * ((p - s.Center).dot(a))
        if (foot - p).dot(n) > 0:  # normal points to the axis: material is outside -> bore
            ts = [(vx.Point - s.Center).dot(a) for vx in f.Vertexes] or [0.0]
            out.append((f, s.Radius, s.Center + a * min(ts), a, max(ts) - min(ts)))
    return out
