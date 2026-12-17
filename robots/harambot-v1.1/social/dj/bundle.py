"""Fit shared 3D points and camera poses by robust bundle adjustment."""

import numpy as np
from camera import fk, mats, origin, target
from scipy.interpolate import CubicSpline
from scipy.sparse import bsr_matrix, coo_matrix
from scipy.spatial.transform import Rotation as Rot

z = np.load("pose0.npz")
c = z["c"]
xyz = z["xyz"]
f = float(z["f"])
F = np.unique(np.r_[fk, np.arange(0, 483, 7)])
C = CubicSpline(fk, c)(F)
C0 = C.copy()
K = len(F)
tr = np.load("tracks.npy")
tr = tr[np.bincount(tr[:, 0].astype(int))[tr[:, 0].astype(int)] > 36]
tr = tr[np.isin(tr[:, 1], F)]
ii = np.searchsorted(F, tr[:, 1])
ids, j = np.unique(tr[:, 0], return_inverse=True)
j += len(xyz)
xy = tr[:, 2:] * 0.5


def tri(C, f):
    r = mats(C)[ii]
    o = origin(C)[ii]
    d = np.einsum("nji,nj->ni", r, np.c_[(xy - [216, 384]) / f, np.ones(len(xy))])
    d /= np.linalg.norm(d, axis=1)[:, None]
    a = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    A = np.zeros((j.max() + 1, 3, 3))
    b = np.zeros((j.max() + 1, 3))
    np.add.at(A, j, a)
    np.add.at(b, j, np.einsum("nji,nj->ni", a, o))
    X = np.linalg.solve(A + np.eye(3) * 0.00001, b[..., None])[:, :, 0]
    dep = np.sum(d * (X[j] - o), axis=-1)
    bad = (dep < 1.6) | (dep > 24)
    u = np.unique(j[bad])
    X[u] = 0
    M = np.bincount(j)
    np.add.at(X, j[bad], (o[bad] + d[bad] * 5) / M[j[bad], None])
    X[: len(xyz)] = xyz
    return X


X = tri(C, f)
k, point = np.where(target[:, :, 1] > 0)
ii = np.r_[ii, np.searchsorted(F, fk[k])]
j = np.r_[j, point]
xy = np.vstack((xy, target[k, point]))
L = len(X)


def blockdiag(X):
    return bsr_matrix(
        (X, np.arange(len(X)), np.arange(len(X) + 1)), shape=(len(X) * X.shape[1], len(X) * X.shape[2])
    )


def mul(A, B):
    return np.einsum("...ij,...j->...i", A, B)


def sumat(idx, arr, n):
    out = np.zeros((n,) + arr.shape[1:])
    np.add.at(out, idx, arr)
    return out


idxr = (ii[:, None] * 6 + np.arange(6)).repeat(3, axis=1).ravel()
idxc = np.tile(j[:, None] * 3 + np.arange(3), (1, 6)).ravel()


def step(C, X, f, scale, damp):
    R = mats(C)
    r = R[ii]
    v = mul(r, X[j])
    p = v + C[ii, 3:]
    u = p[:, :2] / p[:, 2:]
    er = xy - [216, 384] - u * f
    W = 1 / (1 + (er * er).sum(1) / scale**2)
    W[j < len(xyz)] = np.minimum(4, W[j < len(xyz)] * 3 + 0.11)
    W[p[:, 2] < 0.3] = 0
    G = (f / p[:, 2])[:, None, None] * np.concatenate(
        [np.broadcast_to(np.eye(2), (len(j), 2, 2)), -u[:, :, None]], axis=2
    )
    a, b, d = v.T
    zz = a * 0
    S = np.array([[zz, d, -b], [-d, zz, a], [b, -a, zz]]).transpose(2, 0, 1)
    B = G @ r
    A = np.concatenate([G @ S, G], axis=2)
    wg = W[:, None, None]
    wa = A.transpose(0, 2, 1) * wg
    wb = B.transpose(0, 2, 1) * wg
    U = sumat(ii, wa @ A, K)
    V = sumat(j, wb @ B, L)
    ac = sumat(ii, mul(wa, er), K)
    ax = sumat(j, mul(wb, er), L)
    H = coo_matrix(((wa @ B).ravel(), (idxr, idxc)), shape=(K * 6, L * 3)).tocsr()
    lock = 1.0 / np.array([0.055, 0.065, 0.04, 0.13, 0.14, 0.30]) ** 2
    U += np.diag(lock) + np.eye(6)[None] * U * damp
    ac += (C0 - C) * lock
    V += np.eye(3)[None] * (V * damp + 1.0e-5)
    V[: len(xyz)] += np.eye(3) * 1300
    ax[: len(xyz)] += (xyz - X[: len(xyz)]) * 1300
    # Eliminate the 3D feature blocks before solving for the poses and focal length.
    h = blockdiag(np.linalg.inv(V))
    e = H @ h
    M = blockdiag(U) - e @ H.T
    y = ac.ravel() - e @ ax.ravel()
    # fit scalar lens
    fc = sumat(ii, mul(wa, u), K).ravel()
    fx = sumat(j, mul(wb, u), L).ravel()
    ff = (u * u * W[:, None]).sum() + 0.0025
    af = (u * er * W[:, None]).sum() + 0.0025 * (625 - f)
    vfc = fc - e @ fx
    vff = ff - fx @ h @ fx
    vf = af - fx @ h @ ax.ravel()
    ans = np.linalg.solve(M.toarray(), np.column_stack((y, vfc)))
    df = np.clip((vf - vfc @ ans[:, 0]) / (vff - vfc @ ans[:, 1]), -6, 6)
    dc = ans[:, 0] - ans[:, 1] * df
    dx = h @ (ax.ravel() - H.T @ dc - fx * df)
    dc = dc.reshape(-1, 6)
    dx = dx.reshape(-1, 3)
    C[:, 3:] += dc[:, 3:]
    C[:, :3] = (Rot.from_rotvec(dc[:, :3]) * Rot.from_rotvec(C[:, :3])).as_rotvec()
    X += dx * np.minimum(1, 2.0 / np.maximum(1e-10, np.linalg.norm(dx, axis=-1)))[:, None]
    return C, X, float(f + df)


for it in range(36):
    C, X, f = step(C, X, f, max(1.05, 9 * 0.85**it), max(1.0e-8, 0.0003 * 0.6**it))
print(f"Bundle adjustment used {K} keyframes, {L} points and a {f:.2f} px focal length")
np.savez("b", C=C, X=X, F=F, ids=ids, f=f)
