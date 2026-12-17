"""Interpolate the camera path and refine each pose against tracked features."""

import cv2 as cv
import numpy as np
from scipy.interpolate import CubicSpline

z = np.load("b.npz")
c = z["C"]
X = z["X"]
f = float(z["f"])
F = z["F"]
ids = z["ids"]
C = CubicSpline(F, c)(np.arange(483))
tr = np.load("tracks.npy")
tr = tr[np.isin(tr[:, 0], ids)]
ix = np.searchsorted(ids, tr[:, 0]) + 14
fr = tr[:, 1].astype(int)
obs = tr[:, 2:] * 0.5
err = []
for i in range(len(C)):
    m = fr == i
    a, b = X[ix[m]], obs[m]
    cc = C[i].copy()
    for sc in [3.0, 1.0, 0.75]:
        p, J = cv.projectPoints(a, cc[:3], cc[3:], np.array([[f, 0, 216], [0, f, 384], [0, 0, 1.0]]), None)
        J = J[:, :6]
        er = b - p[:, 0]
        w = np.repeat(1 / (1 + (er * er).sum(1) / sc**2), 2)
        reg = np.array([80, 80, 80, 25, 25, 25]) ** 2
        cc += np.linalg.solve(
            J.T @ (w[:, None] * J) + np.diag(reg), J.T @ (w * er.ravel()) + reg * (C[i] - cc)
        )
    err.append(np.median(np.linalg.norm(er, axis=1)))
    C[i] = cc
print(f"Median reprojection error {np.median(err):.3f} px at tracking scale")
np.savez("poses", C=C, X=X, f=f)
