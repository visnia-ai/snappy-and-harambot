"""Fit the bezel to image gradients and temporally filter the four tracked corners."""

import cv2 as cv
import numpy as np
from assets import frame
from geometry import pr, screen
from scipy.ndimage import gaussian_filter1d as gf
from scipy.ndimage import median_filter

cv.setNumThreads(3)


def estimate(orig):
    corners = pr(orig)
    # sample gradients at points per edge
    samples = []
    t = np.linspace(0.075, 0.925, 71)[None, :, None]
    ds = np.arange(-24, 24.1, 0.5).astype("f")
    for i, q in enumerate(corners):
        im = frame(i)
        if i % 2 == 0:
            im = cv.GaussianBlur(im, (3, 3), 0.65)
        d = np.roll(q, -1, axis=0) - q
        n = d[:, [1, 0]] * [1, -1]
        n /= np.maximum(1e-6, np.linalg.norm(n, axis=1, keepdims=True))
        pos = (q[:, None, :] + t * d[:, None, :]) * 2
        m = (pos[:, :, None, :] + ds[None, None, :, None] * n[:, None, None, :]).astype("f")
        pix = (
            cv.remap(im, m.reshape(-1, len(ds), 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            .reshape(4, -1, len(ds), 3)
            .astype("f")
        )
        smooth = cv.GaussianBlur(pix.reshape(-1, len(ds), 3), (13, 1), 2).reshape(pix.shape)
        grad = np.linalg.norm(smooth[:, :, 4:] - smooth[:, :, :-4], axis=-1)
        samples.append(grad)
    samples = np.array(samples)
    dr = ds[2:-2]

    def residual(c, scale):
        d = np.roll(corners, -1, axis=1) - corners
        n = d[:, :, [1, 0]] * [1, -1]
        n /= np.maximum(1e-5, np.linalg.norm(n, axis=2, keepdims=True))
        diff = 2 * (c - corners)
        diff = diff[:, :, None, :] * (1 - t) + np.roll(diff, -1, axis=1)[:, :, None, :] * t
        baseline = (diff * n[:, :, None, :]).sum(axis=3)
        pts = samples * np.exp(-0.5 * ((dr - baseline[..., None]) / scale) ** 2)
        i = pts.argmax(axis=-1)
        w = np.sqrt(np.clip(pts.max(axis=-1) / 27, 0, 1))
        w[:, 2] *= 0.48
        w[184:253] = 0
        return baseline, dr[i], w, n

    for scale in [10, 7, 5, 4, 3.8, 3.5]:
        b, r, w, n = residual(pr(orig), scale)
        J = []
        for j in range(12):
            c = pr(orig + np.eye(12)[j].reshape(4, 3) * 0.0001)
            dif = (c - pr(orig)) * 20000
            jac = dif[:, :, None, :] * (1 - t) + np.roll(dif, -1, axis=1)[:, :, None, :] * t
            J.append((jac * n[:, :, None, :]).sum(axis=-1))
        J = np.array(J).reshape(12, -1).T
        w = (w / (1 + ((b - r) / 6) ** 2)).ravel()
        orig += np.linalg.solve(
            J.T @ (J * w[:, None]) + np.eye(12) * 1e5, J.T @ (w * (r - b).ravel())
        ).reshape(4, 3)
    c = pr(orig)
    for scale in [5, 4, 3, 2.5]:
        b, r, w, n = residual(c, scale)
        row = []
        for j in range(8):
            dif = np.eye(8)[j].reshape(4, 2)
            jac = dif[:, None, :] * (1 - t) + np.roll(dif, -1, axis=0)[:, None, :] * t
            row.append((jac[None] * n[:, :, None, :]).sum(axis=-1))
        J = np.array(row).transpose(1, 2, 3, 0).reshape(483, -1, 8)
        w = (w**2 / (1 + ((b - r) / 4) ** 2)).reshape(483, -1)
        lhs = (J.swapaxes(1, 2) * w[:, None]) @ J
        rhs = (J.swapaxes(1, 2) * w[:, None]) @ (r - b).reshape(483, -1, 1)
        reg = np.eye(8) * 3.0
        for u, v in [(0, 2), (1, 3), (4, 6), (5, 7), (0, 6), (1, 7), (2, 4), (3, 5)]:
            reg += np.outer(np.eye(8)[u] - np.eye(8)[v], np.eye(8)[u] - np.eye(8)[v]) * 1.2
        off = (c - pr(orig)) * 2
        corr = np.linalg.solve(lhs + reg, rhs - reg @ off.reshape(483, -1, 1)).reshape(483, 4, 2)
        c = pr(orig) + gf(median_filter(off + corr, size=(3, 1, 1)), 1.0, axis=0) * 0.5
    return c


if __name__ == "__main__":
    np.save("glass", estimate(screen[:4].copy()))
