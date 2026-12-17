"""Pictures of the Pi and bonnet carrier in the board's frame (x along the board, y up it, z toward its parts side),
with the Pi, bonnet, shell posts and inserts round it. Writes out_pi_carrier/<tag>_*.png.

    .venv/bin/python analysis/render_pi_carrier.py [tag]
"""
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE / "out_pi_carrier"


def mesh(shape, inv):
    v, f = shape.tessellate(0.05)
    v = np.array([(q.x, q.y, q.z, 1.0) for q in v]) @ inv.T
    return v[:, :3], np.array(f)


def main(tag="now"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import mico_robot as mr
    r = mr.build()
    mr.delete_parts(r, mr.PART_STUDIO_DELETED)
    cs = r.front_pi_mount
    M = np.array([[cs.A[i * 4 + j] for j in range(4)] for i in range(4)])
    inv = np.linalg.inv(M)
    P = {p["name"]: p["body"].shape for p in r.parts if not p["body"].deleted}
    carrier = P["Pi and bonnet carrier"]
    items = [(carrier, "tab:orange", 1.0)]
    cb = carrier.optimalBoundingBox(False, False)
    for n, s in P.items():
        if n == "Pi and bonnet carrier":
            continue
        if n.startswith(("Compute board", "Compute bonnet")):
            items.append((s, "tab:green", 0.25))
        elif "Pi carrier" in n or n.startswith(("Screw Pi", "Insert Pi", "Nut Pi", "Screw bonnet", "Insert bonnet")):
            items.append((s, "tab:blue", 0.6))
    meshes = [(mesh(s, inv), c, a) for s, c, a in items]
    v0, _ = meshes[0][0]
    lo, hi = v0.min(0) - 6, v0.max(0) + 6
    views = {"top": (90, -90), "iso": (25, -120), "side": (0, 0), "below": (-30, -60), "iso2": (25, -30)}
    OUT.mkdir(exist_ok=True)
    for name, (el, az) in views.items():
        fig = plt.figure(figsize=(9, 9))
        ax = fig.add_subplot(111, projection="3d")
        for (v, f), c, a in meshes:
            if not len(f):
                continue
            tri = v[f]
            nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
            light = 0.45 + 0.55 * np.abs(nrm @ np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]))
            rgb = np.array(matplotlib.colors.to_rgb(c))
            ax.add_collection3d(Poly3DCollection(tri, facecolors=np.c_[light[:, None] * rgb, np.full(len(f), a)],
                                                 edgecolors="none"))
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
        ax.view_init(el, az)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z (parts side)")
        fig.tight_layout()
        fig.savefig(OUT / f"{tag}_{name}.png", dpi=90)
        plt.close(fig)
    print("carrier bbox (board frame)", lo + 6, hi - 6)


if __name__ == "__main__":
    main(*sys.argv[1:])
