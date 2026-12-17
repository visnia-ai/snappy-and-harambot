"""Tree support against grid support on the body's dome (2026-10-19; the user: can support not be sparse pillars?).

Tree support is the sparse kind: thin branches meet the overhang at tips a few mm apart, lean in at no more than 45 deg
and merge into a few trunks that stand on the bed. Drawn here as Bambu Studio's organic tree support builds it, roughly:
tips on a 5 mm grid (its default branch distance), each 0.8 mm across and 0.2 mm short of the overhang, dropping 2 mm
then leaning to the nearest of a few trunks; a branch's thickness grows with what it carries. Its material is the drawn
volume printed solid (an estimate: real branches are walls round a sparse core; a slicer gives the exact figure).

    .venv/bin/python robots/crab-hd1910-hang/analysis/support_tree.py
        -> out/pictures/support_tree.mp4, a comparison on stdout
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / "analysis"))

import support_animation as SA  # noqa: E402

TIP_GRID, TIP_R, DROP, PER_TRUNK = 5.0, 0.4, 2.0, 28


def tree(m):
    """(branch segments [(p0, p1, r)], the overhang faces the tips touch)."""
    from scipy.cluster.vq import kmeans2
    from checks.printability import OVERHANG_DEG
    n = m.face_normals
    tri = m.triangles
    on_bed = (tri[:, :, 2].max(1) < 0.2) & (n[:, 2] < -0.99)
    over = (n[:, 2] < -np.cos(np.radians(OVERHANG_DEG))) & ~on_bed
    lo, hi = m.bounds
    X, Y = np.meshgrid(np.arange(lo[0] + TIP_GRID / 2, hi[0], TIP_GRID), np.arange(lo[1] + TIP_GRID / 2, hi[1], TIP_GRID))
    orig = np.c_[X.ravel(), Y.ravel(), np.full(X.size, -1.0)]
    locs, ray, ti = m.ray.intersects_location(orig, np.tile([0, 0, 1.0], (len(orig), 1)), multiple_hits=True)
    tips, touched = [], set()
    for r in np.unique(ray):
        k = np.where(ray == r)[0]
        k = k[np.argsort(locs[k, 2])]
        j = k[0]                                        # the first surface above the bed: tips only from the bed here
        if over[ti[j]] and locs[j, 2] > 3.0:
            tips.append(locs[j] - (0, 0, SA.GAP))
            touched.add(int(ti[j]))
    tips = np.array(tips)
    k_ = max(1, int(round(len(tips) / PER_TRUNK)))
    centres, lab = kmeans2(tips[:, :2], k_, seed=0, minit="++")
    segs = []
    for c_i in range(k_):
        mine = tips[lab == c_i]
        if not len(mine):
            continue
        cxy = centres[c_i]
        joins = []
        for t in mine:
            a = t
            b = t - (0, 0, DROP)
            dh = float(np.linalg.norm(b[:2] - cxy))
            j = np.array([cxy[0], cxy[1], max(b[2] - dh, 1.0)])     # 45 deg in toward the trunk
            segs.append((a, b, TIP_R))
            segs.append((b, j, 0.7))
            joins.append(j[2])
        top = max(joins)                                # the trunk reaches its highest branch
        r_trunk = 0.6 + 0.35 * np.sqrt(len(mine))
        segs.append((np.array([cxy[0], cxy[1], 0.0]), np.array([cxy[0], cxy[1], top]), r_trunk))
    return segs, np.array(sorted(touched), int), over, tips


def seg_mesh(segs, top):
    """The tree's branches as printed up to `top`."""
    import trimesh
    parts = []
    for a, b, r in segs:
        lo_, hi_ = sorted((np.asarray(a, float), np.asarray(b, float)), key=lambda p_: p_[2])
        if lo_[2] >= top:
            continue
        if hi_[2] > top:
            hi_ = lo_ + (hi_ - lo_) * ((top - lo_[2]) / (hi_[2] - lo_[2]))
        if np.linalg.norm(hi_ - lo_) < 0.05:
            continue
        parts.append(trimesh.creation.cylinder(radius=r, segment=[lo_, hi_], sections=10))
    return trimesh.util.concatenate(parts) if parts else None


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import crab_hd1910 as c
    from checks.pictures import _scene, render
    title, parts, up, cut, _ = SA.CASES[0]
    m = SA.placed(c, parts, up)
    H = float(m.bounds[1][2])
    cols, touched_g, over = SA.supports(m)
    segs, touched_t, _, tips = tree(m)
    grid_vol = float(sum((z1 - z0) for _, _, z0, z1 in cols)) * SA.GRID ** 2 * SA.FILL + float(m.area_faces[touched_g].sum()) * SA.INTERFACE
    tree_vol = float(sum(np.pi * r * r * np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b, r in segs))
    g_part, g_grid, g_tree = m.volume * 1.24e-3, grid_vol * 1.24e-3, tree_vol * 1.24e-3
    h_grid, h_tree = grid_vol / SA.FLOW / 3600, tree_vol / SA.FLOW / 3600
    n_trunks = sum(1 for a, b, r in segs if a[2] == 0.0)
    print(f"dome {g_part:.0f} g: grid support about {g_grid:.0f} g, {h_grid:.1f} h; tree support about {g_tree:.0f} g, "
          f"{h_tree:.1f} h ({len(segs) // 2} tips on {n_trunks} trunks)")
    frames = HERE / "out" / "pictures" / "support_tree"
    frames.mkdir(parents=True, exist_ok=True)
    for f in frames.glob("*.png"):
        f.unlink()
    import trimesh
    mark = trimesh.util.concatenate([trimesh.creation.cylinder(radius=0.7, height=0.3, sections=12).apply_translation(
        (t[0], t[1], t[2] + SA.GAP - 0.05)) for t in tips])        # each tip's contact spot, 1.4 mm across
    dist = max(np.ptp(m.vertices, axis=0)) / 1000 * 2.0
    stages = [("grow", z) for z in np.linspace(0.3, H, 46)] + [("grow", H)] * 8 + [("remove", t) for t in np.linspace(0, 1, 12)] \
        + [("done", 1.0)] * 16
    k = 0
    for stage, v in stages:
        top = v if stage == "grow" else H
        items = []
        part = SA.clip(m, top, cut)
        if part is not None and len(part.faces):
            items.append(("part", part, SA.PLA_RGBA, "a"))
        if stage != "done":
            tm = seg_mesh(segs, top)
            if tm is not None:
                tm = SA.keep_side(tm, (0, 0, 0), (0, -1, 0))
                if tm is not None and stage == "remove":
                    tm.apply_translation((0, 0, -v * H * 1.1))
                if tm is not None and len(tm.faces):
                    items.append(("tree", tm, SA.SUP_RGBA, "a"))
        if stage != "grow":
            mk = SA.clip(mark, H + 1, cut)
            if mk is not None and len(mk.faces):
                items.append(("marks", mk, SA.MARK_RGBA, "a"))
        view = (215, 28) if stage == "done" else (215, -22)
        img = render(_scene(items, {"a": np.eye(4)}), views={"v": view}, size=(960, 600), distance=dist,
                     lookat=(0.0, 0.0, H / 2000))["v"]
        fig = plt.figure(figsize=(9.6, 7.0), dpi=100)
        ax = fig.add_axes((0, 0.14, 1, 0.80))
        ax.imshow(img)
        ax.axis("off")
        fig.text(0.02, 0.965, "the body's dome, printed rim down, with tree support (cut open to show the inside)",
                 fontsize=13, weight="bold")
        text = ("tree support: tips 5 mm apart touch the roof, lean in at 45 deg and merge into a few trunks on the bed"
                if stage == "grow" else
                "snapped off at the trunks and pulled out through the rim: only the tips' small contact spots (dark) mark "
                "the roof's inside")
        fig.text(0.02, 0.13, textwrap.fill(text, 130), fontsize=9.5, va="top")
        fig.text(0.02, 0.062, textwrap.fill(
            f"the dome {g_part:.0f} g. Grid support, as in the first video: about {g_grid:.0f} g and {h_grid:.1f} h. "
            f"Tree support: about {g_tree:.0f} g and {h_tree:.1f} h, {n_trunks} trunks (estimates; a slicer gives the "
            f"exact figures)", 130), fontsize=9.5, color="dimgray", va="top")
        fig.savefig(frames / f"f{k:04d}.png")
        plt.close(fig)
        k += 1
    out = HERE / "out" / "pictures" / "support_tree.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", str(frames / "f%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(out)], check=True)
    print(out)


if __name__ == "__main__":
    main()
