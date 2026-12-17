"""What printing with support means, animated (2026-10-19, for the user): two of the claw's and body's parts printed as
they would be (analysis/printability_review.py), layer by layer, the support growing under every overhang steeper than
the P1S's 45 deg, then broken off, leaving the surfaces it touched marked.

The support is drawn as the slicer's normal (grid) support would be: a column on a 2 mm grid under each overhang,
standing on the bed or on the part below and stopping 0.2 mm short of the overhang (the gap that lets it break off).
Its material and time are estimates: 15 % fill, two dense interface layers, 8 mm3/s through the nozzle. Tree support
(Bambu Studio's default for organic shapes) branches from fewer trunks and uses less; it touches the same surfaces.

    .venv/bin/python robots/crab-hd1910-hang/analysis/support_animation.py
        -> out/pictures/support_animation.mp4 (and its frames' folder)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE.parents[1]))

GRID, GAP, FILL, INTERFACE, FLOW = 2.0, 0.2, 0.15, 0.4, 8.0     # mm, mm, share, mm, mm3/s
PLA_RGBA, SUP_RGBA, MARK_RGBA = (0.86, 0.42, 0.26, 1.0), (0.93, 0.93, 0.90, 1.0), (0.42, 0.20, 0.13, 1.0)
CASES = [("the body's dome, printed rim down", [("base_link", "shell_dome"), ("base_link", "shell_face")], "+z", "y",
          "broken off and pulled out through the open rim (pliers, several minutes): the roof's inside, which it touched "
          "(dark), comes out rough; the outside, which shows, is untouched"),
         ("the palm and its fixed jaw, printed on an arm's outer face", [("LF_palm_link", "palm_shell")], "+x", None,
          "broken off with pliers (a minute): the surfaces it touched (dark: under the far arm's round end and under the "
          "jaw) come out rougher, where they do not show")]


def placed(c, parts, up):
    """The parts' mesh in print position (+z up, on the bed at z 0, centred) and which faces are its own."""
    import trimesh

    from checks.common import to_mesh
    from checks.printability import ORIENT
    R = ORIENT[up]
    ms = [to_mesh([it for it in c.links[ln].items if it.name == nm][0].solid, 0.06, 0.25) for ln, nm in parts]
    m = trimesh.util.concatenate(ms)
    m.vertices = m.vertices @ R.T
    lo, hi = m.bounds
    m.vertices -= [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    return m


def supports(m):
    """Columns (x, y, z0, z1) under the overhangs, and the overhang faces they touch."""
    from checks.printability import OVERHANG_DEG
    n = m.face_normals
    tri = m.triangles
    on_bed = (tri[:, :, 2].max(1) < 0.2) & (n[:, 2] < -0.99)
    over = (n[:, 2] < -np.cos(np.radians(OVERHANG_DEG))) & ~on_bed
    lo, hi = m.bounds
    xs = np.arange(lo[0] + GRID / 2, hi[0], GRID)
    ys = np.arange(lo[1] + GRID / 2, hi[1], GRID)
    X, Y = np.meshgrid(xs, ys)
    orig = np.c_[X.ravel(), Y.ravel(), np.full(X.size, -1.0)]
    locs, ray, tri_i = m.ray.intersects_location(orig, np.tile([0, 0, 1.0], (len(orig), 1)), multiple_hits=True)
    cols, touched = [], set()
    for r in np.unique(ray):
        k = np.where(ray == r)[0]
        k = k[np.argsort(locs[k, 2])]
        below = 0.0                                     # the bed, or the last upward-facing surface under the point
        for j in k:
            t = tri_i[j]
            z = locs[j, 2]
            if n[t, 2] > 0:                             # leaving material upward: a surface to stand on
                below = z
            elif over[t] and z - GAP - below > 0.6:
                cols.append((orig[r, 0], orig[r, 1], below, z - GAP))
                touched.add(int(t))
                below = z
            else:
                below = z
    return np.array(cols).reshape(-1, 4), np.array(sorted(touched), int), over


def column_mesh(cols, top):
    import trimesh
    boxes = []
    w = 1.3
    for (x, y, z0, z1) in cols:
        z1 = min(z1, top)
        if z1 - z0 < 0.05:
            continue
        b = trimesh.creation.box(extents=(w, w, z1 - z0))
        b.apply_translation((x, y, (z0 + z1) / 2))
        boxes.append(b)
    return trimesh.util.concatenate(boxes) if boxes else None


def keep_side(m, origin, normal):
    """The part of a mesh where (p - origin) . normal >= 0, its triangles cut at the plane (no cap)."""
    import trimesh
    if m is None or not len(m.faces):
        return m
    v = m.vertices[m.faces]                                   # (n, 3, 3)
    d = (v - np.asarray(origin, float)) @ np.asarray(normal, float)
    inside = d >= 0
    k = inside.sum(1)
    out = [v[k == 3]]
    for want, sel in ((1, k == 1), (2, k == 2)):
        if not sel.any():
            continue
        vv, dd, ii = v[sel], d[sel], inside[sel]
        # roll each triangle so its odd vertex comes first (the lone inside one, or the lone outside one)
        odd = np.argmax(ii if want == 1 else ~ii, axis=1)
        idx = (odd[:, None] + np.arange(3)[None, :]) % 3
        vv = np.take_along_axis(vv, idx[:, :, None], 1)
        dd = np.take_along_axis(dd, idx, 1)
        a, b, c = vv[:, 0], vv[:, 1], vv[:, 2]
        ab = a + (b - a) * (dd[:, 0] / (dd[:, 0] - dd[:, 1]))[:, None]
        ac = a + (c - a) * (dd[:, 0] / (dd[:, 0] - dd[:, 2]))[:, None]
        if want == 1:
            out.append(np.stack([a, ab, ac], 1))
        else:
            out.append(np.stack([ab, b, c], 1))
            out.append(np.stack([ab, c, ac], 1))
    tri = np.concatenate([o for o in out if len(o)], 0) if any(len(o) for o in out) else np.zeros((0, 3, 3))
    if not len(tri):
        return None
    return trimesh.Trimesh(tri.reshape(-1, 3), np.arange(len(tri) * 3).reshape(-1, 3), process=False)


def clip(m, top, cut_axis=None):
    """The part printed up to `top` (and, for a look inside, cut in half across `cut_axis`)."""
    s = keep_side(m, (0, 0, top), (0, 0, -1)) if top < m.bounds[1][2] else m.copy()
    if s is not None and cut_axis is not None:
        s = keep_side(s, (0, 0, 0), (0, -1, 0) if cut_axis == "y" else (-1, 0, 0))   # the half away from the camera
    return s


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import crab_hd1910 as c
    from checks.pictures import _scene, render
    frames = HERE / "out" / "pictures" / "support_animation"
    frames.mkdir(parents=True, exist_ok=True)
    for f in frames.glob("*.png"):
        f.unlink()
    k = 0
    for title, parts, up, cut, removal in CASES:
        m = placed(c, parts, up)
        cols, touched, over = supports(m)
        H = float(m.bounds[1][2])
        sup_area = float(m.area_faces[over].sum())
        sup_vol = float(sum((z1 - z0) for _, _, z0, z1 in cols)) * GRID * GRID * FILL + float(m.area_faces[touched].sum()) * INTERFACE
        part_g = float(m.volume) * 1.24e-3
        sup_g = sup_vol * 1.24e-3
        sup_h = sup_vol / FLOW / 3600
        mark = m.copy()
        mark.update_faces(np.isin(np.arange(len(m.faces)), touched))
        mark.remove_unreferenced_vertices()
        mark.vertices += mark.vertex_normals * 0.08                 # the touched patches, drawn just proud
        steps = list(np.linspace(0.3, H, 46)) + [H] * 6
        stages = [("grow", z) for z in steps] + [("remove", t) for t in np.linspace(0, 1, 14)] + [("done", 1.0)] * 16
        lookat = (0.0, 0.0, H / 2000)
        dist = max(np.ptp(m.vertices, axis=0)) / 1000 * 2.0
        for stage, v in stages:
            items = []
            if stage == "grow":
                part = clip(m, v, cut)
                colm = column_mesh(cols, v)
                if colm is not None and cut is not None:
                    colm = keep_side(colm, (0, 0, 0), (0, -1, 0) if cut == "y" else (-1, 0, 0))
                text = (f"layer by layer, now {v:.0f} of {H:.0f} mm: under every face that leans past 45 deg the slicer "
                        f"builds support (white), from the bed or from the part, stopping 0.2 mm short so it can break off")
            else:
                part = clip(m, H, cut)
                colm = column_mesh(cols, H)
                if colm is not None:
                    if cut is not None:
                        colm = keep_side(colm, (0, 0, 0), (0, -1, 0) if cut == "y" else (-1, 0, 0))
                    if stage == "remove":
                        colm.apply_translation((0, 0, -v * H * 1.1))      # broken off and pulled away
                    else:
                        colm = None
                text = removal
            if part is not None and len(part.faces):
                items.append(("part", part, PLA_RGBA, "a"))
            if colm is not None and len(colm.faces):
                items.append(("support", colm, SUP_RGBA, "a"))
            if stage != "grow" and len(mark.faces):
                mk = clip(mark, H + 1, cut) if cut is not None else mark
                if mk is not None and len(mk.faces):
                    items.append(("marks", mk, MARK_RGBA, "a"))
            view = (215, 28) if stage == "done" else (215, -22)      # at the end, from below: the marked surfaces
            img = render(_scene(items, {"a": np.eye(4)}), views={"v": view}, size=(960, 600), distance=dist,
                         lookat=lookat)["v"]
            fig = plt.figure(figsize=(9.6, 7.0), dpi=100)
            ax = fig.add_axes((0, 0.14, 1, 0.80))
            ax.imshow(img)
            ax.axis("off")
            fig.text(0.02, 0.965, title + (" (cut open to show the inside)" if cut else ""), fontsize=13, weight="bold")
            import textwrap
            fig.text(0.02, 0.13, textwrap.fill(text, 130), fontsize=9.5, va="top")
            fig.text(0.02, 0.062, textwrap.fill(
                f"the part {part_g:.0f} g; support under {sup_area / 100:.0f} cm2 of its surface: about {sup_g:.0f} g more "
                f"filament and {sup_h:.1f} h more printing as grid support (estimates; tree support uses less), then the "
                f"cleaning", 130), fontsize=9.5, color="dimgray", va="top")
            fig.savefig(frames / f"f{k:04d}.png")
            plt.close(fig)
            k += 1
        print(f"{title}: support under {sup_area / 100:.0f} cm2, {len(cols)} columns, about {sup_g:.0f} g and {sup_h:.1f} h "
              f"(the part {part_g:.0f} g)")
    out = HERE / "out" / "pictures" / "support_animation.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", str(frames / "f%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(out)], check=True)
    print(out)


if __name__ == "__main__":
    main()
