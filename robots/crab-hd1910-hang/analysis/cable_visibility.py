"""How much of each cable shows: the robot rendered as built (every part opaque, the shell too) from all round, and the
pixels of every cable, plug and plug-wire counted with MuJoCo's segmentation render.

    .venv/bin/python robots/crab-hd1910-hang/analysis/cable_visibility.py       -> out/pictures/cable_visibility.png, .json

A view is a camera on a sphere round the robot (every 30 deg of azimuth, from 60 deg below to 60 deg above). A cable
"shows" in a view when more than a few of its pixels reach the camera; the report gives each cable's worst view and the
length that shows there (its visible pixels over the cable's width in pixels: an estimate). The picture marks, in
red, every visible cable pixel over the as-built render of the five worst views.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
PICS = HERE / "out" / "pictures"
AZ = range(0, 360, 30)
EL = (-60, -30, 0, 30, 60)
SIZE = (1000, 760)
DIST = 0.42                                # m: the whole robot fills the frame
MIN_PX = 6                                 # fewer pixels than this is a speck, not a showing cable
CLOSE_N = 12                               # close-ups of this many of the worst cables
ABOVE = "--above" in sys.argv              # judge each cable by the views from level and above only (as it stands on a desk)


def main():
    sys.path.insert(0, str(HERE / "cad"))
    import crab_hd1910 as m
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from checks.pictures import _scene
    Tw = m.world_transforms(m.HOME)
    items, kinds = [], []
    for n in m.order:
        for it in m.links[n].items:
            if it.name in m.LUMPS:
                continue
            items.append((f"{n}/{it.name}", m.item_mesh(n, it), tuple(it.color), n))
            kinds.append("cable" if it.name.startswith(("cable_", "wires_", "plug_")) or "_plug_" in it.name else "part")
    model = _scene(items, Tw)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lo = np.array([model.mesh_vert[:, k].min() for k in range(3)])
    hi = np.array([model.mesh_vert[:, k].max() for k in range(3)])
    look = (lo + hi) / 2
    ren = mujoco.Renderer(model, SIZE[1], SIZE[0])
    names = [it[0] for it in items]
    cable_ids = [k for k, kd in enumerate(kinds) if kd == "cable"]
    seen = {names[k]: [] for k in cable_ids}      # (pixels, view) per cable
    shots = {}
    for el in EL:
        for az in AZ:
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, DIST, az, el
            ren.update_scene(data, camera=cam)
            ren.enable_segmentation_rendering()
            seg = ren.render()[:, :, 0]
            ren.disable_segmentation_rendering()
            counts = np.bincount(seg[seg >= 0].ravel(), minlength=len(items))
            vis = np.isin(seg, cable_ids)
            for k in cable_ids:
                if counts[k] >= MIN_PX:
                    seen[names[k]].append((int(counts[k]), (az, el)))
            shots[(az, el)] = (int(vis.sum()), vis)
    # the camera's scale: pixels per mm at the look-at distance
    fovy = float(model.vis.global_.fovy)
    px_per_mm = SIZE[1] / (2 * DIST * 1000 * np.tan(np.radians(fovy / 2)))
    width_px = 2 * m.CABLE_R * px_per_mm
    report = {}
    for nm, lst in seen.items():
        if ABOVE:
            lst = [e for e in lst if e[1][1] <= 0]
        if not lst:
            continue
        px, view = max(lst)
        report[nm] = {"views": len(lst), "worst_view_az_el": view, "worst_px": px,
                      "shows_mm_est": round(px / max(width_px, 1.0) / (1 if "plug_" not in nm else 2), 1)}
    report = dict(sorted(report.items(), key=lambda kv: -kv[1]["worst_px"]))
    worst = sorted(shots, key=lambda v: -shots[v][0])[:5]
    figs = []
    for v in worst:
        ren.update_scene(data, camera=_cam(mujoco, look, v))
        img = ren.render().copy()
        img[shots[v][1]] = (230, 20, 20)
        figs.append((v, img))
    # close-ups: each of the worst left-side cables in its worst view, the camera on that cable, its pixels red
    close = []
    for nm, r in [kv for kv in report.items() if kv[0].split("/")[0][0] in "Lb"][:CLOSE_N]:
        k = names.index(nm)
        c = (items[k][1].vertices.min(0) + items[k][1].vertices.max(0)) / 2
        cw = (Tw[items[k][3]] @ np.append(c, 1.0))[:3] / 1000
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = cw, 0.14, *r["worst_view_az_el"]
        ren.update_scene(data, camera=cam)
        ren.enable_segmentation_rendering()
        seg = ren.render()[:, :, 0]
        ren.disable_segmentation_rendering()
        ren.update_scene(data, camera=cam)
        img = ren.render().copy()
        img[np.isin(seg, cable_ids)] = (255, 170, 0)
        img[seg == k] = (230, 20, 20)
        close.append((nm, r, img))
    ren.close()
    if close:
        cols = 3
        rows = (len(close) + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(6.4 * cols, 5.0 * rows))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (nm, r, img) in zip(np.ravel(axs), close):
            ax.imshow(img)
            ax.set_title(f"{nm.split('/')[1]} (red; other cables orange)\naz {r['worst_view_az_el'][0]}, el "
                         f"{r['worst_view_az_el'][1]}: ~{r['shows_mm_est']} mm shows", fontsize=11)
        fig.suptitle(f"Holder {m.P['HOLDER']}: where each cable shows most, as built "
                     f"({'views from level and above' if ABOVE else 'all views; el > 0 is from below'})", fontsize=14)
        fig.tight_layout()
        fig.savefig(PICS / f"cable_visibility_{m.P['HOLDER']}_close{'_above' if ABOVE else ''}.png", dpi=70)
    fig, axs = plt.subplots(1, len(figs), figsize=(5.2 * len(figs), 4.4))
    for ax, (v, img) in zip(np.atleast_1d(axs), figs):
        ax.imshow(img); ax.axis("off")
        ax.set_title(f"az {v[0]}, el {v[1]}: {shots[v][0]} cable px", fontsize=11)
    fig.suptitle(f"Holder {m.P['HOLDER']}: visible cable, plug and wire pixels (red), as built, worst five of "
                 f"{len(shots)} views", fontsize=13)
    fig.tight_layout()
    fig.savefig(PICS / f"cable_visibility_{m.P['HOLDER']}.png", dpi=80)
    total = {f"{v[0]},{v[1]}": shots[v][0] for v in shots}
    out = {"px_per_mm": round(px_per_mm, 2), "per_cable": report, "cable_px_per_view": total}
    (PICS / f"cable_visibility_{m.P['HOLDER']}.json").write_text(json.dumps(out, indent=1))
    print(f"{len(report)} of {len(seen)} cable items show in some view; worst views:",
          [(v, shots[v][0]) for v in worst])
    for nm, r in list(report.items())[:25]:
        print(f"  {nm:48s} {r['views']:3d} views, worst {r['worst_px']:5d} px at {r['worst_view_az_el']}, ~{r['shows_mm_est']} mm")


def _cam(mujoco, look, v):
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, DIST, v[0], v[1]
    return cam


if __name__ == "__main__":
    main()
