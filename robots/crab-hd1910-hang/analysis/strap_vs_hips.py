"""Does the battery's hook-and-loop strap, where it runs under the bottom plate between its two slots, meet the hanging
hips as they yaw? (2026-10-20; the user asked to see it.) The strap is not drawn in the CAD, only its slots (x 12..27 mm,
|y| 19.5..22, `cad/crab_hd1910.py`), so it is modelled here as a band under the plate between them, STRAP_T thick (an
estimate for one layer of hook-and-loop tape; where its ends overlap it is about twice that). Each hip (all four legs)
swept over its yaw range, every part of its link against the band: the least clearance and where; then a picture from
below and one from the side.

    .venv/bin/python robots/crab-hd1910-hang/analysis/strap_vs_hips.py   -> out/pictures/strap_vs_hips.png, stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import colour, glb_items  # noqa: E402

SLOT_X = tuple(float(v) for v in __import__("os").environ.get("STRAP_X", "12,27").split(","))   # the slots as built; STRAP_X to try others
SLOT_Y = (19.5, 22.0)               # BAT[1] / 2 + 1.0 .. + 3.5, BAT = 70 x 37 x 19
STRAP_T = 1.5                       # mm, one layer (estimate)
LEGS = ("LM", "LR", "RM", "RR")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    import trimesh
    out = HERE / "out"
    tree = json.loads((out / "tree.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(out / "mjcf" / "crab_hd1910.xml"))
    d = mujoco.MjData(m)
    plate = glb_items(out, "base_link")["plate_bottom"]
    v = plate.vertices
    near = v[(v[:, 0] > SLOT_X[0]) & (v[:, 0] < SLOT_X[1]) & (np.abs(v[:, 1]) < SLOT_Y[0])]
    z_under = float(near[:, 2].min())
    band = trimesh.creation.box(bounds=[[SLOT_X[0], -SLOT_Y[1], z_under - STRAP_T], [SLOT_X[1], SLOT_Y[1], z_under]])
    strap = trimesh.collision.CollisionManager()
    strap.add_object("strap", band)
    lk = {l["name"]: l for l in tree["links"]}
    rows, poses = {}, {}
    for leg in LEGS:
        hip = f"{leg}_hip_link"
        parts = {k: p for k, p in glb_items(out, hip).items() if not k.startswith("cable")}
        lo, hi = lk[hip]["limit"]
        best = (1e9, None, None)
        for yaw in np.linspace(lo, hi, 61):
            q = dict(tree["home"], **{f"{leg}_J0_joint": float(yaw)})
            d.qpos[:] = 0
            d.qpos[3] = 1.0
            for j, val in q.items():
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                if jid >= 0:
                    d.qpos[m.jnt_qposadr[jid]] = val
            mujoco.mj_kinematics(m, d)
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hip)
            T = np.eye(4)
            T[:3, :3] = d.xmat[b].reshape(3, 3)
            T[:3, 3] = d.xpos[b] * 1000
            for k, p in parts.items():
                dist, names = strap.min_distance_single(p, transform=T, return_name=True)
                if dist < best[0]:
                    best = (dist, float(yaw), k)
            poses.setdefault(leg, []).append((float(yaw), T))
        rows[leg] = best
        print(f"{leg}: yaw {lo:.3f}..{hi:.3f}; least clearance to the strap {best[0]:.1f} mm ({best[2]}, at yaw {best[1]:.2f})")
    # pictures: rendered parts at each middle hip's closest yaw (the rear ones at home), from below and from the front
    def scene(cams):
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1400, 1400
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        info = {(it["link"], it["name"]): it for it in tree["items"]}
        q = dict(tree["home"], **{f"{leg}_J0_joint": rows[leg][1] for leg in ("LM", "RM")})
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        for j, val in q.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jid >= 0:
                d.qpos[m.jnt_qposadr[jid]] = val
        mujoco.mj_kinematics(m, d)
        k = 0
        for n in ["base_link"] + [f"{leg}_hip_link" for leg in LEGS]:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
            R, t = d.xmat[b].reshape(3, 3), d.xpos[b] * 1000
            for name, mesh in glb_items(out, n).items():
                if n == "base_link" and name not in ("plate_bottom", "battery"):
                    continue
                it = info.get((n, name)) or {"name": name, "printable": False}
                rgba = list(colour(n, it))
                if name == "plate_bottom":
                    rgba = [0.80, 0.82, 0.85, 0.55]
                if name == "coxa_bracket":
                    rgba = [0.85, 0.30, 0.15, 1.0]
                v = (mesh.vertices @ R.T + t) / 1000
                spec.add_mesh(name=f"m{k}", uservert=v.ravel(), userface=np.asarray(mesh.faces, np.int32).ravel(),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=rgba, contype=0,
                                        conaffinity=0)
                k += 1
        c = (np.array(band.bounds[0]) + np.array(band.bounds[1])) / 2 / 1000
        h = (np.array(band.bounds[1]) - np.array(band.bounds[0])) / 2 / 1000
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(h), pos=list(c), rgba=[0.95, 0.72, 0.0, 1.0],
                                contype=0, conaffinity=0)
        for name, kw in cams.items():
            spec.worldbody.add_camera(name=name, **kw)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        r = mujoco.Renderer(model, 560, 560)
        imgs = {}
        for name in cams:
            r.update_scene(data, camera=name)
            img = r.render().copy()
            r.enable_segmentation_rendering()
            r.update_scene(data, camera=name)
            seg = r.render()
            r.disable_segmentation_rendering()
            img[seg[:, :, 0] < 0] = 255
            imgs[name] = img
        return imgs
    zc = (z_under - 3) / 1000
    imgs = scene({"below": dict(pos=[-0.02, 0, -1.0], xyaxes=[0, 1, 0, 1, 0, 0], proj=1, fovy=0.19),
                  "front": dict(pos=[1.0, 0.024, zc], xyaxes=[0, 1, 0, 0, 0, 1], proj=1, fovy=0.03)})
    fig, axs = plt.subplots(1, 2, figsize=(15, 7.6))
    axs[0].imshow(imgs["below"])
    axs[0].set_title("From below, front up: the strap (yellow), the hip trays (red),\nthe middle ones at their closest yaw",
                     fontsize=10)
    axs[1].imshow(imgs["front"])
    axs[1].set_title(f"From the front, 30 mm across: the plate (grey), the strap (yellow),\nthe left middle tray "
                     f"(red) under it at yaw {rows['LM'][1]:.2f}: {rows['LM'][0]:.1f} mm apart", fontsize=10)
    for a in axs:
        a.set_axis_off()
    fig.suptitle(f"Battery strap ({STRAP_T} mm, slots at x {SLOT_X[0]:.0f}..{SLOT_X[1]:.0f}) against the hanging hips, least "
                 "clearance over each yaw range: " + ", ".join(f"{k} {v[0]:.1f} mm" for k, v in rows.items()), fontsize=11,
                 y=0.995)
    fig.tight_layout()
    pic = out / "pictures" / ("strap_vs_hips.png" if SLOT_X == (12.0, 27.0) else f"strap_vs_hips_x{SLOT_X[0]:.0f}-{SLOT_X[1]:.0f}.png")
    fig.savefig(pic, dpi=72)
    print(pic)


if __name__ == "__main__":
    main()
