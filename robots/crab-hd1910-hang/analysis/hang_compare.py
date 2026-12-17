"""The original HD-1910 crab (robots/crab-hd1910, legs' yaw servos in the body) and this fork (hanging hips, crab-shell
body) side by side, 2026-10-20: each in its standing pose, in its own colours, at one scale (orthographic: from above,
from the side, from the front) and from the front-left above; the numbers from each build's summary.json.

    .venv/bin/python robots/crab-hd1910-hang/analysis/hang_compare.py   (after a build of each)
        -> out/pictures/hang_compare.png, a table on stdout
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ROBOTS = [("Original: yaw servos in the body", ROOT / "robots/crab-hd1910"),
          ("This fork: hanging hips, crab shell", HERE)]
SCALE = 0.36                     # m across an orthographic picture's height
W, H = 760, 560


def colour(link, item):
    """Printed parts in their print colours (2026-10-21, red and black: cad/crab_hd1910.py's C); bought parts by kind."""
    n = item["name"]
    if item["printable"]:
        if n in ("thigh_plates", "forearm_plates", "plate_top", "plate_bottom", "shell_face") or n in (
                "foot", "claw_pad", "finger_cap", "grip_strip"):
            return (0.10, 0.10, 0.11, 1.0)                    # Black PLA, the visor, the TPU parts
        return (0.76, 0.18, 0.12, 1.0)                        # Red PLA
    if "cable" in n or "wires" in n:
        return (0.05, 0.05, 0.05, 1.0)
    if "screw" in n or "insert" in n:
        return (0.62, 0.62, 0.64, 1.0)
    if "servo" in n or "_J" in n:
        return (0.18, 0.19, 0.21, 1.0)
    if "pad" in n or "toe" in n or "foot" in n:
        return (0.25, 0.25, 0.27, 1.0)
    return (0.30, 0.52, 0.36, 1.0)                           # boards, cells and the rest of the electronics


def glb_items(out, link):
    """{item name: mesh in the link's frame, mm} from the build's GLB (its geometry names are the items', numbered)."""
    import re
    import trimesh
    sc = trimesh.load(out / "glb" / f"{link}.glb")
    parts = {}
    for node in sc.graph.nodes_geometry:
        T, g = sc.graph[node]
        m = sc.geometry[g].copy()
        m.apply_transform(T)
        parts.setdefault(re.sub(r"_\d+$", "", g), []).append(m)
    Y_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # glTF is y up: back to z up
    scale = 1000.0 if max(np.ptp(np.vstack([m.vertices for ms in parts.values() for m in ms]), axis=0)) < 1.0 else 1.0
    return {k: trimesh.util.concatenate(v).apply_transform(Y_UP).apply_scale(scale) for k, v in parts.items()}


def render(out):
    import mujoco
    tree = json.loads((out / "tree.json").read_text())
    m0 = mujoco.MjModel.from_xml_path(str(out / "mjcf" / "crab_hd1910.xml"))
    d0 = mujoco.MjData(m0)
    for j, v in tree["home"].items():
        jid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, j)
        if jid >= 0:
            d0.qpos[m0.jnt_qposadr[jid]] = v
    mujoco.mj_forward(m0, d0)
    info = {(it["link"], it["name"]): it for it in tree["items"]}
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2000, 2000
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.worldbody.add_light(pos=[0.3, -0.3, 0.6], dir=[-0.4, 0.4, -1], diffuse=[0.35, 0.35, 0.35])
    meshes = []
    for lk in tree["links"]:
        b = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, lk["name"])
        R, t = d0.xmat[b].reshape(3, 3), d0.xpos[b] * 1000
        for name, mesh in glb_items(out, lk["name"]).items():
            it = info.get((lk["name"], name)) or next((v for (l_, n_), v in info.items() if l_ == lk["name"]
                                                       and name.startswith(n_)), {"name": name, "printable": False})
            meshes.append((mesh.vertices @ R.T + t, mesh.faces, colour(lk["name"], it)))
    lo = min(float(v[:, 2].min()) for v, _, _ in meshes)
    for k, (v, f, rgba) in enumerate(meshes):
        v = (v - [0, 0, lo]) / 1000
        spec.add_mesh(name=f"m{k}", uservert=v.ravel(), userface=np.asarray(f, np.int32).ravel(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=list(rgba), contype=0,
                                conaffinity=0)
    zc = SCALE / 2 - 0.05
    spec.worldbody.add_camera(name="top", pos=[0.02, 0, 2.0], quat=[1, 0, 0, 0], proj=1, fovy=SCALE)
    spec.worldbody.add_camera(name="side", pos=[0.02, -2.0, zc], xyaxes=[1, 0, 0, 0, 0, 1], proj=1, fovy=SCALE)
    spec.worldbody.add_camera(name="front", pos=[2.0, 0, zc], xyaxes=[0, 1, 0, 0, 0, 1], proj=1, fovy=SCALE)
    e = np.array([0.40, 0.30, 0.28])
    f = -e / np.linalg.norm(e)
    xa = np.cross(f, [0, 0, 1.0])
    xa /= np.linalg.norm(xa)
    spec.worldbody.add_camera(name="three", pos=list(e + [0, 0, 0.03]), xyaxes=list(xa) + list(np.cross(xa, f)), fovy=36)
    e = np.array([0.30, 0.34, -0.16])                       # from below, front left: the hips
    f = (np.array([0, 0, 0.06]) - e) / np.linalg.norm(np.array([0, 0, 0.06]) - e)
    xa = np.cross(f, [0, 0, 1.0])
    xa /= np.linalg.norm(xa)
    spec.worldbody.add_camera(name="below", pos=list(e + [0, 0, 0.06]), xyaxes=list(xa) + list(np.cross(xa, f)), fovy=40)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    imgs = {}
    for cam in ("top", "side", "front", "three", "below"):
        r.update_scene(d, camera=cam)
        img = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=cam)
        seg = r.render()
        r.disable_segmentation_rendering()
        img[seg[:, :, 0] < 0] = 255
        imgs[cam] = img
    return imgs


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, pics = [], []
    for label, d in ROBOTS:
        s = json.loads((d / "out" / "summary.json").read_text())
        st = s["stance"]
        rows.append({"robot": label, "mass_g": s["total_g"], "printed_g": s["mass_by_kind_g"]["printed"],
                     "length_mm": s["size_mm"]["length"], "width_mm": s["size_mm"]["width"],
                     "height_mm": s["size_mm"]["height"], "body_mm": "x".join(str(round(v)) for v in s["size_mm"]["body"]),
                     "body_plate_clearance_mm": s["ground_clearance_mm"]["body_plate"],
                     "lowest_body_mm": s["ground_clearance_mm"]["lowest_body_or_shoulder"],
                     "six_worst_%": round(100 * st["six"]["worst_share_of_6v_rating"]),
                     "tripod_worst_%": round(100 * max(st[k]["worst_share_of_6v_rating"] for k in st if k.startswith("tripod"))),
                     "tripod_worst_joint": max((st[k] for k in st if k.startswith("tripod")),
                                               key=lambda v: v["worst_share_of_6v_rating"])["worst_joint"]})
        pics.append(render(d / "out"))
    fig, axs = plt.subplots(2, 5, figsize=(30, 9.6))
    titles = {"top": "from above (front to the right)", "side": "from the right side", "front": "from the front",
              "three": "front left, above", "below": "front left, below"}
    for r_, (row, imgs) in enumerate(zip(rows, pics)):
        for c, cam in enumerate(("top", "side", "front", "three", "below")):
            ax = axs[r_, c]
            ax.imshow(imgs[cam])
            ax.set_axis_off()
            ax.set_title(f"{row['robot']}: {titles[cam]}" if c == 0 else titles[cam], fontsize=11)
        px = H / (SCALE * 1000)
        axs[r_, 1].plot([30, 30 + 100 * px], [H - 25, H - 25], "k-", lw=3)
        axs[r_, 1].text(30, H - 36, "100 mm", fontsize=9)
    fig.suptitle("HD-1910 crab: the original (top row) and the hanging-hip fork (bottom row), standing; the first three "
                 "views orthographic at one scale", fontsize=12)
    fig.tight_layout()
    pic = HERE / "out" / "pictures" / "hang_compare.png"
    fig.savefig(pic, dpi=70)
    keys = [k for k in rows[0] if k != "robot"]
    print(f"{'':26s}" + "".join(f"{r['robot'][:30]:>34s}" for r in rows))
    for k in keys:
        print(f"{k:26s}" + "".join(f"{str(r[k]):>34s}" for r in rows))
    print(pic)


if __name__ == "__main__":
    main()
