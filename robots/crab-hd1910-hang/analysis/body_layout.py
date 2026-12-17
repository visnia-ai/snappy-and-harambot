"""The body's layout from below and from above (2026-10-21; the user's review: the battery at the back and the hub in
front of it with its sockets on its side edges, the middle legs' cable openings behind their hips, the shoulder plates
trimmed, the plate's windows symmetric). From below with the bottom plate see-through; from above with the shell, the
face and the top plate hidden, so the battery, the hub and its cables show. The legs and arms at their standing pose.

    .venv/bin/python robots/crab-hd1910-hang/analysis/body_layout.py   -> out/pictures/body_layout.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import colour, glb_items  # noqa: E402

LINKS = ("base_link", "LM_hip_link", "LR_hip_link", "RM_hip_link", "RR_hip_link", "LF_shoulder_link", "RF_shoulder_link")
HIDE_ABOVE = ("GLTF", "wiring_body", "shell", "face", "plate_top", "pi", "bonnet", "ubec", "bus_adapter", "eye", "camera", "speaker", "imu", "amp",
              "mic", "spk", "posts", "shell_")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    out = HERE / "out"
    tree = json.loads((out / "tree.json").read_text())
    info = {(it["link"], it["name"]): it for it in tree["items"]}
    m0 = mujoco.MjModel.from_xml_path(str(out / "mjcf" / "crab_hd1910.xml"))
    d0 = mujoco.MjData(m0)
    for j, v in tree["home"].items():
        jid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, j)
        if jid >= 0:
            d0.qpos[m0.jnt_qposadr[jid]] = v
    d0.qpos[3] = 1.0
    mujoco.mj_kinematics(m0, d0)
    imgs = {}
    for view in ("below", "above"):
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1400, 1400
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        k = 0
        for n in LINKS:
            b = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, n)
            R, t = d0.xmat[b].reshape(3, 3), d0.xpos[b] * 1000
            for name, mesh in glb_items(out, n).items():
                if view == "above" and n == "base_link" and (name.startswith(HIDE_ABOVE)
                                                             or float(mesh.vertices[:, 2].min()) > 12.5):   # (the body's frame)
                    continue                             # the shell, the face and all on or above the top plate
                it = info.get((n, name)) or {"name": name, "printable": False}
                rgba = list(colour(n, it))
                if name == "plate_bottom":
                    rgba = [0.35, 0.50, 0.85, 0.55 if view == "below" else 1.0]
                if name == "battery":
                    rgba = [0.25, 0.62, 0.35, 1.0]
                if name == "hub_board":
                    rgba = [0.85, 0.72, 0.40, 1.0]
                v = (mesh.vertices @ R.T + t) / 1000
                spec.add_mesh(name=f"m{k}", uservert=v.ravel(), userface=np.asarray(mesh.faces, np.int32).ravel(),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=rgba, contype=0,
                                        conaffinity=0)
                k += 1
        if view == "below":
            spec.worldbody.add_camera(name="v", pos=[0, 0, -1.0], xyaxes=[0, 1, 0, 1, 0, 0], proj=1, fovy=0.2)   # up
        else:
            spec.worldbody.add_camera(name="v", pos=[0, 0, 1.0], xyaxes=[0, -1, 0, 1, 0, 0], proj=1, fovy=0.2)   # down
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        r = mujoco.Renderer(model, 700, 700)
        r.update_scene(data, camera="v")
        img = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(data, camera="v")
        seg = r.render()
        img[seg[:, :, 0] < 0] = 255
        imgs[view] = img
    fig, axs = plt.subplots(1, 2, figsize=(16, 8.2))
    axs[0].imshow(imgs["below"])
    axs[0].set_title("From below, front up (the bottom plate see-through): the hips' trays, the shoulder plates, the "
                     "cable openings", fontsize=10)
    axs[1].imshow(imgs["above"])
    axs[1].set_title("From above, front up (shell, face and top plate hidden): the battery (green) at the back, the hub "
                     "(tan) in front with its six side sockets", fontsize=10)
    for a in axs:
        a.set_axis_off()
    fig.tight_layout()
    pic = out / "pictures" / "body_layout.png"
    fig.savefig(pic, dpi=72)
    print(pic)


if __name__ == "__main__":
    main()
