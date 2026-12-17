"""What stops the middle leg turning further forward (2026-10-20; the user could not see it in Studio). The left middle
leg's yaw (LM_J0) swept from its standing angle past the build's stop, the rest of the robot in its standing pose: at
every step the leg's parts are tested against every other part (out/glb, posed by the MJCF), and whatever touches is
drawn red and named. Three views: from above, from the front (along -x), and close up from the front-left, the shell
see-through there. Writes an animation and a still at the first contact.

    .venv/bin/python robots/crab-hd1910-hang/analysis/mid_yaw_blocker.py
        -> out/pictures/mid_yaw_blocker.gif, out/pictures/mid_yaw_blocker.png, the contact on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import colour, glb_items  # noqa: E402

OUT = HERE / "out"
LEG = ("LM_hip_link", "LM_thigh_link", "LM_calf_link")
OWN = ("LM_J0", "cable_LM", "hub_plug_LM", "plug_LM")     # its own horn, disc and cable in the body: they turn with it
SKIP = ("screws", "wiring_body")
W, H = 560, 440


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    import trimesh
    from PIL import Image
    tree = json.loads((OUT / "tree.json").read_text())
    links = [l["name"] for l in tree["links"]]
    info = {(it["link"], it["name"]): it for it in tree["items"]}
    m0 = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_hd1910.xml"))
    d0 = mujoco.MjData(m0)
    home = tree["home"]
    lo_range = [l["limit"] for l in tree["links"] if l["name"] == "LM_hip_link"][0]
    stop = json.loads((OUT / "summary.json").read_text())["safe_range"]["LM_J0_joint"]["safe"][0]

    def poses(yaw):
        d0.qpos[:] = 0
        d0.qpos[3] = 1.0
        for j, v in dict(home, LM_J0_joint=yaw).items():
            jid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jid >= 0:
                d0.qpos[m0.jnt_qposadr[jid]] = v
        mujoco.mj_kinematics(m0, d0)
        T = {}
        for n in links:
            b = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, n)
            t = np.eye(4)
            t[:3, :3] = d0.xmat[b].reshape(3, 3)
            t[:3, 3] = d0.xpos[b] * 1000
            T[n] = t
        return T

    # the scene: every part a geom; the leg's on mocap bodies that move with the yaw
    parts = {n: {k: v for k, v in glb_items(OUT, n).items() if not k.startswith(SKIP)} for n in links}
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1600
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.worldbody.add_light(pos=[0.2, 0.3, 0.6], dir=[-0.3, -0.4, -1], diffuse=[0.35, 0.35, 0.35])
    T0 = poses(home["LM_J0_joint"])
    geoms, k = {}, 0
    for n in links:
        if n in LEG:
            body = spec.worldbody.add_body(name=n, mocap=True)
        else:
            body = spec.worldbody
        for name, mesh in parts[n].items():
            v = mesh.vertices if n in LEG else mesh.vertices @ T0[n][:3, :3].T + T0[n][:3, 3]
            spec.add_mesh(name=f"m{k}", uservert=(v / 1000).ravel(), userface=np.asarray(mesh.faces, np.int32).ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            it = info.get((n, name)) or {"name": name, "printable": False}
            rgba = list(colour(n, it))
            if n in LEG and it.get("printable"):
                rgba = [0.30, 0.55, 0.85, 1.0]                      # the moving leg's printed parts blue
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=rgba, contype=0, conaffinity=0,
                              name=f"g{k}")
            geoms[(n, name)] = (f"g{k}", rgba)
            k += 1
    marker = spec.worldbody.add_body(name="marker", mocap=True)
    marker.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.006, 0, 0], rgba=[1, 0, 0, 0.85], contype=0, conaffinity=0)
    hip = T0["LM_hip_link"][:3, 3] / 1000
    c = np.array([0.030, 0.070, -0.012])                   # about where the thigh meets the shell (body frame, m)
    spec.worldbody.add_camera(name="above", pos=[c[0], c[1], 1.0], xyaxes=[0, -1, 0, 1, 0, 0], proj=1, fovy=0.13)
    cc = np.array([0.0345, 0.0633, -0.0115])                  # the contact (found below; body frame, m)
    e = cc + np.array([0.06, 0.075, 0.075])
    f_ = (cc - e) / np.linalg.norm(cc - e)
    xa = np.cross(f_, [0, 0, 1.0])
    xa /= np.linalg.norm(xa)
    spec.worldbody.add_camera(name="close", pos=list(e), xyaxes=list(xa) + list(np.cross(xa, f_)), fovy=40)
    model = spec.compile()
    data = mujoco.MjData(model)
    gid = {key: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for key, (g, _) in geoms.items()}
    shell_ids = [gid[(n, nm)] for (n, nm) in gid if n == "base_link" and nm.startswith(("shell", "face"))]
    arm_ids = [gid[(n, nm)] for (n, nm) in gid if n.startswith("LF_")]

    # collisions: the leg against everything else
    leg_m, rest_m = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
    for n in links:
        for name, mesh in parts[n].items():
            if n in LEG:
                leg_m.add_object(f"{n}/{name}", mesh)
            elif not (n == "base_link" and name.startswith(OWN)):
                rest_m.add_object(f"{n}/{name}", mesh, transform=T0[n])

    def contact(T):
        for n in LEG:
            for name in parts[n]:
                leg_m.set_transform(f"{n}/{name}", T[n])
        hit, cdata = leg_m.in_collision_other(rest_m, return_data=True)
        if not hit:
            return [], None
        pairs = sorted({tuple(sorted(c_.names)) for c_ in cdata})
        pts = np.array([c_.point for c_ in cdata])
        return pairs, pts.mean(0)

    r = mujoco.Renderer(model, H, W)
    # find the first contact before drawing, so every frame can show the touching corner's path
    yaws = list(np.round(np.arange(home["LM_J0_joint"], -0.80, -0.0125), 4))
    first = None
    for yaw in yaws:
        pairs, pt = contact(poses(float(yaw)))
        if pairs:
            first = (float(yaw), pairs, pt)
            break
    th = "LM_thigh_link"
    Tf = poses(first[0])
    corner = np.linalg.inv(Tf[th]) @ np.r_[first[2], 1.0]          # the contact point, fixed on the thigh
    path = np.array([(poses(float(y))[th] @ corner)[:3] for y in yaws])
    shell = parts["base_link"]["shell_dome"].copy()
    shell.apply_transform(T0["base_link"])
    z_cut = float(shell.bounds[0][2])                               # the shell's bottom rim (the contact is on it)
    rim = shell.vertices[np.abs(shell.vertices[:, 2] - z_cut) < 0.6]   # its tessellated rim: the outer and inner edges
    plate = parts["base_link"]["plate_bottom"].copy()
    plate.apply_transform(T0["base_link"])
    pseg = trimesh.intersections.mesh_plane(plate, [0, 0, 1.0], [0, 0, float(plate.bounds[0][2]) + 0.5])
    hip_xy = T0["LM_hip_link"][:3, 3][:2]
    frames = []
    yaws = list(np.round(np.arange(home["LM_J0_joint"], -0.80, -0.0125), 4))
    for yaw in yaws:
        T = poses(float(yaw))
        pairs, pt = contact(T)
        for i, n in enumerate(LEG):
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
            mid = model.body_mocapid[b]
            data.mocap_pos[mid] = T[n][:3, 3] / 1000
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, T[n][:3, :3].ravel())
            data.mocap_quat[mid] = q
        mk = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "marker")]
        data.mocap_pos[mk] = (pt / 1000) if pt is not None else [0, 0, -1]
        touching = {p for pair in pairs for p in pair}
        for (n, nm), g in gid.items():
            base = geoms[(n, nm)][1]
            model.geom_rgba[g] = [0.92, 0.10, 0.10, 1.0] if (f"{n}/{nm}" in touching and n in LEG) else base
        mujoco.mj_forward(model, data)
        views = []
        for cam in ("above", "close"):
            for g in shell_ids:                                 # the shell see-through, so the contact shows
                model.geom_rgba[g][3] = 0.55
            if cam == "close":
                for g in arm_ids:                               # the left arm hidden: it stands in front
                    model.geom_rgba[g][3] = 0.0
            r.update_scene(data, camera=cam)
            img = r.render().copy()
            r.enable_segmentation_rendering()
            r.update_scene(data, camera=cam)
            seg = r.render()
            r.disable_segmentation_rendering()
            img[seg[:, :, 0] < 0] = 255
            views.append(img)
            for g in shell_ids + arm_ids:
                model.geom_rgba[g][3] = geoms[next(kk for kk, v in gid.items() if v == g)][1][3]
        fig, axs = plt.subplots(1, 3, figsize=(17, 5.8))
        for a, img, title in zip(axs, views, ("from above, front up (shell see-through)",
                                               "close up from outside and above (left arm hidden)")):
            a.imshow(img)
            a.set_axis_off()
            a.set_title(title, fontsize=10)
        a = axs[2]
        a.plot(rim[:, 1], rim[:, 0], ".", ms=2.5, color="#555")
        a.plot(path[:, 1], path[:, 0], "--", color="#2b6cd2", lw=1.4)
        i = yaws.index(yaw)
        a.plot(path[i, 1], path[i, 0], "o", ms=9, color="#d2202a" if pairs else "#2b6cd2")
        a.plot(hip_xy[1], hip_xy[0], "+", ms=12, color="k")
        a.annotate("middle hip's yaw axis", (hip_xy[1], hip_xy[0]), xytext=(6, -14), textcoords="offset points", fontsize=8)
        a.set_xlim(110, -5)
        a.set_ylim(-25, 100)
        a.set_aspect("equal")
        a.grid(alpha=0.25)
        a.set_xlabel("y (mm, left +)")
        a.set_ylabel("x (mm, forward +)")
        a.set_title(f"Top view: the shell's bottom rim (grey dots, z {z_cut:.1f} mm) and the path (blue) of the thigh\n"
                    f"plate's corner that hits it (z {first[2][2]:.1f}) as the leg turns forward; red: touching",
                    fontsize=10)
        state = ("touching: " + "; ".join(f"{a.split('/')[1]} <-> {b.split('/')[1]}" for a, b in pairs[:2])) if pairs else "clear"
        fig.suptitle(f"Left middle leg yaw {np.degrees(yaw):+.0f} deg ({yaw:+.3f} rad); the build stops it at "
                     f"{np.degrees(stop):+.0f} deg; {state}", fontsize=12, color="#b00" if pairs else "#111", y=0.995)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
        if first is not None and abs(yaw - first[0]) < 1e-9:
            fig.savefig(OUT / "pictures" / "mid_yaw_blocker.png", dpi=80)
        plt.close(fig)
    frames[0].save(OUT / "pictures" / "mid_yaw_blocker.gif", save_all=True, append_images=frames[1:] + [frames[-1]] * 6,
                   duration=120, loop=0)
    if first:
        y, pairs, pt = first
        print(f"first contact at yaw {y:+.4f} rad ({np.degrees(y):+.1f} deg): {pairs[:4]} at {np.round(pt, 1).tolist()} (body frame, mm)")
    print(OUT / "pictures" / "mid_yaw_blocker.gif")


if __name__ == "__main__":
    main()
