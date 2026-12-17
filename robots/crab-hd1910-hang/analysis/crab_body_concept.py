"""A crab-shaped body with hanging leg hips (2026-10-20; the user: concept D for the legs frees the shell's middle and
back, so the body can taper from the front instead of being a rectangle). A quick concept on the built
robot (out/mjcf at its standing pose): the legs' yaw servos leave the body and ride in their coxas under it, their horns
bolted under the bottom plate (j0_concepts.py, D); the shell follows the parts that stay inside (the Pi, hub, bus
adapter, battery, UBEC, the arms' yaw servos and the face, measured from out/studio/parts.bin); the legs and arms as
built, the legs' hips moved in to the new yaw axes with their hip-lift axes where they stand now (within 4-7 mm).

    .venv/bin/python robots/crab-hd1910-hang/analysis/crab_body_concept.py   -> out/pictures/crab_body_concept.png
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
# the new outline (the user, 2026-10-20: a crab's shell, widest near the middle, not at the front; straight lines): its
# corners (x, y, radius), front to back, the left side (the right mirrored). The front edge narrows to the face (eyes,
# mics, camera within 32 of the middle), its corners clear the arms' yaw servos and their cables (to 57 at x 63) by 3-4
# mm; widest at x +25 (the user); the sides close in to the hub at the back (52 wide)
OUTLINE = [(83.5, 48.0, 10.0), (60.0, 62.0, 20.0), (25.0, 67.0, 40.0), (-64.0, 50.0, 16.0), (-80.0, 34.0, 10.0)]
OLD = (-85.5, 83.5, 64.0)                     # the built body: x from, x to, half-width
Z_SHELL = (-11.5, 46.0)
HIPS = {"LM": (-4.4, 38.0), "LR": (-53.0, 29.0)}   # the new yaw axes (body frame), right side mirrored: the rear legs'
# hip-lift axes 40 mm out, where they stand now; the middle ones 7 mm further out, 1.2 x as
# far out as the rear ones (the user, 2026-10-20)
TRAY_J1 = (40.0, -14.5)                        # J1 from the yaw axis in the hanging hip: out, down (j0_concepts D)


def smooth_outline(n=60):
    """The outline as a closed curve: the polygon (left side, then the right mirrored) with each corner an arc."""
    left = [(x, y, r) for (x, y, r) in OUTLINE]
    poly = left + [(x, -y, r) for (x, y, r) in reversed(left)]
    V = np.array([(x, y) for x, y, _ in poly])
    pts = []
    k = len(V)
    for i in range(k):
        p, a, b = V[i], V[i - 1], V[(i + 1) % k]
        r = poly[i][2]
        u, w = (a - p) / np.linalg.norm(a - p), (b - p) / np.linalg.norm(b - p)
        half = math.acos(np.clip(u @ w, -1, 1)) / 2
        t = r / math.tan(half)                       # the arc's ends this far from the corner along each side
        c = p + (u + w) / np.linalg.norm(u + w) * (r / math.sin(half))
        s0, s1 = p + u * t, p + w * t
        a0, a1 = math.atan2(*(s0 - c)[::-1]), math.atan2(*(s1 - c)[::-1])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        for f in np.linspace(0, 1, max(4, n // 8)):
            pts.append(c + r * np.array([math.cos(a0 + f * da), math.sin(a0 + f * da)]))
    pts = np.array(pts)
    # anticlockwise for the loft
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    return pts if area > 0 else pts[::-1]


def shell_trimesh():
    """The shell as a loft of the outline: straight up 30 mm, then rounding in to 22 mm inside it at the top."""
    import trimesh
    o = smooth_outline()
    c = o.mean(0)
    rings = []
    for z, inset in ((Z_SHELL[0], 0.0), (Z_SHELL[0] + 30.0, 0.0), (Z_SHELL[1] - 10.0, 8.0), (Z_SHELL[1], 22.0)):
        d = o - c
        r = np.linalg.norm(d, axis=1, keepdims=True)
        ring = c + d * np.clip((r - inset) / r, 0.2, 1.0)
        rings.append(np.c_[ring, np.full(len(ring), z)])
    n = len(o)
    V = np.vstack(rings + [np.array([[c[0], c[1], Z_SHELL[0]], [c[0], c[1], Z_SHELL[1]]])])
    F = []
    for k in range(len(rings) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            F += [[a, b, b + n], [a, b + n, a + n]]
    bot, top = len(V) - 2, len(V) - 1
    for i in range(n):
        F.append([bot, (i + 1) % n, i])
        F.append([top, (len(rings) - 1) * n + i, (len(rings) - 1) * n + (i + 1) % n])
    return trimesh.Trimesh(V, np.array(F), process=True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    import trimesh
    from matplotlib.patches import Circle, Polygon, Rectangle

    root = HERE.parents[1]
    # ---- top view: what stays inside, the new outline against the built one
    P = HERE / "out" / "studio"
    parts = json.load(open(P / "parts.json"))["parts"]
    blob = open(P / "parts.bin", "rb").read()
    m0 = mujoco.MjModel.from_xml_path(str(HERE / "out" / "mjcf" / "crab_hd1910.xml"))
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    org = d0.xpos[m0.body("base_link").id] * 1000
    keep = ("pi", "battery", "hub_board", "bus_adapter", "ubec", "speaker", "face_bracket", "eye_module", "camera",
            "servo_LF_J0", "servo_RF_J0", "mic_0", "mic_1")
    gone = ("servo_LM_J0", "servo_RM_J0", "servo_LR_J0", "servo_RR_J0")
    fig = plt.figure(figsize=(20, 9))
    ax = fig.add_axes((0.02, 0.06, 0.40, 0.86))
    o = smooth_outline()
    ax.add_patch(Rectangle((OLD[0], -OLD[2]), OLD[1] - OLD[0], 2 * OLD[2], fc="none", ec="0.5", ls="--", lw=1.5))
    ax.add_patch(Polygon(o, closed=True, fc="#e8794f", ec="#a8401f", alpha=0.25, lw=2))
    for q in parts:
        nm = q["name"].split("/")[-1]
        if q["body"] != "base_link" or nm not in keep + gone:
            continue
        v = np.frombuffer(blob, np.float32, q["nvert"] * 3, q["offset"]).reshape(-1, 3) - org
        a, b = v.min(0), v.max(0)
        col = "#c33" if nm in gone else "#333"
        ax.add_patch(Rectangle((a[0], a[1]), b[0] - a[0], b[1] - a[1], fc="none", ec=col, lw=1.2,
                               ls=":" if nm in gone else "-"))
        if nm in ("pi", "battery", "hub_board", "bus_adapter", "ubec", "servo_LF_J0", "servo_LM_J0", "servo_LR_J0"):
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, nm.replace("servo_", "").replace("_", " "), ha="center",
                    va="center", fontsize=7, color=col)
    for pre, (x, y) in HIPS.items():
        for s in (1, -1):
            ax.add_patch(Circle((x, s * y), 8.0, fc="#8a8d92", ec="k"))
            ax.add_patch(Rectangle((x - 10, s * y - (9.5 if s > 0 else 24.5)), 20, 34, fc="none", ec="#1f4e9a", ls="--"))
            ax.plot([x], [s * (y + TRAY_J1[0])], "o", color="#1f4e9a")
    def width_at(xq):
        ys = []
        for a, b in zip(o, np.roll(o, -1, axis=0)):
            if (a[0] - xq) * (b[0] - xq) <= 0 and a[0] != b[0]:
                ys.append(a[1] + (b[1] - a[1]) * (xq - a[0]) / (b[0] - a[0]))
        return max(ys) - min(ys)
    widths = {xq: width_at(xq) for xq in (75, 50, 25, 0, -40, -70)}
    ax.set_title("From above (mm). Dashed grey: the body as built, 169 x 128. Orange: the crab-shaped shell. Black: what "
                 "stays inside;\nred dotted: the legs' yaw servos that leave it; blue: their horns (grey), cases hanging "
                 "under the body and hip-lift axes (dots).\nWidth at x = +75, +50, +25, 0, -40, -70: "
                 + ", ".join(f"{w:.0f}" for w in widths.values()) + " mm (128 as built)", fontsize=9, loc="left")
    ax.set_xlim(-100, 100); ax.set_ylim(-80, 80); ax.set_aspect("equal"); ax.grid(alpha=0.15)
    # ---- the robot with the new shell and hanging hips (MuJoCo, standing pose)
    spec = mujoco.MjSpec.from_file(str(HERE / "out" / "mjcf" / "crab_hd1910.xml"))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2000, 2000
    home = json.load(open(HERE / "out" / "tree.json"))["home"]
    base = spec.body("base_link")
    for g in list(base.geoms):
        spec.delete(g)
    out_dir = HERE / "out" / "concept"
    out_dir.mkdir(exist_ok=True)
    shell_trimesh().apply_scale(0.001).export(out_dir / "shell.stl")
    spec.add_mesh(name="concept_shell", file=str(out_dir / "shell.stl"))
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="concept_shell", rgba=(0.93, 0.92, 0.89, 1), contype=0,
                  conaffinity=0, group=1)
    for side, s in (("L", 1), ("R", -1)):
        for pre, (x, y) in HIPS.items():
            hip = spec.body(f"{side}{pre[1]}_hip_link")
            hip.pos = [x / 1000, s * y / 1000, -0.011]
            for g in list(hip.geoms):
                spec.delete(g)
            thigh = spec.body(f"{side}{pre[1]}_thigh_link")
            thigh.pos = [thigh.pos[0], s * TRAY_J1[0] / 1000, TRAY_J1[1] / 1000]
            # the hanging yaw servo (dark) and its tray (orange), in the hip's frame
            hip.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.010, 0.017, 0.0115], pos=[0, s * 0.0075, -0.0145],
                         rgba=(0.16, 0.16, 0.18, 1), contype=0, conaffinity=0, group=1)
            hip.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0232, 0.017, 0.001], pos=[-0.0035, s * 0.0075, -0.0272],
                         rgba=(0.88, 0.45, 0.22, 1), contype=0, conaffinity=0, group=1)
            for xa in (0.0182, -0.0252):
                hip.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0015, 0.024, 0.008],
                             pos=[xa, s * 0.024, -0.020], rgba=(0.88, 0.45, 0.22, 1), contype=0, conaffinity=0, group=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    for j, v in home.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = v
    d.qpos[2] = 0.0935
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 700, 900)
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1
    opt.geomgroup[0] = 0
    m.vis.headlight.ambient[:] = (0.5, 0.5, 0.5)
    m.vis.headlight.diffuse[:] = (0.55, 0.55, 0.55)
    for k, (az, el) in enumerate(((215, -30), (90, -89.9))):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (0.0, 0.0, 0.06)
        cam.distance, cam.azimuth, cam.elevation = (0.55 if k == 0 else 0.48), az, el
        r.update_scene(d, camera=cam, scene_option=opt)
        img = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=cam, scene_option=opt)
        seg = r.render()
        r.disable_segmentation_rendering()
        img[seg[:, :, 0] < 0] = 255
        a2 = fig.add_axes((0.43 + k * 0.29, 0.06, 0.28, 0.86))
        a2.imshow(img); a2.axis("off")
        a2.set_title("the robot standing, legs and arms as built" if k == 0 else "from above", fontsize=10)
    out = HERE / "out" / "pictures" / "crab_body_concept.png"
    fig.savefig(out, dpi=72)
    print(out, widths)


if __name__ == "__main__":
    main()
