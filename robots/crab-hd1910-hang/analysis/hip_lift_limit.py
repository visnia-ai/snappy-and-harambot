"""How far the hip lift (J1) turns before the foot meets the hip, in the original crab and this fork (2026-10-20; the
user asked to see why the fork's J1 stops at -0.75 rad, against -1.375 in the original).

For each knee angle (J2) the lowest J1 at which the middle leg's calf (foot, toe, blade) still clears the hip and the
body, found by bisection on the built parts (out/glb, posed by the MJCF), for both robots. On the same axes, the J1-J2
pairs the original's trained policies use (walk-v4-still walking each command; getup from each start), replayed for a
few seconds in one world each, so the chart shows whether any of them needs what the fork loses. Then pictures of the
contact at the standing knee.

    .venv/bin/python robots/crab-hd1910-hang/analysis/hip_lift_limit.py   -> out/pictures/hip_lift_limit.png, stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import colour, glb_items  # noqa: E402

ROBOTS = [("original", ROOT / "robots/crab-hd1910"), ("fork", HERE)]
LEG = "LM"
SKIP = ("screw", "cable", "wires")


class Leg:
    """One robot's middle leg: the calf's parts against the hip's and the body's, posed by the MJCF."""

    def __init__(self, d: Path):
        import mujoco
        import trimesh
        out = d / "out"
        self.tree = json.loads((out / "tree.json").read_text())
        self.m = mujoco.MjModel.from_xml_path(str(out / "mjcf" / "crab_hd1910.xml"))
        self.d = mujoco.MjData(self.m)
        self.home = self.tree["home"]
        self.items = {n: glb_items(out, n) for n in ("base_link", f"{LEG}_hip_link", f"{LEG}_thigh_link", f"{LEG}_calf_link")}
        self.info = {(it["link"], it["name"]): it for it in self.tree["items"]}
        self.fixed, self.moving = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
        for n in ("base_link", f"{LEG}_hip_link"):
            for k, mesh in self.items[n].items():
                if not k.startswith(SKIP):
                    self.fixed.add_object(f"{n}/{k}", mesh)
        for k, mesh in self.items[f"{LEG}_calf_link"].items():
            if not k.startswith(SKIP):
                self.moving.add_object(f"{LEG}_calf_link/{k}", mesh)
        lk = {l["name"]: l for l in self.tree["links"]}
        self.j1_range = lk[f"{LEG}_thigh_link"]["limit"]
        self.j2_range = lk[f"{LEG}_calf_link"]["limit"]

    def pose(self, j1, j2):
        import mujoco
        q = dict(self.home, **{f"{LEG}_J1_joint": j1, f"{LEG}_J2_joint": j2})
        self.d.qpos[:] = 0
        self.d.qpos[3] = 1.0
        for j, v in q.items():
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jid >= 0:
                self.d.qpos[self.m.jnt_qposadr[jid]] = v
        mujoco.mj_kinematics(self.m, self.d)
        T = {}
        for n in self.items:
            b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
            t = np.eye(4)
            t[:3, :3] = self.d.xmat[b].reshape(3, 3)
            t[:3, 3] = self.d.xpos[b] * 1000
            T[n] = t
        return T

    def hits(self, j1, j2):
        T = self.pose(j1, j2)
        for n in ("base_link", f"{LEG}_hip_link"):
            for k in self.items[n]:
                if not k.startswith(SKIP):
                    self.fixed.set_transform(f"{n}/{k}", T[n])
        for k in self.items[f"{LEG}_calf_link"]:
            if not k.startswith(SKIP):
                self.moving.set_transform(f"{LEG}_calf_link/{k}", T[f"{LEG}_calf_link"])
        hit, names = self.fixed.in_collision_other(self.moving, return_names=True)
        return sorted(names) if hit else []

    def lowest_j1(self, j2):
        """The lowest J1 in the joint's range at which the calf clears the hip and the body (bisection from the
        standing J1 down), with what it meets there."""
        hi = float(self.home[f"{LEG}_J1_joint"])
        lo = float(self.j1_range[0])
        if self.hits(hi, j2):
            return None, self.hits(hi, j2)
        if not self.hits(lo, j2):
            return lo, []
        for _ in range(14):
            mid = (lo + hi) / 2
            if self.hits(mid, j2):
                lo = mid
            else:
                hi = mid
        return hi, self.hits(lo, j2)


def policy_paths():
    """J1-J2 pairs of the middle-left leg used by the original's walk-v4-still (each fixed command) and getup (each
    start), replayed a few seconds each in one world (the policies were trained on the original)."""
    sys.path.insert(0, str(ROOT / "gym"))
    from robogym.evaluate import load_policy, skill_cases
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    robot = load_robot("crab-hd1910", n_variants=1)
    k1, k2 = robot.joints.index(f"{LEG}_J1_joint"), robot.joints.index(f"{LEG}_J2_joint")
    out = {}
    walk = ROOT / "gym/runs/crab-hd1910-walk-v4-still-s0"
    if walk.exists():
        task = load_task("walk-v4-still")
        pol = load_policy(walk / "policy.onnx")
        pts = []
        for cmd in ([0.18, 0, 0], [-0.13, 0, 0], [0, 0.1, 0], [0, -0.1, 0], [0, 0, 1.0], [0, 0, -1.0]):
            env = Env(robot, task, 1, seed=3, evaluate=True)
            obs = env.reset()
            for _ in range(int(4.0 / robot.dt)):
                env.command[:] = cmd
                obs, *_ = env.step(pol(obs))
                q = env.sim.joint_pos[0]
                pts.append((float(q[k1]), float(q[k2])))
            env.close()
        out["walk (walk-v4-still)"] = pts
    gu = ROOT / "gym/runs/crab-hd1910-getup-s0"
    if gu.exists():
        task = load_task("getup")
        pol = load_policy(gu / "policy.onnx")
        pts = []
        for c in skill_cases(robot, task):
            env = Env(robot, task, 1, seed=3, evaluate=True, auto_reset=False)
            obs = env.reset_to(c["qpos"][:1], goal=c["goal"] if c["goal"] is not None else 0)
            for _ in range(int(3.0 / robot.dt)):
                obs, *_ = env.step(pol(obs))
                q = env.sim.joint_pos[0]
                pts.append((float(q[k1]), float(q[k2])))
            env.close()
        out["get up (getup)"] = pts
    return out


def render_contact(leg: Leg, j1, j2, title):
    import mujoco
    T = leg.pose(j1, j2)
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1200, 1200
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    k = 0
    for n, parts in leg.items.items():
        for name, mesh in parts.items():
            if n == "base_link" and not name.startswith(("plate_bottom", "plate", "battery")):
                continue
            it = leg.info.get((n, name)) or {"name": name, "printable": False}
            rgba = list(colour(n, it))
            if name in ("hip_cover", "foot") or name.startswith("toe"):
                rgba = [0.85, 0.12, 0.12, 1.0] if name == "hip_cover" else [0.10, 0.35, 0.85, 1.0]
            v = (mesh.vertices @ T[n][:3, :3].T + T[n][:3, 3]) / 1000
            spec.add_mesh(name=f"m{k}", uservert=v.ravel(), userface=np.asarray(mesh.faces, np.int32).ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=rgba, contype=0, conaffinity=0)
            k += 1
    hip = T[f"{LEG}_hip_link"][:3, 3] / 1000
    c = hip + np.array([0.0, 0.035, -0.04])
    spec.worldbody.add_camera(name="front", pos=[c[0] + 0.5, c[1], c[2]], xyaxes=[0, 1, 0, 0, 0, 1], proj=1, fovy=0.16)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, 520, 520)
    r.update_scene(data, camera="front")
    img = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(data, camera="front")
    seg = r.render()
    img[seg[:, :, 0] < 0] = 255
    return img


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    legs = {name: Leg(d) for name, d in ROBOTS}
    curves = {}
    for name, leg in legs.items():
        j2s = np.linspace(leg.j2_range[0] + 0.02, leg.j2_range[1] - 0.02, 46)
        rows = [(float(j2), *leg.lowest_j1(float(j2))) for j2 in j2s]
        curves[name] = rows
        stand = float(leg.home[f"{LEG}_J2_joint"])
        lo, what = leg.lowest_j1(stand)
        print(f"{name}: standing knee {stand:.3f}: J1 down to {lo if lo is None else round(lo, 3)} "
              f"(range {leg.j1_range}), meets {what[:3]}")
    paths = policy_paths()
    fig = plt.figure(figsize=(18, 6.4))
    ax = fig.add_subplot(1, 3, 1)
    for name, rows in curves.items():
        xs = [r[0] for r in rows if r[1] is not None]
        ys = [r[1] for r in rows if r[1] is not None]
        ax.plot(xs, ys, "-", lw=2.2, color={"original": "#7a8794", "fork": "#d2452b"}[name],
                label=f"{name}: lowest J1 before the calf meets something")
    for (label, pts), col in zip(paths.items(), ("#2b6cd2", "#2ba36b")):
        if pts:
            p = np.array(pts)
            ax.plot(p[:, 1], p[:, 0], ".", ms=2.5, color=col, alpha=0.5, label=f"original's policy: {label}")
    stand = legs["fork"].home
    ax.axvline(stand[f"{LEG}_J2_joint"], color="k", lw=0.8, ls=":")
    ax.text(stand[f"{LEG}_J2_joint"] + 0.04, ax.get_ylim()[0] + 0.05, "standing knee", fontsize=8)
    ax.set_xlabel("knee J2 (rad)")
    ax.set_ylabel("hip lift J1 (rad); below a line the calf touches")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"{LEG} leg: how far the hip lift goes down at each knee angle", fontsize=10)
    for i, name in enumerate(("original", "fork")):
        leg = legs[name]
        lo, what = leg.lowest_j1(float(leg.home[f"{LEG}_J2_joint"]))
        img = render_contact(leg, (lo or leg.j1_range[0]) - 0.0, float(leg.home[f"{LEG}_J2_joint"]), name)
        a = fig.add_subplot(1, 3, 2 + i)
        a.imshow(img)
        a.set_axis_off()
        a.set_title(f"{name}: J1 {lo:.2f} at the standing knee, from the front\n"
                    f"(red: the hip cover; blue: the foot){'; meets: ' + ', '.join(sorted({w for p in what for w in p}))[:90] if what else ''}",
                    fontsize=9)
    fig.tight_layout()
    pic = HERE / "out" / "pictures" / "hip_lift_limit.png"
    fig.savefig(pic, dpi=72)
    for label, pts in paths.items():
        p = np.array(pts)
        fork = curves["fork"]
        j2s = np.array([r[0] for r in fork if r[1] is not None])
        j1s = np.array([r[1] for r in fork if r[1] is not None])
        blocked = p[:, 0] < np.interp(p[:, 1], j2s, j1s) if len(p) else np.array([])
        print(f"{label}: J1 {p[:, 0].min():.2f}..{p[:, 0].max():.2f}, J2 {p[:, 1].min():.2f}..{p[:, 1].max():.2f}; "
              f"{blocked.mean() * 100:.1f} % of its time where the fork's calf would touch")
    print(pic)


if __name__ == "__main__":
    main()
