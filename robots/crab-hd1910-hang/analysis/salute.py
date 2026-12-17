"""An army salute for crab-hd1910-hang (2026-10-21, the user: "claw to face then extend forward"), as a robogym
reference motion: standing in the claws-down walk stance (the robot's standing pose), the right claw rises to the face
(a salute), holds, extends straight forward, holds, and returns; the other joints stay at home.

1. Two poses of the right arm (J0..J3; the finger J4 closed) by a grid search over the arm's range, the robot standing:
   - salute: the claw at the right brow (its nearest point to a point just in front of the right eye's top, at most
     SALUTE_NEAR away), standing up (taller than it is deep), every point of it in front of the shell's face, the elbow
     out; the closest such;
   - forward: the palm straight ahead of the shoulder (within FWD_SIDE sideways, FWD_DROP..FWD_RISE of its height), the
     claw clear of the floor; the furthest forward such;
   each without any clash between the arm's meshes and the rest of the robot (out/glb; as raised_arms.py).
2. A timeline of joint targets between them (smoothstep in joint space, each leg checked for clashes at 40 samples):
   stand 0.5 s, raise 1.1 s, hold 1.0 s, extend 0.9 s, hold 1.0 s, return 1.1 s, stand 0.4 s: 6.0 s. A move whose
   straight path clashes moves the elbow and wrist (J2, J3) first, then the shoulder (J0, J1), or the other way round,
   whichever is clear.
3. Played through robogym's own sim and servo model (one world, nominal robot): body tilt, the base's drift, the feet
   down, servo torque; the motion is saved as reference "salute" (qpos at the control rate, stamped with the model's
   hash): out/salute_reference.npz and the bundle's copy; out/salute.json; out/pictures/salute_reference.mp4.

    .venv/bin/python robots/crab-hd1910-hang/analysis/salute.py
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(HERE / "analysis"))
sys.path.insert(0, str(REPO / "gym"))
from hang_compare import glb_items  # noqa: E402

ARM = ["RF_upper_arm_link", "RF_forearm_link", "RF_palm_link", "RF_finger_link"]
CLAW = ["RF_palm_link", "RF_finger_link"]
J = ["RF_J0_joint", "RF_J1_joint", "RF_J2_joint", "RF_J3_joint"]
GRID = {"RF_J0_joint": np.radians(np.arange(10, 121, 10)), "RF_J1_joint": np.radians(np.arange(-270, 80, 10)),
        "RF_J2_joint": np.radians(np.arange(-80, 87, 10)), "RF_J3_joint": np.radians(np.arange(-80, 119, 10))}
BROW = np.array([0.090, -0.016, 0.036])     # m, base frame: just in front of the right eye's top (eye x 67-76, y -24..-7,
                                            # z 15-32 mm; the shell's face ends at x 82)
FACE_X = 0.084                              # every point of the claw ahead of this where it is in front of the face
SALUTE_NEAR = 0.015
FWD_SIDE, FWD_DROP, FWD_RISE = 0.03, -0.01, 0.05
TIMELINE = [("stand", 0.5, "home"), ("raise", 1.1, "salute"), ("hold", 1.0, "salute"), ("extend", 0.9, "forward"),
            ("hold", 1.0, "forward"), ("return", 1.1, "home"), ("stand", 0.4, "home")]
NEAR = ("base_link", "RF_shoulder_link", "LF_", "RM_")   # what the right arm can reach (the clash test's other side)
# --user (2026-10-22, the user's two poses, set on the left arm in Studio and mirrored to the right: J0, J2, J3 change
# sign, J1 keeps it): the salute (LF -32.1, -160.4, -34.7, -110.0 deg) and the arm out forward (LF -32.1, -118.6, -57.0,
# 0.3), faster: "a short pause at the salute and about 2-3 s for the whole movement and return"; saved as "salute2"
USER = {"salute": {"RF_J0_joint": 32.1, "RF_J1_joint": -160.4, "RF_J2_joint": 34.7, "RF_J3_joint": 110.0},
        "forward": {"RF_J0_joint": 32.1, "RF_J1_joint": -118.6, "RF_J2_joint": 57.0, "RF_J3_joint": -0.3}}
USER_TIMELINE = [("stand", 0.5, "home"), ("raise", 0.6, "salute"), ("hold", 0.35, "salute"), ("extend", 0.5, "forward"),
                 ("hold", 0.25, "forward"), ("return", 0.7, "home"), ("stand", 0.4, "home")]
ORDERS = {"together": [J], "elbow first": [J[2:], J[:2]], "shoulder first": [J[:2], J[2:]]}


def main(user=False):
    global TIMELINE
    import mujoco
    import trimesh
    tree = json.loads((OUT / "tree.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_hd1910.xml"))
    d = mujoco.MjData(m)
    links = [l["name"] for l in tree["links"]]
    home = dict(tree["home"])
    bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in links}
    jadr = {j: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in home}
    parts = {n: {k: v for k, v in glb_items(OUT, n).items() if not k.startswith(("screws", "wiring_body"))} for n in links}
    pts = {n: np.vstack([v.vertices for v in parts[n].values()])[::20] / 1000 for n in ARM}
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("LM_foot", "LR_foot", "RM_foot", "RR_foot")]

    def pose(q):
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        for j, v in q.items():
            if j in jadr:
                d.qpos[jadr[j]] = v
        mujoco.mj_kinematics(m, d)

    def world(n):
        return d.xpos[bid[n]] + pts[n] @ d.xmat[bid[n]].reshape(3, 3).T

    pose(home)
    floor = min(float(d.geom_xpos[g][2]) for g in feet) - 0.004            # the toes' centres sit ~4 mm up
    shoulder = d.xpos[bid["RF_shoulder_link"]].copy()

    rest_m, arm_m = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
    near = [n for n in links if n in ARM or n.startswith(NEAR)]
    for n in near:
        for k, v in parts[n].items():
            (arm_m if n in ARM else rest_m).add_object(f"{n}/{k}", v)

    def clashes(q):
        pose(q)
        for n in near:
            T = np.eye(4)
            T[:3, :3] = d.xmat[bid[n]].reshape(3, 3)
            T[:3, 3] = d.xpos[bid[n]] * 1000
            for k in parts[n]:
                (arm_m if n in ARM else rest_m).set_transform(f"{n}/{k}", T)
        hit, cd = arm_m.in_collision_other(rest_m, return_data=True)
        pairs = {tuple(sorted(c.names)) for c in cd} if hit else set()
        return {p for p in pairs if not all("cable" in x or "wires" in x for x in p)}

    seat = clashes(home)                        # the standing pose's own seats (the arm's shoulder joint)
    print(f"standing pose: {len(seat)} touching pairs taken as seats", flush=True)

    sal, fwd = [], []
    for vals in (() if user else itertools.product(*GRID.values())):
        q = dict(home, **dict(zip(GRID, vals)))
        pose(q)
        claw = np.vstack([world(n) for n in CLAW])
        if claw[:, 2].min() - floor < 0.04:
            continue
        elbow_out = d.xpos[bid["RF_forearm_link"]][1] - shoulder[1]
        dist = float(np.linalg.norm(claw - BROW, axis=1).min())
        if dist < SALUTE_NEAR and elbow_out < 0:
            front = (np.abs(claw[:, 1]) < 0.042) & (claw[:, 2] < 0.046) & (claw[:, 2] > 0.0)
            tall = np.ptp(claw[:, 2]) > np.ptp(claw[:, 0])
            if tall and not (claw[front, 0] < FACE_X).any():
                sal.append((dist, -float(claw[:, 2].max()), vals))
        palm = world("RF_palm_link").mean(0)
        dz = palm[2] - shoulder[2]
        if abs(palm[1] - shoulder[1]) < FWD_SIDE and FWD_DROP < dz < FWD_RISE:
            fwd.append((-float(claw[:, 0].max()), vals))
    sal.sort()
    fwd.sort()
    print(f"{len(sal)} salute candidates, {len(fwd)} forward candidates", flush=True)

    def first_clear(rows):
        for row in rows[:400]:
            q = dict(home, **dict(zip(GRID, row[-1])))
            if not (clashes(q) - seat):
                return q
        raise SystemExit("no clash-free pose")

    if user:
        TIMELINE = USER_TIMELINE
        poses = {"home": home, **{k: dict(home, **{j: math.radians(v) for j, v in USER[k].items()}) for k in USER}}
        for k in USER:
            bad = clashes(poses[k]) - seat
            print(f"{k}: {'clashes ' + str(sorted(bad)) if bad else 'clear'}", flush=True)
    else:
        poses = {"home": home, "salute": first_clear(sal), "forward": first_clear(fwd)}
    for k in ("salute", "forward"):
        print(k, ", ".join(f"{j[3:5]} {math.degrees(poses[k][j]):+.0f}" for j in J), "deg", flush=True)

    def blend(a, b, u, order=(J,)):
        """a -> b at u in [0, 1]: the joint groups of `order` one after another, each smoothstepped over its share."""
        out = dict(a)
        for i, group in enumerate(order):
            v = min(1.0, max(0.0, u * len(order) - i))
            v = v * v * (3 - 2 * v)
            for j in group:
                out[j] = a[j] + (b[j] - a[j]) * v
        return out

    legs, plan = [], {}                         # each move's path checked for clashes, the first clear order kept
    prev = "home"
    for label, secs, to in TIMELINE:
        if to != prev:
            for name, order in ORDERS.items():
                bad = [round(u, 2) for u in np.linspace(0, 1, 40) if clashes(blend(poses[prev], poses[to], u, order)) - seat]
                if not bad:
                    break
            plan[(prev, to)] = order
            legs.append({"from": prev, "to": to, "order": name, "clash_at": bad})
            print(f"{prev} -> {to}: {name}, {'clash at ' + str(bad) if bad else 'no clash'}", flush=True)
        prev = to

    # play the targets through robogym's sim
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    r = load_robot(str(REPO / "gym" / "robots" / "crab-hd1910-hang.toml"), n_variants=1)
    task = dict(load_task("walk-v4"), name="salute-play", episode_s=1000.0,
                termination={"max_tilt_deg": 180.0, "min_height": 0.0}, action={"scale": 1.0, "clip": 8.0, "filter": 1.0},
                disturb={})
    env = Env(r, task, 1, evaluate=True, auto_reset=False)
    hm = np.asarray(env.home_np, float)
    dt = r.dt
    env.reset()
    for _ in range(int(0.5 / dt)):              # settle first (as flip_replay.py)
        env.step(np.zeros((1, r.n)))
    rows, tilt, tq, down = [], [], [], []
    xy0 = np.asarray(env.sim.base_pos)[0, :2].copy()
    prev = "home"
    for label, secs, to in TIMELINE:
        n = int(round(secs / dt))
        for k in range(n):
            q = blend(poses[prev], poses[to], (k + 1) / n, plan[(prev, to)]) if to != prev else poses[to]
            target = np.array([q[j] for j in r.joints])
            env.step((target - hm)[None])
            g = np.asarray(env.gravity)[0]
            tilt.append(math.degrees(math.acos(min(1.0, max(-1.0, -float(g[2]))))))
            tq.append(np.asarray(env.torque)[0].copy())
            down.append(np.asarray(env.contact)[0].copy())
            rows.append(np.asarray(env.sim.qpos)[0, :r.model.nq].copy())
        prev = to
    tq, down = np.array(tq), np.array(down)
    drift = float(np.linalg.norm(np.asarray(env.sim.base_pos)[0, :2] - xy0))
    rated = np.where(np.isnan(r.rated_nm), r.stall_nm, r.rated_nm)
    rms = np.sqrt((tq ** 2).mean(0)) / rated
    res = dict(poses={k: {j: round(float(poses[k][j]), 4) for j in J} for k in ("salute", "forward")},
               poses_deg={k: {j: round(math.degrees(poses[k][j]), 1) for j in J} for k in ("salute", "forward")},
               timeline=[{"part": l, "s": s, "to": t} for l, s, t in TIMELINE], seconds=round(len(rows) * dt, 2),
               path_clashes=legs, peak_tilt_deg=round(max(tilt), 2), end_tilt_deg=round(tilt[-1], 2),
               base_drift_mm=round(drift * 1000, 1),
               feet_down_share={f: round(float(down[:, i].mean()), 3) for i, f in enumerate(r.feet)},
               peak_torque_of_stall=round(float((np.abs(tq) / r.stall_nm).max()), 3),
               worst_servo=r.joints[int(rms.argmax())], worst_servo_rms_pct_of_rated=round(100 * float(rms.max()), 1))
    name = "salute2" if user else "salute"
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("poses",)}, indent=1), flush=True)
    qpos = np.array(rows)
    for path in (OUT / f"{name}_reference.npz", REPO / "gym" / "bundles" / "crab-hd1910-hang" / f"{name}_reference.npz"):
        np.savez(path, qpos=qpos, dt=dt, mjcf_sha256=r.model_hash)   # (the bundle's copy: restamp_references.py --bundle)
        print(path, qpos.shape, flush=True)
    from flip_policy import film
    film(r, list(qpos), OUT / "pictures" / f"{name}_reference.mp4", dt, 210.0)
    print(OUT / "pictures" / f"{name}_reference.mp4")


if __name__ == "__main__":
    main("--user" in sys.argv)
