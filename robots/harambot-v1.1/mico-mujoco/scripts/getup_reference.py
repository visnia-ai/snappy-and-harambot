"""The get-up reference motion the getup policy tracks (mico/env.py, task "getup").

    uv run python scripts/getup_reference.py --sheet getup.png     # build it, render it
    uv run python scripts/getup_reference.py --save                # write mico/assets/getup_reference.npz

Lying face down (prone) to standing at walk_ready, in two parts:
- simulated: the WAYPOINTS played open-loop through the BAM servos from a settled prone pose (prone, hands up by
  the head, push up, all fours): this part works open-loop. All fours is the knuckle-walking stance
  (mico.env.make_fours_states), so the knuckle-walk policy's stance is a point of this reference: the skill
  controller stands the robot up from all fours by starting the getup policy there;
- kinematic: from all fours through squats the robot can hold on its feet (mico.env.make_squat_states), leaning
  less and less, to walk_ready, joints and torso pose interpolated. Open-loop this part falls (balancing on the
  feet needs feedback) and the step from all fours onto the feet needs a push or a hop: that is the policy's job.
Joint angles of the waypoints are given for the left side; the right side mirrors them.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from mico.env import ACT_JOINTS, MicoWalkEnv, task_config  # noqa: E402
from mico.skills import Thresholds  # noqa: E402

REFERENCE = ROOT / "mico" / "assets" / "getup_reference.npz"


def sym(hip=0.0, knee=0.0, ankle=0.0, shoulder=0.0, shoulder_roll=0.0, elbow=0.0, neck=0.0, hip_roll=0.0):
    """Joint targets, left-side signs (left hip_pitch < 0: thigh forward; knee < 0: bent; shoulder < 0: arm
    forward/up; elbow < 0: bent; neck_pitch < 0: nose up)."""
    q = {"neck_pitch": neck}
    for s, side in ((1, "left"), (-1, "right")):
        q.update({f"{side}_hip_pitch": s * hip, f"{side}_knee": s * knee, f"{side}_ankle": s * ankle,
                  f"{side}_shoulder_pitch": s * shoulder, f"{side}_shoulder_roll": s * shoulder_roll,
                  f"{side}_elbow": s * elbow, f"{side}_hip_roll": s * hip_roll})
    return q


# (name, joint targets, seconds to get there from the previous waypoint, seconds to hold it)
PRONE_HOLD = 2.0  # s at the start of the reference: time for a robot lying any other way to roll face down
PUSH_LEANS = (1.1, 0.95)  # torso lean while the hands, still planted, push the weight back over the feet (rad)
SQUAT_LEANS = (0.9, 0.6, 0.3, 0.0)  # torso lean of the squats after all fours (rad)
SEGMENT_S, PUSH_SEGMENT_S, END_HOLD_S = 1.2, 1.5, 1.0

# The legs as they lay before 2026-10-21, when the zero pose had them bent (the thigh 22.8 deg forward, the shin
# 12.5 deg back); joint angles count from a straight leg since.
LEGS_0 = dict(hip=-0.40, knee=-0.62, ankle=0.22)
ALL_FOURS: dict[str, float] = {}
WAYPOINTS = [
    ("prone", sym(**LEGS_0), 0.0, PRONE_HOLD),
    # The big head reaches further forward than the shoulders: the hands go up by the head first, or pushing
    # pivots the body over the head and lifts the hips instead of the chest.
    ("hands by the head", sym(**LEGS_0, shoulder=-2.0, elbow=-2.0, neck=-1.0), 0.8, 0.3),
    ("push up", sym(**LEGS_0, shoulder=-1.8, elbow=0.0, neck=-1.0), 0.8, 0.3),
    # The knuckle-walking stance's servo angles (ALL_FOURS, filled in main). The earlier all-fours waypoint (hip -1.47,
    # knee -0.35, shoulder -1.16, a lean of ~1.26 rad) tipped the robot onto its head from 2026-10-20 on.
    ("all fours", ALL_FOURS, 1.0, 0.3),
]


def prone_state(env: MicoWalkEnv, settle_s: float = 1.5) -> np.ndarray:
    """The robot lying face down with the first waypoint's joints, settled under gravity."""
    m, d = env.model, env.data
    env.reset(seed=0)
    q = env.keyframes["walk_ready"].copy()
    for name, v in WAYPOINTS[0][1].items():
        q[m.joint(name).qposadr[0]] = v
    pitch = math.pi / 2  # about body +X: face (body -Y) towards the floor
    q[3:7] = [math.cos(pitch / 2), math.sin(pitch / 2), 0.0, 0.0]
    q[2] = 0.08
    d.qpos[:] = q
    d.qvel[:] = 0
    env.targets = q[env.act_qpos].copy()
    env._set_ctrl()
    mujoco.mj_forward(m, d)
    for _ in range(int(settle_s / env.dt) * env.n_substeps):
        env._physics_step()  # the servos hold the targets
    return d.qpos.copy()


def targets_at(t: float) -> tuple[np.ndarray, int]:
    """Servo targets (ACT_JOINTS order) of the reference at time t (cosine blend between waypoints), and the
    index of the waypoint being reached."""
    q_prev = None
    elapsed = 0.0
    for i, (_, joints, move, hold) in enumerate(WAYPOINTS):
        q = np.array([joints.get(j, WALK_READY[j]) for j in ACT_JOINTS])
        if q_prev is None:
            q_prev = q
        if t <= elapsed + move:
            a = 0.5 - 0.5 * math.cos(math.pi * (t - elapsed) / move) if move > 0 else 1.0
            return q_prev + a * (q - q_prev), i
        elapsed += move
        if t <= elapsed + hold:
            return q, i
        elapsed += hold
        q_prev = q
    return q_prev, len(WAYPOINTS) - 1


def duration() -> float:
    return sum(move + hold for _, _, move, hold in WAYPOINTS)


WALK_READY: dict[str, float] = {}


def play(env: MicoWalkEnv, start: np.ndarray, frames: list | None = None, renderer=None, camera=None):
    """Open-loop playback; returns per-step qpos, the waypoint reached and a summary at each waypoint's end."""
    d = env.data
    d.qpos[:] = start
    d.qvel[:] = 0
    mujoco.mj_forward(env.model, d)
    traj, idx, summary = [], [], []
    last = 0
    for k in range(int(duration() / env.dt) + 1):
        target, i = targets_at(k * env.dt)
        env.targets = np.clip(target, env.ctrl_lo, env.ctrl_hi)
        env._set_ctrl()
        for _ in range(env.n_substeps):
            env._physics_step()
        traj.append(d.qpos.copy())
        idx.append(i)
        if i != last:
            summary.append(describe(env, WAYPOINTS[last][0]))
            last = i
        if frames is not None and k % 10 == 0:
            camera.lookat[:] = [d.qpos[0], d.qpos[1], 0.1]
            renderer.update_scene(d, camera)
            frames.append((renderer.render(), WAYPOINTS[i][0], k * env.dt))
    summary.append(describe(env, WAYPOINTS[last][0]))
    return np.array(traj), np.array(idx), summary


def describe(env: MicoWalkEnv, name: str) -> str:
    d = env.data
    R = env._base_rotation()
    m = env.model
    floor = env.floor_id
    touching = sorted({m.geom(c.geom1 if c.geom2 == floor else c.geom2).name.replace("_collision", "")
                       for c in d.contact[: d.ncon] if floor in (c.geom1, c.geom2)})
    return f"{name:<22} torso z {d.qpos[2]:.3f}  up {R[2, 2]:+.2f}  on floor: {', '.join(touching)}"


def yaw_of(q: np.ndarray) -> float:
    """Heading of a free-joint quaternion (rotation about the world vertical)."""
    w, x, y, z = q[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        q = a + t * (b - a)
        return q / np.linalg.norm(q)
    th = math.acos(dot)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def hands_down_pose(env: MicoWalkEnv, lean: float, legs: np.ndarray, hand_reach: float) -> np.ndarray:
    """A pose (heading 0) with the torso leaning `lean`, symmetric legs (hip, knee; ankle keeps the feet flat),
    the feet on the floor and the arms (shoulder, elbow) placing the hands on the floor `hand_reach` ahead of the
    feet: searched over the arm joints."""
    import itertools

    m, d = env.model, mujoco.MjData(env.model)
    jq = lambda n: m.joint(n).qposadr[0]  # noqa: E731
    hip, knee = legs[0], legs[1]
    ankle = float(np.clip(hip + lean - knee, -1.0, 1.0))

    def bottom(g):
        R, c, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        return np.array([c + R @ (h * np.array(sg)) for sg in itertools.product((-1, 1), repeat=3)])

    best = None
    for shoulder, elbow in itertools.product(np.linspace(-2.7, 0.0, 55), np.linspace(-1.5, 0.0, 16)):
        d.qpos[:] = env.keyframes["walk_ready"]
        d.qpos[3:7] = [math.cos(lean / 2), math.sin(lean / 2), 0.0, 0.0]
        for name, v in sym(hip=hip, knee=knee, ankle=ankle, shoulder=shoulder, elbow=elbow, neck=-min(lean, 0.95)).items():
            d.qpos[jq(name)] = v
        mujoco.mj_kinematics(m, d)
        feet = np.concatenate([bottom(g) for g in env.foot_geoms])
        d.qpos[2] -= feet[:, 2].min()
        mujoco.mj_kinematics(m, d)
        feet = np.concatenate([bottom(g) for g in env.foot_geoms])
        hands = np.concatenate([bottom(m.geom(f"{s}_hand_collision").id) for s in ("left", "right")])
        # forward is -Y at heading 0
        ahead = float(np.mean(-hands[:, 1]) - np.mean(-feet[:, 1]))
        err = abs(hands[:, 2].min()) * 10 + abs(ahead - hand_reach)
        if best is None or err < best[0]:
            best = (err, d.qpos.copy())
    return best[1]


def kinematic_part(env: MicoWalkEnv, last: np.ndarray) -> np.ndarray:
    """From the last simulated pose (all fours): the hands stay planted while the torso rises (PUSH_LEANS) and
    the legs fold into the first squat, so the weight moves back over the feet; then holdable squats of
    decreasing lean to walk_ready. The whole qpos interpolated (cosine), keeping the heading and horizontal
    position of `last`."""
    from mico.env import quat_mul

    m = env.model
    pitch = lambda q: 2 * math.atan2(q[4], q[3])  # noqa: E731  (the squats have no yaw or roll)
    legs = lambda q: np.array([q[m.joint(n).qposadr[0]] for n in ("left_hip_pitch", "left_knee", "left_ankle")])  # noqa: E731
    squats = []
    for lean in SQUAT_LEANS:
        cands = [q for q in env.squats if abs(pitch(q) - lean) < 0.06]
        prev = squats[-1] if squats else last
        squats.append(min(cands, key=lambda q: np.linalg.norm(legs(q) - legs(prev))))
    # where the hands are on all fours (the knuckle-walking stance), ahead of the feet
    fours = env.fours[0]
    d = mujoco.MjData(m)
    d.qpos[:] = fours
    mujoco.mj_kinematics(m, d)
    reach = float(np.mean([-d.geom_xpos[m.geom(f"{s}_hand_collision").id][1] for s in ("left", "right")])
                  - np.mean([-d.geom_xpos[g][1] for g in env.foot_geoms]))
    a_legs, b_legs = legs(fours), legs(squats[0])
    lean0, lean1 = pitch(fours), pitch(squats[0])
    pushes = [hands_down_pose(env, lean, a_legs + (lean0 - lean) / (lean0 - lean1) * (b_legs - a_legs), reach)
              for lean in PUSH_LEANS]
    chain = pushes + squats + [env.keyframes["walk_ready"]]
    durations = [PUSH_SEGMENT_S] * len(pushes) + [PUSH_SEGMENT_S] + [SEGMENT_S] * len(squats)
    yaw = yaw_of(last)
    turn = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    poses = [last]
    for q in chain:
        q = q.copy()
        q[3:7] = quat_mul(turn, q[3:7])
        q[0:2] = last[0:2]
        poses.append(q)
    out = []
    for a, b, seconds in zip(poses[:-1], poses[1:], durations):
        for k in range(1, int(seconds / env.dt) + 1):
            t = 0.5 - 0.5 * math.cos(math.pi * k * env.dt / seconds)
            q = a + t * (b - a)
            q[3:7] = slerp(a[3:7], b[3:7], t)
            out.append(q)
    out += [poses[-1]] * int(END_HOLD_S / env.dt)
    return np.array(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", type=Path, help="render a contact sheet (every 0.2 s) here")
    p.add_argument("--save", action="store_true", help=f"write the reference to {REFERENCE.relative_to(ROOT)}")
    p.add_argument("--randomize", action="store_true", help="also play it on randomised robots (10 seeds)")
    args = p.parse_args()

    env = MicoWalkEnv(config=task_config("walk", randomize=False, obs_noise=0.0, push_velocity=0.0, episode_seconds=1e9))
    WALK_READY.update({j: float(env.keyframes["walk_ready"][env.model.joint(j).qposadr[0]]) for j in ACT_JOINTS})
    ALL_FOURS.update({j: float(env.fours[0][env.model.joint(j).qposadr[0]]) for j in ACT_JOINTS})
    start = prone_state(env)
    frames = renderer = camera = None
    if args.sheet:
        renderer = mujoco.Renderer(env.model, 240, 320)
        camera = mujoco.MjvCamera()
        camera.distance, camera.elevation, camera.azimuth = 0.7, -10.0, 90.0
        frames = []
    traj, idx, summary = play(env, start, frames, renderer, camera)
    print("\n".join(summary))
    standing = env._base_rotation()[2, 2] > 0.93 and env.data.qpos[2] > Thresholds.standing_height
    print(f"open-loop playback ({duration():.1f} s): {'STANDS' if standing else 'does not stand'}")
    if args.randomize:
        ok = 0
        for seed in range(10):
            e = MicoWalkEnv(config=task_config("walk", randomize=True, push_velocity=0.0, episode_seconds=1e9))
            e.reset(seed=seed)
            play(e, prone_state(e))
            ok += e._base_rotation()[2, 2] > 0.93 and e.data.qpos[2] > Thresholds.standing_height
        print(f"randomised robots standing at the end: {ok}/10")
    if args.sheet:
        from PIL import Image, ImageDraw

        tiles = []
        for img, name, t in frames:
            im = Image.fromarray(img)
            ImageDraw.Draw(im).text((6, 6), f"{t:.1f}s {name}", fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        cols = 8
        rows = [np.concatenate(tiles[i : i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i : i + cols])), 1)
                for i in range(0, len(tiles), cols)]
        Image.fromarray(np.concatenate(rows, 0)).save(args.sheet)
        print(f"wrote {args.sheet}")
    full = np.concatenate([traj, kinematic_part(env, traj[-1])])
    print(f"reference: {len(traj) * env.dt:.1f} s simulated + {(len(full) - len(traj)) * env.dt:.1f} s kinematic")
    if args.save:
        np.savez(REFERENCE, qpos=full, dt=env.dt, prone_hold=PRONE_HOLD, simulated_steps=len(traj),
                 model_hash=env.model_id)  # mico.env.load_reference refuses it for another model
        print(f"wrote {REFERENCE} ({len(full)} steps)")


if __name__ == "__main__":
    main()
