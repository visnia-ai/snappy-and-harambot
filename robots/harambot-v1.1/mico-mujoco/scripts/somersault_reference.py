"""The forward-roll reference motion the somersault policy tracks (mico/env.py, task "somersault").

    uv run python scripts/somersault_reference.py --sheet roll.png     # build it, render it
    uv run python scripts/somersault_reference.py --save               # write mico/assets/somersault_reference.npz

From walk_ready, head over heels, back to walk_ready, in two parts:
- simulated: the WAYPOINTS played open-loop through the BAM servos from walk_ready: lean, hands down, chin in, push
  off over the head into a headstand, over onto the back, rock back with the arms swung behind and pushing, then
  come up into a crouch, held: open-loop the robot goes round and lands crouched (feet down, torso upright, the
  hands on the floor in front on most robots);
- kinematic: from the crouch through squats the robot can hold on its feet (mico.env.make_squat_states) to
  walk_ready, joints and torso pose interpolated (as in scripts/getup_reference.py). Rising from a crouch this
  deep needs balance feedback: that is the policy's job.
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

from mico.env import ACT_JOINTS, MicoWalkEnv, TaskConfig, quat_mul, task_config  # noqa: E402
from getup_reference import slerp, sym, yaw_of  # noqa: E402

REFERENCE = ROOT / "mico" / "assets" / "somersault_reference.npz"
SQUAT_LEANS = (0.6, 0.3)  # torso lean of the squats rising from the crouch (rad)
# Three half-second transitions give a 1.5 s rise; keep the simulated roll's timings unchanged.
UP_S, SEGMENT_S, END_HOLD_S = 0.5, 0.5, 0.4  # s: up into the first squat, between squats, at walk_ready

# (name, joint targets, seconds to get there from the previous waypoint, seconds to hold it)
# Found by cross-entropy searches over all the angles and timings within the joint limits (and the policy's reach),
# open-loop through the BAM servos, rounded: first on the nominal robot, then on it and seven randomised ones,
# scored by the turn and by landing crouched with the feet flat and the centre of mass over them, so the rise can
# start (redone 2026-10-20 for the heavier battery pack, which left the old roll stuck in the headstand, and again
# for the 1.16 kg robot with its taller walk_ready; 2026-10-21 with scripts/somersault_search.py for the 1.19 kg
# robot, on which the roll stopped on its back; again 2026-10-21 for the straight thigh, 44 mm shank and knees-back
# walk_ready, joint angles from the straight-leg zero pose).
# 2026-11-04: re-searched for the 15 mm taller neck (head 15 mm higher), first on the nominal robot with wider steps,
# then on randomised robots (runs/retrain_20261104_2faa8a9f_provenance/references/somersault_search_*.log).
WAYPOINTS = [
    ('walk_ready', None, 0, 0.2),
    ('lean, hands down', sym(hip=-0.38, knee=-0.91, ankle=0.79, shoulder=-0.39, elbow=1.42, neck=0.44), 0.17, 0.11),
    ('push over the head', sym(hip=-2.34, knee=0.16, ankle=-1.32, shoulder=-2.46, elbow=-0.51, neck=1.06), 0.3, 0.03),
    ('tuck on the back', sym(hip=-0.91, knee=-1.84, ankle=1.59, shoulder=0.47, elbow=-2.1, neck=0.74), 0.05, 0.06),
    ('feet under, hands push', sym(hip=-0.54, knee=-1.27, ankle=-0.61, shoulder=2.94, elbow=-1.53, neck=-0.72), 0.17, 0.74),
    ('crouch on the feet', sym(hip=-2.15, knee=-1.7, ankle=-0.24, shoulder=-0.43, elbow=-1.23, neck=0.56), 0.19, 0.38),
]


def targets_at(t: float, walk_ready: dict[str, float]) -> tuple[np.ndarray, int]:
    """Servo targets (ACT_JOINTS order) at time t (cosine blend between waypoints), and the waypoint index."""
    q_prev, elapsed = None, 0.0
    for i, (_, joints, move, hold) in enumerate(WAYPOINTS):
        q = np.array([(joints or {}).get(j, walk_ready[j]) for j in ACT_JOINTS])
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


def play(env: MicoWalkEnv, frames: list | None = None, renderer=None, camera=None):
    """Open-loop playback from walk_ready; returns per-step qpos and the forward pitch turned (rad) per step."""
    m, d = env.model, env.data
    walk_ready = {j: float(env.keyframes["walk_ready"][m.joint(j).qposadr[0]]) for j in ACT_JOINTS}
    d.qpos[:] = env.keyframes["walk_ready"]
    d.qvel[:] = 0
    env.targets = d.qpos[env.act_qpos].copy()
    env._set_ctrl()
    mujoco.mj_forward(m, d)
    traj, turned, pitch, rotation = [], [], env._pitch(), 0.0
    for k in range(int(duration() / env.dt) + 1):
        target, i = targets_at(k * env.dt, walk_ready)
        env.targets = np.clip(target, env.ctrl_lo, env.ctrl_hi)
        env._set_ctrl()
        for _ in range(env.n_substeps):
            env._physics_step()
        p = env._pitch()
        rotation += (p - pitch + math.pi) % (2 * math.pi) - math.pi
        pitch = p
        traj.append(d.qpos.copy())
        turned.append(rotation)
        if frames is not None and k % 5 == 0:
            camera.lookat[:] = [d.qpos[0], d.qpos[1], 0.1]
            renderer.update_scene(d, camera)
            frames.append((renderer.render(), WAYPOINTS[i][0], k * env.dt, rotation))
    return np.array(traj), np.array(turned)


def side_tilt(q: np.ndarray) -> float:
    """z of the torso's left-right axis (0: level)."""
    w, x, y, z = q[3:7]
    return 2 * (x * z - w * y)


def kinematic_part(env: MicoWalkEnv, last: np.ndarray) -> np.ndarray:
    """From the crouch at the end of the roll: holdable squats (SQUAT_LEANS, legs nearest to the previous pose),
    then walk_ready; the whole qpos interpolated (cosine), keeping the heading and horizontal position of `last`."""
    m = env.model
    pitch = lambda q: 2 * math.atan2(q[4], q[3])  # noqa: E731  (the squats have no yaw or roll)
    legs = lambda q: np.array([q[m.joint(n).qposadr[0]] for n in ("left_hip_pitch", "left_knee", "left_ankle")])  # noqa: E731
    squats = []
    for lean in SQUAT_LEANS:
        cands = [q for q in env.squats if abs(pitch(q) - lean) < 0.06]
        prev = squats[-1] if squats else last
        squats.append(min(cands, key=lambda q: np.linalg.norm(legs(q) - legs(prev))))
    yaw = yaw_of(last)
    turn = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    poses = [last]
    for q in squats + [env.keyframes["walk_ready"]]:
        q = q.copy()
        q[3:7] = quat_mul(turn, q[3:7])
        q[0:2] = last[0:2]
        poses.append(q)
    out = []
    for i, (a, b) in enumerate(zip(poses[:-1], poses[1:])):
        seconds = UP_S if i == 0 else SEGMENT_S
        for k in range(1, int(seconds / env.dt) + 1):
            t = 0.5 - 0.5 * math.cos(math.pi * k * env.dt / seconds)
            q = a + t * (b - a)
            q[3:7] = slerp(a[3:7], b[3:7], t)
            out.append(q)
    out += [poses[-1]] * int(END_HOLD_S / env.dt)
    return np.array(out)


def turned_along(env: MicoWalkEnv, qpos: np.ndarray, start: float) -> np.ndarray:
    """Forward pitch turned along a qpos sequence (unwrapped, from `start` at its first pose)."""
    d = mujoco.MjData(env.model)
    pitches = []
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(env.model, d)
        R = d.xmat[env.torso_id].reshape(3, 3)
        pitches.append(math.atan2(R[2, 1], R[2, 2]))
    return start + np.unwrap(pitches) - pitches[0]


def landed(env: MicoWalkEnv, turned: np.ndarray) -> bool:
    """Went round once (TaskConfig.somersault_turn) and ended crouched: both feet down, nothing on the floor but
    the feet and hands, torso upright (within ~35 deg) and off the floor."""
    m, d = env.model, env.data
    touching = {m.geom(c.geom1 if c.geom2 == env.floor_id else c.geom2).name for c in d.contact[: d.ncon]
                if env.floor_id in (c.geom1, c.geom2)}
    feet = {"left_foot_collision", "right_foot_collision"}
    return bool(turned[-1] > TaskConfig().somersault_turn and feet <= touching
                and touching <= feet | {"left_hand_collision", "right_hand_collision"}
                and env._base_rotation()[2, 2] > 0.8 and d.qpos[2] > 0.08)


def summary(traj: np.ndarray, turned: np.ndarray, dt: float) -> str:
    over = np.flatnonzero(turned > math.pi)
    tilt = max(abs(side_tilt(q)) for q in traj)
    return (f"turned {turned[-1]:.2f} rad ({turned[-1] / (2 * math.pi):.2f} turns), over the head (pi) at "
            f"{over[0] * dt if len(over) else float('nan'):.2f} s, max side tilt {tilt:.2f}, end torso z {traj[-1][2]:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", type=Path, help="render a contact sheet (every 0.1 s) here")
    p.add_argument("--save", action="store_true", help=f"write the reference to {REFERENCE.relative_to(ROOT)}")
    p.add_argument("--randomize", action="store_true", help="also play it on randomised robots (10 seeds)")
    args = p.parse_args()

    env = MicoWalkEnv(config=task_config("walk", randomize=False, obs_noise=0.0, push_velocity=0.0, episode_seconds=1e9))
    env.reset(seed=0)
    frames = renderer = camera = None
    if args.sheet:
        renderer = mujoco.Renderer(env.model, 240, 320)
        camera = mujoco.MjvCamera()
        camera.distance, camera.elevation, camera.azimuth = 0.7, -10.0, 0.0  # from the robot's left: rolls left to right
        frames = []
    traj, turned = play(env, frames, renderer, camera)
    print(f"open-loop playback ({duration():.1f} s): {summary(traj, turned, env.dt)}, "
          f"{'landed crouched' if landed(env, turned) else 'did not land crouched'}")
    if args.randomize:
        n = 0
        for seed in range(10):
            e = MicoWalkEnv(config=task_config("walk", randomize=True, push_velocity=0.0, episode_seconds=1e9))
            e.reset(seed=seed)
            t, r = play(e)
            n += landed(e, r)
            print(f"  seed {seed}: {summary(t, r, e.dt)}{', landed crouched' if landed(e, r) else ''}")
        print(f"randomised robots going round and landing crouched: {n}/10")
    if args.sheet:
        from PIL import Image, ImageDraw

        tiles = []
        for img, name, t, rot in frames:
            im = Image.fromarray(img)
            ImageDraw.Draw(im).text((6, 6), f"{t:.1f}s {rot:.1f} rad {name}", fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        cols = 8
        rows = [np.concatenate(tiles[i : i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i : i + cols])), 1)
                for i in range(0, len(tiles), cols)]
        Image.fromarray(np.concatenate(rows, 0)).save(args.sheet)
        print(f"wrote {args.sheet}")
    kin = kinematic_part(env, traj[-1])
    full = np.concatenate([traj, kin])
    full_turned = np.concatenate([turned, turned_along(env, np.concatenate([traj[-1:], kin]), turned[-1])[1:]])
    print(f"reference: {len(traj) * env.dt:.1f} s simulated ({turned[-1]:.2f} rad) + {len(kin) * env.dt:.1f} s "
          f"kinematic, {full_turned[-1]:.2f} rad in all")
    if args.save:
        if not landed(env, turned):
            raise RuntimeError("Forward roll no longer lands on this model; refusing to replace its reference")
        np.savez(REFERENCE, qpos=full, turned=full_turned, dt=env.dt, simulated_steps=len(traj),
                 model_hash=env.model_id)  # mico.env.load_reference refuses it for another model
        print(f"wrote {REFERENCE} ({len(full)} steps)")


if __name__ == "__main__":
    main()
