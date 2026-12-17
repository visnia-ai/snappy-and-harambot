"""A rocking sole for the simulator, to compare with the robot (2026-12-02): the measured load point under the feet
moves 5.67 mm forward per degree of foot pitch (scripts/sysid_foot_rock.py), as a sole of radius 325 mm would, where
the model's rigid flat box does not tilt at all. `rocker_model` gives the standard model with a cylinder of that
radius under each foot and the box's bottom raised to the arc's ends, so the box's edges take over at the toe and
heel. Nothing in mico/assets changes; the env gets the model through `_model`.

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_rocker.py balance [--radius 0.325]
    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_rocker.py poke [--forces 0.5 1 2 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hardware"))
sys.path.insert(0, str(ROOT / "scripts"))

import sysid_protocol as proto  # noqa: E402
from mico.env import ACT_JOINTS, MicoWalkEnv, TaskConfig, task_config  # noqa: E402

RADIUS = 0.325  # m, from the robot's balance log
LOOP = dict(servo_kd=0.03, servo_kp=36.8, action_delay=(0.012, 0.012), target_filter=True)
SIGNS = {"left_ankle": 1.0, "right_ankle": -1.0}


def rocker_model(radius: float | None = RADIUS, heel: float | None = None) -> mujoco.MjModel:
    """The scene with rocking soles (None: as it is). `heel`: the sole ends this far behind its centre [m]."""
    spec = mujoco.MjSpec.from_file(str(ROOT / "mico" / "assets" / "scene.xml"))
    if radius is not None:
        for side in ("left", "right"):
            box = spec.geom(f"{side}_foot_collision")
            pos, size = np.array(box.pos), np.array(box.size)
            bottom = pos[2] - size[2]
            rise = size[1] ** 2 / (2 * radius)  # the arc's height at the toe
            box.pos = [pos[0], pos[1], pos[2] + rise / 2]
            box.size = [size[0], size[1], size[2] - rise / 2]
            if heel is not None:  # shorter behind (+y): the box ends at the heel
                back = pos[1] + heel
                front = pos[1] - size[1]
                box.pos = [pos[0], (front + back) / 2, pos[2] + rise / 2]
                box.size = [size[0], (back - front) / 2, size[2] - rise / 2]
            g = spec.body(f"{side}_foot").add_geom()
            g.name = f"{side}_foot_rocker"
            g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size = [radius, size[0], 0]
            g.pos = [pos[0], pos[1], bottom + radius]
            g.quat = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]  # axis across the foot
            g.contype, g.conaffinity, g.group, g.condim = box.contype, box.conaffinity, 3, box.condim
            g.friction, g.density, g.rgba = box.friction, 0.0, [0.2, 0.6, 0.9, 0.15]
    return spec.compile()


def make_env(config: TaskConfig, radius, heel=None) -> MicoWalkEnv:
    env = MicoWalkEnv(config=config, _model=rocker_model(radius, heel))
    if radius is not None:
        m = env.model
        env._geom_kind[[m.geom(f"{s}_foot_rocker").id for s in ("left", "right")]] = [1, 2]  # foot contacts
    return env


def state(env) -> tuple[float, float, float]:
    """(torso lean, foot pitch, load point mm forward of the soles' centres)."""
    d, m = env.data, env.model
    lean = proto.lean(-env._base_rotation()[2])[0]
    feet = [m.body(f"{s}_foot").id for s in ("left", "right")]
    pitch = np.mean([proto.lean(-d.xmat[b].reshape(3, 3)[2])[0] for b in feet])
    mid = d.site_xpos[env.foot_sites].mean(0)
    return float(lean), float(pitch), float(-(env.robot_com()[1] - mid[1]) * 1000)


def balance(radius, heel=None, config=None, step_deg=0.5, hold_s=3.0, limit_deg=20.0) -> list[tuple]:
    """Fixed stand pose, both ankles stepped together: (offset, lean, foot pitch, load point) while it stands."""
    from sysid_stand_sim import FITTED, stand_pose

    rows = []
    for direction in (-1.0, 1.0):
        env = make_env(TaskConfig(randomize=False, obs_noise=0.0, push_velocity=0.0, **(config or FITTED)), radius, heel)
        m, d = env.model, env.data
        env.reset(seed=0)
        pose = stand_pose()
        d.qpos[:] = env.keyframes["walk_ready"]
        d.qvel[:] = 0
        d.qpos[env.act_qpos] = pose
        idx = [proto.JOINTS.index(j) for j in SIGNS]
        sign = np.array(list(SIGNS.values()))
        for k in range(0 if direction > 0 else 1, int(limit_deg / step_deg) + 1):
            off = direction * k * step_deg
            tg = pose.copy()
            tg[idx] += sign * np.radians(off)
            env.targets = tg
            env._set_ctrl()
            for _ in range(int(hold_s / m.opt.timestep)):
                env._physics_step()
            if env._base_rotation()[2, 2] < 0.9 or np.linalg.norm(d.qvel[3:6]) > 0.5:
                rows.append((off, float("nan"), float("nan"), float("nan")))
                break
            rows.append((off, *state(env)))
    return sorted(rows)


def poke(policy, force: float, radius, heel=None, loop=LOOP, settle_s=5.0, push_s=0.1, watch_s=8.0) -> dict:
    env = make_env(task_config("walk", push_velocity=0.0, randomize=False, obs_noise=0.0,
                               init_states=(("walk_ready", 1.0),), **loop), radius, heel)
    env.fixed_command = np.zeros(3)
    obs, _ = env.reset(seed=0)
    pair = lambda v, j: float(np.degrees(v[ACT_JOINTS.index(f"left_{j}")] - v[ACT_JOINTS.index(f"right_{j}")]) / 2)
    rows, fell = [], None
    n0, n1 = round(settle_s / env.dt), round(push_s / env.dt)
    for k in range(n0 + round(watch_s / env.dt)):
        env.command = np.zeros(3)
        env.data.xfrc_applied[env.torso_id, :3] = (0.0, force, 0.0) if n0 <= k < n0 + n1 else 0.0  # +y: backwards
        obs, _, done, _, _ = env.step(policy.act(obs), advance_phase=False)
        lean, pitch, _ = state(env)
        rows.append(((k - n0) * env.dt, lean, pitch, pair(env.targets, "ankle"), pair(env.targets, "hip_pitch")))
        if done:
            fell = (k - n0) * env.dt
            break
    return dict(force=force, fell=fell, rows=np.array(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("test", choices=("balance", "poke"))
    p.add_argument("--radius", type=float, default=RADIUS)
    p.add_argument("--flat", action="store_true", help="the model as it is, for comparison")
    p.add_argument("--heel", type=float, default=None, help="m behind the sole's centre")
    p.add_argument("--forces", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    a = p.parse_args()
    radius = None if a.flat else a.radius
    if a.test == "balance":
        rows = balance(radius, a.heel)
        print("ankle offset | torso lean | foot pitch | load point mm")
        for off, lean, pitch, load in rows:
            print(f"   {off:+5.1f}     |  {lean:+6.1f}    |  {pitch:+6.1f}    |  {load:+6.1f}")
        ok = [r for r in rows if not np.isnan(r[1])]
        print(f"stands from {ok[0][0]:+.1f} to {ok[-1][0]:+.1f} deg; lean per ankle degree "
              f"{np.polyfit([r[0] for r in ok], [r[1] for r in ok], 1)[0]:.2f}")
    else:
        from mico.skills import load_policy

        policy = load_policy(ROOT / "runs" / json.loads((ROOT / "runs" / "default_policies.json").read_text())["walk"])
        print("force N | lean before | most back, at  | lean 1 / 3 / 5 s after   | feet most back | ankle tgt moved | fell")
        for force in a.forces:
            r = poke(policy, force, radius, a.heel)
            t, lean, pitch, ank, hip = r["rows"].T
            after = t >= 0
            at = lambda s: lean[np.argmin(np.abs(t - s))] if t[-1] >= s - 0.01 else float("nan")
            i = np.argmin(lean[after])
            print(f"  {force:5.1f} |   {lean[~after][-25:].mean():+5.1f}     | {lean[after][i]:+6.1f} at {t[after][i]:3.1f} s | "
                  f"{at(1):+5.1f} / {at(3):+5.1f} / {at(5):+5.1f}    |   {pitch[after].min():+5.1f}        |   {np.ptp(ank[after]):5.1f}"
                  f"         | {r['fell']}")


if __name__ == "__main__":
    main()
