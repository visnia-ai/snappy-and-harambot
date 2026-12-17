"""The robot's poke test (2026-12-02, harambot_logs/20261202_221900.npz) in the simulator: the walk policy stands at
zero command with the clock held, the chest is pushed backwards for 0.1 s, and the lean and the leg targets are
printed as hardware/../poke_log.py prints them for the robot. On the robot a light poke left the torso 3 deg back,
creeping to 8 deg in 5 s, while the policy moved the ankles 0.1 deg.

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_poke_sim.py [--forces 1 2 4 8]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hardware"))
sys.path.insert(0, str(ROOT / "scripts"))

import sysid_protocol as proto  # noqa: E402
from mico.env import ACT_JOINTS, MicoWalkEnv, task_config  # noqa: E402
from mico.skills import load_policy  # noqa: E402

LOOP = dict(servo_kd=0.03, servo_kp=36.8, action_delay=(0.012, 0.012), target_filter=True)  # as measured on the robot
SETTLE_S, PUSH_S, WATCH_S = 5.0, 0.1, 8.0


def pair(env, values, joint):
    """Mean of a mirrored joint pair, with the left joint's sign [deg]."""
    left, right = (ACT_JOINTS.index(f"{s}_{joint}") for s in ("left", "right"))
    return float(np.degrees(values[left] - values[right]) / 2)


def poke(policy, force: float, loop=LOOP) -> dict:
    env = MicoWalkEnv(config=task_config("walk", push_velocity=0.0, randomize=False, obs_noise=0.0,
                                         init_states=(("walk_ready", 1.0),), **loop))
    env.fixed_command = np.zeros(3)
    obs, _ = env.reset(seed=0)
    rows, fell = [], None
    n0, n1 = round(SETTLE_S / env.dt), round(PUSH_S / env.dt)
    for k in range(n0 + round(WATCH_S / env.dt)):
        env.command = np.zeros(3)
        env.data.xfrc_applied[env.torso_id, :3] = (0.0, force, 0.0) if n0 <= k < n0 + n1 else 0.0  # +y is backwards
        obs, _, done, _, _ = env.step(policy.act(obs), advance_phase=False)
        q = env.data.qpos[env.act_qpos]
        rows.append(((k - n0) * env.dt, proto.lean(-env._base_rotation()[2])[0], pair(env, env.targets, "ankle"),
                     pair(env, q, "ankle"), pair(env, env.targets, "hip_pitch"), pair(env, env.targets, "knee")))
        if done:
            fell = (k - n0) * env.dt
            break
    return dict(force=force, fell=fell, rows=np.array(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--forces", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0], help="N on the torso for 0.1 s")
    p.add_argument("--as-trained", action="store_true", help="the simulator as trained, without the robot's loop")
    a = p.parse_args()
    run = ROOT / "runs" / json.loads((ROOT / "runs" / "default_policies.json").read_text())["walk"]
    policy = load_policy(run)
    print("force N | lean before | most back, at | lean 1 s / 3 s / 5 s after | ankle target moved | hip target moved | fell")
    for force in a.forces:
        r = poke(policy, force, {} if a.as_trained else LOOP)
        t, lean, ank, _, hip, _ = r["rows"].T
        before = t < 0
        after = t >= 0
        at = lambda s: lean[np.argmin(np.abs(t - s))] if t[-1] >= s else float("nan")
        i = np.argmin(lean[after])
        print(f"  {force:5.1f} |   {lean[before][-25:].mean():+5.1f}     | {lean[after][i]:+6.1f} at {t[after][i]:.1f} s | "
              f"{at(1):+5.1f} / {at(3):+5.1f} / {at(5):+5.1f}       |  {np.ptp(ank[after]):5.1f}             | "
              f"{np.ptp(hip[after]):5.1f}           | {r['fell']}")


if __name__ == "__main__":
    main()
