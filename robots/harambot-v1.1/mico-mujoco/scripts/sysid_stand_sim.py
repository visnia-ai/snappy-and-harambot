"""Experiment B in the simulator: the robot stands with its servos holding the stand pose (no policy) while
hardware/sysid_protocol.py's small leg offsets are applied. Writes what the robot's log holds (q, targets, gyro,
gravity, move) so the two can be compared, and prints the lean each move produces.

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_stand_sim.py [--friction 1.0] [--fitted]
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

import sysid_protocol as proto  # noqa: E402
from mico.env import ACT_JOINTS, MicoWalkEnv, TaskConfig  # noqa: E402

FITTED = dict(servo_kd=0.03, servo_kp=36.8)  # experiment A's fit, 2026-12-02


def stand_pose() -> np.ndarray:
    robot = json.loads((ROOT.parent / "out_robot" / "robot.json").read_text())
    assert [j["name"] for j in robot["joints"]] == proto.JOINTS == list(ACT_JOINTS)
    return np.array([j["default"] for j in robot["joints"]])


def run(delay=0.012, floor_friction=None, config=None, offsets=None, report=True):
    """offsets: joint-zero errors [rad, 19] added to what the servos are told (a robot whose zeros are off)."""
    env = MicoWalkEnv(config=TaskConfig(randomize=False, obs_noise=0.0, push_velocity=0.0, **(config or {})))
    m, d = env.model, env.data
    env.reset(seed=0)
    pose = stand_pose()
    shift = np.zeros(len(pose)) if offsets is None else np.asarray(offsets, dtype=float)
    d.qpos[:] = env.keyframes["walk_ready"]
    d.qvel[:] = 0
    d.qpos[env.act_qpos] = pose + shift
    if floor_friction is not None:
        m.geom_friction[env.floor_ids, 0] = floor_friction
    env.targets = pose + shift
    env._set_ctrl()
    for _ in range(int(2.0 / m.opt.timestep)):
        env._physics_step()
    sched = proto.stand_schedule(pose)
    n, sub = len(sched["move"]), int(round(delay / m.opt.timestep))
    log = {k: [] for k in ("t", "q", "gyro", "gravity", "base")}
    held, fell = pose + shift, None
    for k in range(n):
        log["t"].append(k * env.dt)
        log["q"].append(d.qpos[env.act_qpos] - shift)  # what the robot's encoders would say
        log["gyro"].append(d.qvel[3:6].copy())
        log["gravity"].append(-env._base_rotation()[2])
        log["base"].append(d.qpos[0:3].copy())
        new = sched["targets"][k] + shift
        for i in range(env.n_substeps):
            env.targets = held if i < sub else new
            env._set_ctrl()
            env._physics_step()
        held = new
        if fell is None and env._base_rotation()[2, 2] < 0.8:
            fell = k * env.dt
    out = {k: np.array(v) for k, v in log.items()}
    out.update(targets=sched["targets"], move=sched["move"], held=sched["held"], offset=sched["offset"], fell=fell)
    if report:
        fwd, left = proto.lean(out["gravity"])
        print(f"{n * env.dt:.0f} s, delay {1000 * sub * m.opt.timestep:.0f} ms, floor friction "
              f"{m.geom_friction[env.floor_ids[0], 0]:.2f}; " + ("stayed up" if fell is None else f"FELL at {fell:.1f} s")
              + f"; lean forward {fwd.min():.1f}..{fwd.max():.1f} deg, left {left.min():.1f}..{left.max():.1f} deg; torso moved "
              f"{1000 * np.abs(out['base'][:, :2] - out['base'][0, :2]).max():.1f} mm")
        print(f"{'move':16}{'lean forward deg':>18}{'left deg':>10}")
        for label, f, l in proto.stand_table(sched, out["gravity"]):
            print(f"{label:16}{f:18.2f}{l:10.2f}" + ("   (absolute)" if label == "quiet" else ""))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--delay", type=float, default=0.012)
    p.add_argument("--friction", type=float, default=None)
    p.add_argument("--p-only", action="store_true", help="the servo model as trained, without experiment A's fit")
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "sysid_stand_sim.npz")
    a = p.parse_args()
    out = run(a.delay, a.friction, None if a.p_only else FITTED)
    np.savez(a.output, **{k: v for k, v in out.items() if v is not None})
    print("saved", a.output)
