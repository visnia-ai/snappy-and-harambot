"""Experiment A in the simulator: the robot on its back, the joint tests of hardware/sysid_protocol.py.

Writes the same arrays as the robot's log (t, q, targets, gyro, gravity, joint, segment) plus the motor torque, so
the two can be laid over each other. --delay is the time into each 20 ms step at which a new target takes effect
(the robot: about 15 ms after its positions were read; the simulator as trained: 0).

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_supine_sim.py [--delay 0.014] [--joints left_knee ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hardware"))

import sysid_protocol as proto  # noqa: E402
from mico.env import ACT_JOINTS, MicoWalkEnv, TaskConfig  # noqa: E402


def run(joints=None, delay=0.014, settle_s=3.0, report=True, targets=None, config=None, friction=1.0, damping=1.0,
        start=None):
    assert list(ACT_JOINTS) == proto.JOINTS
    env = MicoWalkEnv(config=TaskConfig(randomize=False, obs_noise=0.0, push_velocity=0.0, **(config or {})))
    m, d = env.model, env.data
    env.reset(seed=0)
    d.qpos[:] = env.keyframes["walk_ready"]
    d.qvel[:] = 0
    first = proto.REST if start is None else np.asarray(start, dtype=float)
    d.qpos[env.act_qpos] = first
    d.qpos[0:3] = [0, 0, 0.12]
    d.qpos[3:7] = [np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0, 0]  # on its back, face up
    env.targets = first.copy()
    env._set_ctrl()
    env.servo_friction[:], env.servo_damping[:] = friction, damping  # after reset, which sets them to 1
    for _ in range(int(settle_s / m.opt.timestep)):
        env._physics_step()
    sched = proto.schedule(joints)
    if targets is not None:  # the robot's own written targets (its neck stays where it lay)
        sched = dict(sched, targets=np.asarray(targets, dtype=float)[: len(sched["joint"])])
    n, sub = len(sched["joint"]), int(round(delay / m.opt.timestep))
    log = {k: [] for k in ("t", "q", "gyro", "gravity", "torque", "base")}
    touching, clashes = set(), set()
    held = first.copy()
    for k in range(n):
        log["t"].append(k * env.dt)
        log["q"].append(d.qpos[env.act_qpos].copy())
        log["gyro"].append(d.qvel[3:6].copy())
        log["gravity"].append(-env._base_rotation()[2])
        log["base"].append(d.qpos[0:3].copy())
        new = sched["targets"][k]
        torque = np.zeros(len(env.bam_dof))
        for i in range(env.n_substeps):
            env.targets = held if i < sub else new
            env._set_ctrl()
            env._physics_step()
            torque += d.qfrc_actuator[env.bam_dof] / env.n_substeps
        held = new
        log["torque"].append(torque)
        for c in d.contact[: d.ncon]:
            a, b = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
            (touching if "world" in (a, b) else clashes).add(tuple(sorted((a, b))))
    out = {k: np.array(v) for k, v in log.items()}
    out.update(targets=sched["targets"], joint=sched["joint"], segment=sched["segment"], delay=delay,
               bam_joints=np.array([ACT_JOINTS[i] for i in env.bam_pos]))
    if report:
        g = out["gravity"]
        tilt = np.degrees(np.arccos(np.clip(g @ g[0], -1, 1)))
        print(f"{n * env.dt / 60:.1f} min simulated, delay {1000 * sub * m.opt.timestep:.0f} ms")
        print("gravity in the torso frame at the start", np.round(g[0], 3))
        print(f"body moved: tilt max {tilt.max():.1f} deg, base travel max "
              f"{1000 * np.abs(out['base'] - out['base'][0]).max():.1f} mm, gyro max {np.abs(out['gyro']).max():.2f} rad/s")
        print("on the table:", sorted({a if b == "world" else b for a, b in touching}))
        print("limb clashes:", sorted(clashes) or "none")
        print(f"{'joint':<22}{'track rms deg':>14}{'max err deg':>13}{'torque max N m':>16}{'body tilt deg':>15}")
        for j in [j for j in dict.fromkeys(out["joint"].tolist()) if j >= 0]:
            w = out["joint"] == j
            e = np.degrees(out["targets"][w, j] - out["q"][w, j])
            print(f"{proto.JOINTS[j]:<22}{np.sqrt((e**2).mean()):>14.2f}{np.abs(e).max():>13.1f}"
                  f"{np.abs(out['torque'][w]).max():>16.2f}{tilt[w].max():>15.1f}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--joints", nargs="*", default=None)
    p.add_argument("--delay", type=float, default=0.014)
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "sysid_supine_sim.npz")
    a = p.parse_args()
    np.savez(a.output, **run(a.joints, a.delay))
    print("saved", a.output)
