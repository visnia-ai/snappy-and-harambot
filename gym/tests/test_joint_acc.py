"""New robogym options of 2026-10-21: the joint_acc reward term (mean squared joint acceleration over a control step) and
[disturb] tumble_spin as a range, on a tiny fixture robot."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robogym.robot import load_robot
from robogym.tasks import TERMS, Env, load_task

TINY = str(Path(__file__).parent / "fixtures" / "tiny_biped.toml")


def test_joint_acc_term():
    e = SimpleNamespace(robot=SimpleNamespace(dt=0.02), joint_vel_before=np.array([[0.0, 1.0], [2.0, 2.0]]),
                        sim=SimpleNamespace(joint_vel=np.array([[0.2, 1.0], [2.0, 2.0]])))
    assert np.allclose(TERMS["joint_acc"](e), [(0.2 / 0.02) ** 2 / 2, 0.0])     # 10 rad/s^2 on one of two joints


def test_env_keeps_the_speeds_a_step_starts_from():
    """A task weighting joint_acc has the Env keep each step's starting joint speeds; still, it costs nothing; a jolt
    costs what the finite difference says."""
    r = load_robot(TINY, n_variants=1)
    base = load_task("walk-biped")
    env = Env(r, dict(base, rewards={"joint_acc": -1.0}), 2, evaluate=True)
    env.reset()
    for _ in range(30):
        env.step(np.zeros((2, r.n)))
    before = np.array(env.sim.joint_vel, copy=True)
    a = np.zeros((2, r.n))
    a[0] = 3.0                                          # world 0 jolts, world 1 holds
    env.step(a)
    assert np.allclose(env.joint_vel_before, before)
    want = (((np.asarray(env.sim.joint_vel) - before) / r.dt) ** 2).mean(1)
    got = TERMS["joint_acc"](env)
    assert np.allclose(got, want) and got[0] > 10 * max(got[1], 1e-6)
    plain = Env(r, base, 1, evaluate=True)              # not weighted: nothing kept
    plain.reset()
    plain.step(np.zeros((1, r.n)))
    assert not hasattr(plain, "joint_vel_before")


def test_tumble_spin_range():
    """[disturb] tumble_spin = [lo, hi]: each step's knocks spin at a rate drawn from the range (recovery training over
    a spread of knock sizes); a plain number stays one size."""
    r = load_robot(TINY, n_variants=1)
    base = load_task("walk-biped")
    got = []
    for spin in ([2.0, 9.0], 5.0):
        task = dict(base, disturb={"tumble_every_s": [0.02, 0.02], "tumble_spin": spin, "sensor_noise": False})
        env = Env(r, task, 1, seed=1)
        env.reset()
        seen = []
        orig = env.sim.tumble
        env.sim.tumble = lambda sel, s, lift=0.0, feet=None: (seen.append(s), orig(sel, s, lift, feet=feet))
        for _ in range(12):
            env.step(np.zeros((1, r.n)))
        got.append(seen)
    assert len(set(got[0])) > 1 and all(2.0 <= s <= 9.0 for s in got[0])
    assert set(got[1]) == {5.0}
