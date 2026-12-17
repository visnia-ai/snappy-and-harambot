"""A reference motion recorded where it happens ([reference] in_place, 2026-10-22: the HD-1910 hanging-hip crab's
scripted climb onto a step, robots/crab-hd1910-hang/analysis/climb_search.py): on a task's terrain its starts keep the
reference's own position and heading (a point of it, or standing at its first frame), nothing is moved onto the
terrain or turned; track_position pays for being where it is, and max_position_error ends an episode that strays.
On the tiny fixture robot."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from robogym import starts
from robogym.robot import load_robot
from robogym.starts import mjcf_hash
from robogym.tasks import TERMS, Env, load_task

FIXTURES = Path(__file__).parent / "fixtures"
TINY = str(FIXTURES / "tiny_biped.toml")
X0, Y0, YAW = -0.4, -0.3, math.radians(30.0)       # where the made-up motion happens: before the terrain's first riser


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(starts, "CACHE", tmp_path / "cache")


def robot_with_walk(tmp_path):
    """The fixture robot with a made-up reference: standing, moving 5 cm along its heading (30 deg) from (X0, Y0)."""
    plain = load_robot(TINY, n_variants=1)
    b = plain.base_qpos
    rows = []
    for k in range(40):
        q = plain.settled_qpos.copy()
        s = 0.05 * k / 39
        q[b], q[b + 1] = X0 + s * math.cos(YAW), Y0 + s * math.sin(YAW)
        q[b + 3:b + 7] = [math.cos(YAW / 2), 0.0, 0.0, math.sin(YAW / 2)]
        rows.append(q)
    ref = tmp_path / "walk.npz"
    np.savez(ref, qpos=np.array(rows), dt=plain.dt, mjcf_sha256=mjcf_hash(plain.extras["mjcf"]))
    text = Path(TINY).read_text().replace('mjcf = "tiny_biped.xml"', f'mjcf = "{FIXTURES / "tiny_biped.xml"}"')
    text += f'\n[references.walk]\nfile = "{ref}"\n'
    path = tmp_path / "tiny.toml"
    path.write_text(text)
    return load_robot(str(path), n_variants=1), np.array(rows)


def task_on_steps(in_place=True, noise=0.0):
    task = dict(load_task("walk-v4"), name="in-place-test", episode_s=5.0, disturb={},
                terrain={"length": 4.0, "cell": 0.02, "seed": 0, "start_margin": 0.1, "start_end_margin": 0.5,
                         "band": [{"name": "steps", "kind": "steps", "width": 1.0, "risers": [0.03, 0.03], "tread": 0.5}]},
                start={"states": {"home": 0.5, "reference": 0.5}, "joint_noise": 0.0, "reference_noise": 0.0},
                reference={"name": "walk", "in_place": in_place, "in_place_noise": noise, "home_at_start": True,
                           "grace_s": 0.1, "max_position_error": 0.5},
                rewards={"track_position": 1.0, "track_pose": 1.0},
                termination={"max_tilt_deg": 180.0, "min_height": 0.0})
    return task


def test_in_place_starts_keep_the_references_position_and_heading(tmp_path):
    robot, ref = robot_with_walk(tmp_path)
    b = robot.base_qpos
    env = Env(robot, task_on_steps(), 64, seed=0)
    env.reset()
    q = np.asarray(env.sim.qpos)
    i = np.round(np.asarray(env.ref_t) / robot.dt).astype(int)
    assert len(set(i)) > 5 and (i == 0).any()                          # standing starts (frame 0) and points of it
    assert np.allclose(q[:, b:b + 2], ref[i, b:b + 2], atol=1e-9)      # where the reference was, not moved
    assert np.allclose(q[:, b + 3:b + 7], ref[i, b + 3:b + 7], atol=1e-9)   # its heading, not turned
    # the evaluation's standing start: the reference's first frame
    ev = Env(robot, task_on_steps(), 4, seed=0, evaluate=True)
    ev.reset()
    assert np.allclose(np.asarray(ev.sim.qpos)[:, b:b + 2], ref[0, b:b + 2]) and np.allclose(ev.ref_t, 0.0)
    # with a little noise: within it
    noisy = Env(robot, task_on_steps(noise=0.01), 64, seed=1)
    noisy.reset()
    qn = np.asarray(noisy.sim.qpos)
    i = np.round(np.asarray(noisy.ref_t) / robot.dt).astype(int)
    d = np.abs(qn[:, b:b + 2] - ref[i, b:b + 2])
    assert d.max() <= 0.01 + 1e-9 and d.max() > 0.001
    # without in_place, as before: turned to random headings and moved onto the terrain's band
    other = Env(robot, task_on_steps(in_place=False), 64, seed=0)
    other.reset()
    qo = np.asarray(other.sim.qpos)
    assert np.abs(qo[:, b] - X0).max() > 0.2
    for e in (env, ev, noisy, other):
        e.close()


def test_track_position_pays_for_being_there_and_max_position_error_ends_strays(tmp_path):
    robot, ref = robot_with_walk(tmp_path)
    b = robot.base_qpos
    env = Env(robot, task_on_steps(), 8, seed=0)
    k = 20
    env.reset_to(np.tile(ref[k], (8, 1)), ref_t=k * robot.dt)
    assert np.allclose(TERMS["track_position"](env), 1.0, atol=1e-9)
    assert not env._terminated().any()
    shifted = np.tile(ref[k], (8, 1))
    shifted[:, b] += 2.0 * env.h                                       # two standing heights off
    env.sim.set_state(None, shifted)
    env._read()
    assert TERMS["track_position"](env).max() < math.exp(-4.0 / 0.5) + 1e-9
    assert env._terminated().all()                                     # past max_position_error (0.5 heights)
    env.ref_t[:] = 0.05                                                # inside the grace time: carry on
    assert not env._terminated().any()
    env.close()


def test_track_heading_pays_for_facing_the_references_way(tmp_path):
    """track_heading: 1 facing the reference's heading (30 deg here), falling off with the wrapped angle off it."""
    robot, ref = robot_with_walk(tmp_path)
    b = robot.base_qpos
    env = Env(robot, task_on_steps(), 4, seed=0)
    k = 10
    env.reset_to(np.tile(ref[k], (4, 1)), ref_t=k * robot.dt)
    assert np.allclose(TERMS["track_heading"](env), 1.0, atol=1e-9)
    turned = np.tile(ref[k], (4, 1))
    for i, deg in enumerate((10.0, -10.0, 180.0, 360.0)):              # off by 10 deg either way, turned round, all round
        yaw = YAW + math.radians(deg)
        turned[i, b + 3:b + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    env.sim.set_state(None, turned)
    env._read()
    v = TERMS["track_heading"](env)
    want = math.exp(-math.radians(10.0) ** 2 / env.p["track_heading_sigma"])
    assert np.allclose(v[:2], want) and v[2] < 1e-6 and np.isclose(v[3], 1.0)
    env.close()
