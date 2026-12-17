"""The skill controller (robogym/skills.py) on the tiny fixture robot, with untrained policies exported the way the
trainer exports them: each policy gets its own observation layout, handovers keep the servo targets, and the states
follow what the robot does."""

from __future__ import annotations

import numpy as np
import pytest

from robogym import starts
from robogym.ppo import ActorCritic, export
from robogym.skills import OnnxSkill, SkillController, run_scenario
from robogym.tasks import Env

from test_skill_tasks import small, tiny_with_reference


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(starts, "CACHE", tmp_path / "cache")


@pytest.fixture
def skills(tmp_path):
    robot = tiny_with_reference(tmp_path / "robot", n_variants=1)
    policies = {}
    for kind, task_name in (("walk", "walk-biped"), ("getup", "getup-biped"), ("posture", "posture-biped")):
        task = small(task_name)
        env = Env(robot, task, 1)
        run = tmp_path / kind
        run.mkdir()
        export(ActorCritic(env.obs_dim, env.act_dim), robot, task, run, env.obs_dim, env)
        policies[kind] = OnnxSkill(run, robot)
        assert sum(k for _, k in policies[kind].meta["observation"]) == env.obs_dim
        env.close()
    return robot, policies


def test_each_policy_sees_its_own_observation(skills):
    robot, policies = skills
    ctl = SkillController(robot, policies)
    assert ctl.state == "stand" and ctl.observe().shape == (9 + 3 * robot.n + 2,)       # walk: with its clock
    ctl.sit()
    assert ctl.state == "sitting_down" and ctl.policy.task == "posture-biped"
    obs = ctl.observe()
    assert obs.shape == (9 + 3 * robot.n + 3,) and obs[-1] == 1.0                     # the goal input: sit
    ctl.stand()
    assert ctl.state == "standing_up" and ctl.policy.task == "getup-biped"
    assert ctl.observe()[-1] == 0.0                                                    # the reference, from its start
    ctl.close()


def test_handover_keeps_the_servo_targets(skills):
    robot, policies = skills
    ctl = SkillController(robot, policies)
    ctl.set_command([0.1, 0.0, 0.0])
    for _ in range(5):
        ctl.step()
    before = ctl.sim.target[0].copy()
    ctl.sit()                                                                          # walk -> posture
    p = ctl.policy
    assert np.allclose(p.home + p.scale * ctl.action, before, atol=1e-9)
    ctl.close()


def test_a_fall_switches_to_getup(skills):
    robot, policies = skills
    ctl = SkillController(robot, policies)
    b = robot.base_qpos
    q = ctl.sim.qpos[0].copy()
    q[b + 2] = 0.04
    q[b + 3:b + 7] = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]                  # lying face down
    ctl.sim.set_state(None, q[None])
    for _ in range(20):
        ctl.step()
    assert ctl.state == "getup" and any(s == "getup" for _, s in ctl.log)
    ctl.close()


def test_the_scenario_runs(skills):
    robot, policies = skills
    result = run_scenario(robot, policies, seed=0)
    assert set(result["checks"]) >= {"walk 4 s", "sits down", "stands up", "big push knocks it down"}
    assert result["log"][0] == (0.0, "stand")
