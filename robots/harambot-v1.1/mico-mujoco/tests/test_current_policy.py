"""Current is a separate constraint on all motions, including a failed catch."""
import json
from pathlib import Path

import numpy as np
import pytest

from mico.current_policy import CurrentPolicy, SKATE_ROLES
from mico.env import ACT_JOINTS, TASKS, MicoWalkEnv, robot_like, task_config
from mico.servo import BUS_BUDGET_A, current_reward, motor_torque, supply_current
from mico.stability import within_budget

ROOT = Path(__file__).resolve().parents[1]
ROLES = (*TASKS, *SKATE_ROLES)


def paths():
    manifest = ROOT / "runs/studio_policies.json"
    if not manifest.exists():
        pytest.skip("No Studio checkpoints")
    return {k: str(manifest.parent / v) for k, v in json.loads(manifest.read_text()).items()}


@pytest.mark.parametrize("role", ROLES)
def test_trained_policy_preserves_small_actions_and_reduces_overload(role):
    cfg = task_config("walk") if role in SKATE_ROLES else task_config(role, **robot_like())
    ctrl = CurrentPolicy()
    q = np.zeros(len(ACT_JOINTS))
    safe = q + .01
    assert ctrl.apply(role, safe, q, q, cfg) is safe
    assert not ctrl.limited
    delta = np.where(np.arange(len(q)) % 2, -.3, .3)
    written = ctrl.apply(role, delta, q, q, cfg)
    assert ctrl.limited and ctrl.count == 1
    assert np.all((written / delta >= 0) & (written / delta <= 1))

    def peak(t):
        torque = motor_torque(np, t, q, q, cfg.servo_kp, cfg.supply_voltage, kd=cfg.servo_kd)
        return supply_current(np, torque, q, cfg.supply_voltage)

    assert peak(delta) > BUS_BUDGET_A
    assert 0 < peak(written) < BUS_BUDGET_A


def test_budget_is_strict_for_every_role_and_does_not_ignore_failures():
    from scripts.compare_stability import compare

    assert within_budget(19.999) and not within_budget(20.)
    assert not within_budget(20., 25.) and not within_budget(11., 10.)
    assert not within_budget(float("nan"))
    old = dict(task="walk", terrain="flat", seed=1, push=1.5, delay_ms=10, duration=10, completed=False,
               passed=False, fall="walk", motion=dict(failed=False), command=dict(failed=False), demand=dict(peak_a=17.))
    row = compare([old], [dict(old, demand=dict(peak_a=22.))])["walk"]
    assert row["candidate"]["worst_attempt_a"] == 22.
    assert "over_budget" in row["regressions"]


def test_delayed_held_command_counts_in_training_and_reset_clears_peak():
    env = MicoWalkEnv(config=task_config("walk", randomize=False, action_delay=(.008, .016)))
    env.reset(seed=700)
    env.targets = env.data.qpos[env.act_qpos] + .3
    env.delay_substeps = 1  # expose a single 2 ms sample of the overloaded previous command
    torque = motor_torque(np, env.targets, env.data.qpos[env.act_qpos], env.data.qvel[env.act_qvel])
    expected = supply_current(np, torque, env.data.qvel[env.act_qvel], env.cfg.supply_voltage)
    env.step(np.zeros(len(ACT_JOINTS)))
    assert env.command_peak_a == pytest.approx(expected)
    assert env.peak_a > 20. > env.bus_current_a
    assert env.episode_terms["current"] == pytest.approx(current_reward(np, expected))
    assert env.episode_terms["current"] < 0 and current_reward(np, 18.) == 0
    assert env.current_policy is None  # raw PPO learns from the overload
    env.reset(seed=700)
    assert env.command_peak_a == env.bus_current_a == env.peak_a == 0.
    env.close()


def test_single_policy_and_combined_handoff_keep_measured_voltage_and_clear_history():
    from mico.skills import SkillController

    env = MicoWalkEnv(config=task_config("walk", randomize=False, supply_voltage=8.4, **robot_like()))
    env.reset(seed=700)
    ctrl = SkillController(env, {"walk": None, "run": None})
    assert all(c.supply_voltage == 8.4 for c in ctrl.configs.values())
    env.step(np.zeros(len(ACT_JOINTS)))
    history = env.current_policy
    assert history is not None
    ctrl.set_command([.45, 0., 0.])
    env.step(np.zeros(len(ACT_JOINTS)))
    assert env.current_policy is history
    env.reset(seed=700)
    assert env.current_policy is None and env.peak_a == 0.
    env.close()


@pytest.mark.parametrize("stage,terrain,seed,delay,phase,angle", [
    ("start", "flat", 191753, 14, 19, 23.354288225422607),  # 29.19 A before the fall
    ("start", "flat", 191756, 10, 12, -60.43861240900157),  # late impact during the brace
    ("walk", "rough", 191754, 16, 0, -111.37536966553112),  # 22.24 A on a successful catch
])
def test_big_push_peak_includes_failed_attempts(stage, terrain, seed, delay, phase, angle):
    from scripts.eval_walk_recovery import trial
    row = trial(paths(), (terrain, stage, seed, delay, phase, angle, 1.5), .22)
    assert row["pushed"] and row["current_ok"] and 0 < row["peak_a"] < 20.
    if stage == "walk":
        assert row["passed"] and row["hand"]


@pytest.mark.parametrize("side,seed,delay", [("left_leg", 14228, 14), ("right_leg", 14226, 10)])
def test_loaded_rollerblade_turns_stay_within_budget(side, seed, delay):
    from scripts.eval_stability import trial
    row = trial(paths(), side, "flat", delay, seed, .1)
    assert row["limited_steps"] and row["current_ok"]
    assert row["completed"] and row["quiet"]
