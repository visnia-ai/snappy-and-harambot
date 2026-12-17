"""The robot's control loop in the simulator (TaskConfig.action_delay, target_filter): off by default, the limiter
equal to the runtime's, the delay holding the previous targets."""
import sys
from pathlib import Path

import numpy as np
import pytest

from mico.env import ARM_JOINTS, LEG_JOINTS, MicoWalkEnv, TaskConfig, runtime_limit_targets, task_config

HARDWARE = Path(__file__).resolve().parents[2] / "hardware"


def quiet(**kw):
    return task_config("walk", randomize=False, obs_noise=0.0, push_velocity=0.0, **kw)


def test_off_by_default():
    cfg = TaskConfig()
    assert cfg.action_delay == (0.0, 0.0) and cfg.target_filter is False
    env = MicoWalkEnv(config=quiet())
    env.reset(seed=1)
    assert env.delay_substeps == 0


def test_limiter_matches_the_runtime():
    sys.path.insert(0, str(HARDWARE))
    try:
        from harambot_runtime import robot
    except Exception as e:  # the runtime's own imports are the Pi's
        pytest.skip(f"harambot_runtime not importable here: {e}")
    rng = np.random.default_rng(0)
    n = len(LEG_JOINTS) + len(ARM_JOINTS) + 3
    for command in ([0.0, 0.0, 0.0], [0.2, 0.0, 0.1], [0.05, 0.15, 0.0]):
        for _ in range(20):
            prev, new = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
            want = robot.limit_targets(prev, new, walk_command=np.array(command))
            assert np.allclose(runtime_limit_targets(np, prev, new, np.array(command), robot.PERIOD, True), want, atol=1e-12)
            want = robot.limit_targets(prev, new)
            assert np.allclose(runtime_limit_targets(np, prev, new, np.array(command), robot.PERIOD, False), want, atol=1e-12)


def test_delay_holds_the_previous_targets():
    arm = len(LEG_JOINTS)  # left shoulder pitch
    moved = {}
    for name, delay in (("none", 0.0), ("14ms", 0.014), ("step", 0.020)):
        env = MicoWalkEnv(config=quiet(action_delay=(delay, delay)))
        env.reset(seed=3)
        assert env.delay_substeps == round(delay / env.model.opt.timestep)
        zero = np.zeros(env.action_space.shape[0])
        for _ in range(25):
            env.step(zero, advance_phase=False)
        q0 = env.data.qpos[env.act_qpos][arm]
        kick = zero.copy()
        kick[arm] = 1.0
        env.step(kick, advance_phase=False)
        moved[name] = abs(env.data.qpos[env.act_qpos][arm] - q0)
    assert moved["none"] > 2 * moved["14ms"] > 0
    assert moved["step"] < 1e-3 < moved["none"]


def test_filter_slows_leg_targets():
    env = MicoWalkEnv(config=quiet(target_filter=True))
    env.reset(seed=3)
    before = env.targets.copy()
    env.step(np.ones(env.action_space.shape[0]), advance_phase=False)
    step = np.abs(env.targets - before)
    assert step[: len(LEG_JOINTS)].max() <= 4.0 * env.dt + 1e-9
    assert step.max() <= 0.3 + 1e-9


def test_policy_evaluator_projects_speed_on_the_robot_forward_and_left_axes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_hardware_policies import speed_in_command_frame

    rotation = np.eye(3)
    velocity = np.array([.08, -.22, 0., 0., 0., .4])
    assert speed_in_command_frame(rotation, velocity, (.2, 0., 0.)) == pytest.approx(.22)
    assert speed_in_command_frame(rotation, velocity, (0., .08, 0.)) == pytest.approx(.08)
    assert speed_in_command_frame(rotation, velocity, (0., -.08, 0.)) == pytest.approx(-.08)
    assert speed_in_command_frame(rotation, velocity, (0., 0., .5)) == pytest.approx(.4)
