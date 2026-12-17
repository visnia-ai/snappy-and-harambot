"""A steady sweep is free, while repeated changes in target velocity cost reward."""
import numpy as np
import pytest

from mico.env import TASKS, MicoWalkEnv, target_jitter, task_config
from mico.rollerblade import skating_config
from mico.rollerblade_brake import braking_config
from mico.rollerblade_fast import fast_skating_config


def test_strokes_are_direction_invariant_and_bounded():
    step = np.radians([1., -1.])
    assert target_jitter(np, step, step, .02) == 0.
    assert target_jitter(np, step, -step, .02) == pytest.approx(.9)
    assert target_jitter(np, -step, step, .02) == pytest.approx(.9)
    assert target_jitter(np, 4*step, -4*step, .04) == pytest.approx(.9)
    assert 8. < target_jitter(np, 200*step, -200*step, .02) <= 9.
    np.testing.assert_allclose(target_jitter(np, np.stack([step, -step]), step, .02), [0., .9])


def test_defaults_and_legacy_reward_map():
    configs = [task_config(task) for task in TASKS] + [skating_config(), fast_skating_config(), braking_config()]
    assert all(cfg.rewards["target_jitter"] < 0 for cfg in configs)
    legacy = dict(configs[0].rewards)
    del legacy["target_jitter"]
    env = MicoWalkEnv(config=task_config("walk", rewards=legacy))
    env.reset(seed=2)
    env.step(np.zeros(19))
    assert "target_jitter" not in env.episode_terms


@pytest.mark.parametrize("filtered", [False, True])
def test_actual_targets_and_episode_reset(filtered):
    cfg = task_config("walk", target_filter=filtered, randomize=False, zero_command_prob=1.,
                      init_joint_noise=0., action_delay=(.01, .01))
    env = MicoWalkEnv(config=cfg)
    for seed in (12, 16):
        obs, _ = env.reset(seed=seed)
        assert obs.shape == (69,)
        writes = []
        cost = 0.
        for value in (0., .5, -.5, .25, 0.):
            # An extra preview in the same control tick must not count as a write.
            env.apply_action(np.full(19, .2))
            _, _, done, _, _ = env.step(np.full(19, value))
            assert not done
            writes.append(env.targets.copy())
            if len(writes) >= 3:
                delta = np.diff(writes[-3:], axis=0)
                cost += cfg.rewards["target_jitter"] * target_jitter(np, delta[1], delta[0], env.dt)
            assert env.episode_terms["target_jitter"] == pytest.approx(cost)
        assert cost < 0.


def test_unchanged_actions_do_not_hide_moving_reference():
    env = MicoWalkEnv(config=task_config("walk", randomize=False, zero_command_prob=1.))
    env.reset(seed=0)
    env.command[:] = (.22, 0., 0.)
    for _ in range(5):
        env.step(np.zeros(19))
    assert env.episode_terms["action_rate"] == 0.
    assert env.episode_terms["target_jitter"] < 0.
