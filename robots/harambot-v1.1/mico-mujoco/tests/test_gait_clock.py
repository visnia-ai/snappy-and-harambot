"""Only locomotion needs a periodic stride input."""
from types import SimpleNamespace

import numpy as np
import pytest

from mico.env import ACT_JOINTS, CYCLIC_TASKS, REFERENCE_TASKS, TASKS, task_config
from mico.skills import SkillController, make_sim


@pytest.fixture
def env():
    world = make_sim(hardware_fitted=True)
    yield world
    world.close()


def select(world, task):
    world.set_config(task_config(task, randomize=False, obs_noise=0., push_velocity=0.))
    world.restart_reference()


@pytest.mark.parametrize("task", TASKS)
def test_only_gaits_observe_a_stride(env, task):
    select(env, task)
    env.phase = 0.
    before, targets = env._obs(), env._action_base().copy()
    env.phase = .25
    after = env._obs()
    assert before.shape == after.shape == (69,)
    if task in ("walk", "run", "knuckle_walk"):
        np.testing.assert_allclose(before[-3:-1], [0., 1.], atol=1e-7)
        np.testing.assert_allclose(after[-3:-1], [1., 0.], atol=1e-7)
    else:
        np.testing.assert_array_equal(before[-3:-1], 0.)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(targets, env._action_base())


@pytest.mark.parametrize("task", REFERENCE_TASKS)
def test_motion_progress_still_reaches_policy(env, task):
    select(env, task)
    if task in CYCLIC_TASKS:
        env.ref_t = env.ref_intro_steps * env.dt + env.ref_cycle_duration * .25
    else:
        env.ref_t = env.ref_duration * .25
    np.testing.assert_allclose(env._obs()[-3:], [0., 0., .25], atol=1e-7)


def test_posture_keeps_goal_and_walk_clock_returns_after_switch(env):
    select(env, "posture")
    for goal in (1, 0):
        env.goal = goal
        np.testing.assert_array_equal(env._obs()[-3:], [0., 0., goal])
    select(env, "walk")
    env.phase = .25
    np.testing.assert_allclose(env._obs()[-3:-1], [1., 0.], atol=1e-7)


@pytest.mark.parametrize("gesture", ["salute", "wave"])
def test_gesture_keeps_standing_balance_while_arm_moves(env, gesture):
    ctl = SkillController(env, {"walk": SimpleNamespace(act=lambda obs: np.zeros(len(ACT_JOINTS)))})
    ctl.set_command([.15, 0., 0.])
    ctl.step()
    assert env.phase > 0.
    getattr(ctl, gesture)()
    assert env.phase == 0.
    start = env.targets.copy()
    for _ in range(20):
        ctl.step()
        assert ctl.state == gesture
        np.testing.assert_array_equal(ctl.obs[-3:-1], [0., 1.])
    arm = getattr(ctl, gesture+"_idx")
    assert np.max(np.abs(env.targets[arm] - start[arm])) > .05
    assert getattr(ctl, gesture+"_t") > 0.


def test_legacy_and_new_checkpoints_can_share_a_controller(env):
    import torch
    from mico.skills import uses_gait_clock

    layer = torch.nn.Linear(69, 8)
    model = SimpleNamespace(policy=SimpleNamespace(mlp_extractor=SimpleNamespace(policy_net=[layer])))
    policy = SimpleNamespace(model=model, act=lambda obs: np.zeros(len(ACT_JOINTS)))
    ctl = SkillController(env, {"walk": policy, "kick": policy})
    ctl.kick()
    np.testing.assert_array_equal(ctl.obs[-3:-1], [0., 1.])
    assert uses_gait_clock("kick", model)
    # A model trained with a mask can have arbitrary dormant first-layer weights.
    model.gait_clock = False
    ctl._enter("stand")
    ctl.kick()
    np.testing.assert_array_equal(ctl.obs[-3:-1], 0.)
    assert not uses_gait_clock("kick", model)
    del model.gait_clock
    with torch.no_grad():
        layer.weight[:, -3:-1].zero_()
    assert not uses_gait_clock("kick", model)
    assert uses_gait_clock("walk", model)
