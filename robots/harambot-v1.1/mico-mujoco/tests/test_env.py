import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import mico  # noqa: F401  (registers MicoWalk-v0)
from mico.env import OBS_DIM, MicoWalkEnv, WalkConfig


def test_gymnasium_api():
    check_env(MicoWalkEnv(), skip_render_check=True)


def test_registered():
    env = gym.make("MicoWalk-v0")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)


def test_stands_with_zero_action_without_pushes():
    env = MicoWalkEnv(config=WalkConfig(randomize=False, obs_noise=0.0, episode_seconds=5.0))
    env.reset(seed=0)
    for _ in range(env.max_steps):
        obs, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
        assert not terminated
    assert truncated and "episode_terms" in info


def test_falls_and_terminates_under_random_actions():
    env = MicoWalkEnv()
    env.reset(seed=1)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, _ = env.step(np.ones(env.action_space.shape))
        if terminated or truncated:
            break
    assert terminated


def test_forward_command_means_facing_direction():
    """The robot faces body -Y; a forward command must reward motion along that axis."""
    env = MicoWalkEnv(config=WalkConfig(randomize=False, obs_noise=0.0))
    env.reset(seed=3)
    env.command = np.array([0.2, 0.0, 0.0])
    R = env.data.xmat[env.torso_id].reshape(3, 3)
    forward_world = -R[:, 1]
    forward_world[2] = 0
    forward_world /= np.linalg.norm(forward_world)
    env.data.qvel[0:3] = 0.2 * forward_world
    terms = env._walk_terms(np.zeros(env.action_space.shape), np.ones(2, dtype=bool), 0)
    assert terms["tracking_lin_vel"] > 0.99
    env.data.qvel[0:3] = 0.2 * R[:, 0]  # sideways (robot's left) must not count as forward
    terms = env._walk_terms(np.zeros(env.action_space.shape), np.ones(2, dtype=bool), 0)
    assert terms["tracking_lin_vel"] < 0.2


def test_stream_publishes_pose(tmp_path):
    from mico.env import stream_row_size

    nq = MicoWalkEnv().model.nq
    path = tmp_path / "stream.bin"
    np.memmap(path, dtype=np.float64, mode="w+", shape=(2, stream_row_size(nq))).flush()
    env = MicoWalkEnv(stream_path=path, stream_index=1)
    env.reset(seed=0)
    env.step(np.zeros(env.action_space.shape))
    rows = np.memmap(path, dtype=np.float64, mode="r", shape=(2, stream_row_size(nq)))
    assert np.allclose(rows[1, :nq], env.data.qpos)
    assert not np.any(rows[0])


def test_cute_reference_motion_is_followed_with_zero_action():
    """Arms swing in opposite directions and the robot stays up while doing it."""
    from mico.env import STYLE_JOINTS

    env = MicoWalkEnv(config=WalkConfig(randomize=False, obs_noise=0.0, episode_seconds=4.0))
    env.reset(seed=0)
    env.command = np.array([0.2, 0.0, 0.0])
    sp_l, sp_r = STYLE_JOINTS.index("left_shoulder_pitch"), STYLE_JOINTS.index("right_shoulder_pitch")
    for _ in range(env.max_steps):
        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        assert not terminated
    assert info["episode_terms"]["style"] > 0.5 * env.max_steps * env.cfg.rewards["style"]
    # Same joint value on mirrored axes = opposite physical swing.
    ref = env.style_reference()
    assert ref[sp_l] == ref[sp_r]


# ---------------------------------------------------------------------------------------------- tasks
def test_every_task_shares_the_observation_layout():
    from mico.env import OBS_DIM, TASKS, task_config

    for task in TASKS:
        env = MicoWalkEnv(config=task_config(task))
        obs, _ = env.reset(seed=0)
        assert obs.shape == (OBS_DIM,) == env.observation_space.shape
        obs, *_ = env.step(np.zeros(env.action_space.shape))
        assert np.all(np.isfinite(obs))


def test_getup_starts_on_the_floor_and_tracks_the_reference():
    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("getup", init_states=(("fallen", 1.0),)))
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        assert env.data.qpos[2] < 0.12 and obs[-1] == 0.0  # lying down, at the start of the reference
        for _ in range(int(env.cfg.track_grace / env.dt) - 1):  # no termination while it may roll face down
            obs, _, terminated, _, _ = env.step(env.action_space.sample())
            assert not terminated
        assert 0.0 < obs[-1] < 1.0  # progress through the reference
    env = MicoWalkEnv(config=task_config("getup", init_states=(("reference", 1.0),), randomize=False, obs_noise=0.0))
    env.reset(seed=0)
    k = env._ref_index()
    np.testing.assert_allclose(env.data.qpos[env.act_qpos], env.ref_act[k], atol=0.06)  # a point of the reference


def test_posture_goal_switches_and_targets_the_sit_keyframe():
    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("posture", goal_seconds=(0.2, 0.2), init_states=(("sit", 1.0),)))
    obs, _ = env.reset(seed=0)
    goals = [env.goal]
    hold = env.goal_act[1] - env.default_act  # servo offsets of the sit pose
    for _ in range(30):
        obs, *_ = env.step(hold / env.action_scales)
        goals.append(env.goal)
    assert len(set(goals)) == 2 and obs[-1] == env.goal
    assert env.goal_height[1] < 0.1 < env.goal_height[0]


def test_somersault_counts_the_pitch_rotation():
    import mujoco
    import pytest

    from mico.env import quat_mul, task_config

    env = MicoWalkEnv(config=task_config("somersault", randomize=False, obs_noise=0.0, init_states=(("walk_ready", 1.0),)))
    obs, _ = env.reset(seed=0)
    assert env._pitch() == pytest.approx(0.0, abs=0.1) and env.rotation == 0.0 and obs[-1] == 0.0
    # Turn the robot forward (nose down, about its left-right axis) a full turn, in steps the policy rate allows.
    q0, rewards, completed = env.data.qpos.copy(), [], []
    for k in range(1, 42):  # just past a full turn
        a = 2 * np.pi * k / 40
        env.data.qpos[:] = q0
        env.data.qpos[3:7] = quat_mul(q0[3:7], np.array([np.cos(a / 2), np.sin(a / 2), 0.0, 0.0]))
        mujoco.mj_forward(env.model, env.data)
        terms, _ = env._somersault_terms(np.zeros(env.action_space.shape))
        rewards.append(terms["rotation"])
        completed.append(terms["completed"])
    assert env.rotation == pytest.approx(2 * np.pi * 41 / 40, abs=1e-6) and min(rewards[:30]) > 0  # forward: positive
    assert sum(completed) == 1.0  # once, on coming up past somersault_turn


def test_somersault_reference_goes_over_the_head_and_starts_inside_it():
    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("somersault", init_states=(("reference", 1.0),), randomize=False, obs_noise=0.0))
    assert env.ref_turned[-1] > env.cfg.somersault_turn and abs(env.ref_turned[0]) < 0.01
    # The kinematic rise retains the roll's final heading; walk_ready height, joints and torso tilt still match.
    pose_indices = np.r_[2, env.act_qpos]
    np.testing.assert_allclose(env.ref_qpos[-1][pose_indices], env.keyframes["walk_ready"][pose_indices], atol=0.02)
    np.testing.assert_allclose(env.ref_gravity[-1], [0, 0, -1], atol=0.02)
    assert env.ref_duration < env.cfg.episode_seconds
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        k = env._ref_index()
        assert env.rotation == env.ref_turned[k] and obs[-1] == min(k * env.dt / env.ref_duration, 1.0)
        np.testing.assert_allclose(env.data.qpos[env.act_qpos], env.ref_act[k], atol=0.06)
        np.testing.assert_allclose(env.data.qvel[3:], env.ref_qvel[k][3:], atol=1e-9)  # moving as the reference


def test_somersault_roll_starts_stay_in_the_roll():
    from mico.env import task_config

    cfg = task_config("somersault", init_states=(("roll", 1.0),), randomize=False, obs_noise=0.0)
    env = MicoWalkEnv(config=cfg)
    assert 0 < env.ref_roll_steps < len(env.ref_qpos)  # the simulated roll, not the kinematic rise after it
    for seed in range(20):
        env.reset(seed=seed)
        assert env._ref_index() < env.ref_roll_steps and env.rotation == env.ref_turned[env._ref_index()]


def test_somersault_zero_action_plays_the_reference():
    """Actions are offsets around the reference's servo angles: zero actions are the reference's targets, and
    action_for_ctrl gives the action that keeps the current targets (for switching policies)."""
    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("somersault", init_states=(("walk_ready", 1.0),), randomize=False,
                                         obs_noise=0.0))
    env.reset(seed=0)
    for k in range(30):
        env.step(np.zeros(env.action_space.shape))
        np.testing.assert_allclose(env.targets, np.clip(env.ref_act[k + 1], env.ctrl_lo, env.ctrl_hi), atol=1e-9)
    targets = env.targets.copy()
    env.apply_action(env.action_for_ctrl())
    np.testing.assert_allclose(env.targets, targets, atol=1e-9)


def test_somersault_rewards_flat_soles_on_the_floor_as_the_reference():
    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("somersault", init_states=(("walk_ready", 1.0),), randomize=False,
                                         obs_noise=0.0, init_joint_noise=0.0, init_base_velocity=0.0,
                                         init_base_angvel=0.0))
    env.reset(seed=0)
    env.step(np.zeros(env.action_space.shape))
    terms = env._somersault_terms(np.zeros(env.action_space.shape))[0]
    assert terms["feet_flat"] > 1.9  # both soles flat on the floor
    assert terms["track_feet"] > 0.9  # as the reference's, which starts standing


def test_reference_made_for_another_model_is_refused(tmp_path):
    import mujoco

    from mico.env import SCENE_XML, load_reference, model_hash

    env = MicoWalkEnv(config=WalkConfig())
    m, mid = env.model, env.model_id
    assert mid == model_hash(mujoco.MjModel.from_xml_path(str(SCENE_XML)))  # the model as built, before BAM
    path = tmp_path / "somersault_reference.npz"
    qpos = np.tile(env.init_qpos, (3, 1))
    np.savez(path, qpos=qpos, model_hash=mid)
    assert load_reference(path, m, mid)[2] is None
    np.savez(path, qpos=qpos, model_hash="0123456789abcdef")
    assert "another version" in load_reference(path, m, mid)[2]
    np.savez(path, qpos=qpos[:, :-1])  # an older file without a hash, for a model with more joints
    assert "qpos" in load_reference(path, m, mid)[2]
    assert "missing" in load_reference(tmp_path / "getup_reference.npz", m, mid)[2]


def test_action_for_ctrl_reproduces_the_servo_targets():
    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("walk", randomize=False))
    env.reset(seed=0)
    env.apply_action(np.full(env.action_space.shape, 0.3))
    ctrl = env.data.ctrl.copy()
    env.set_config(task_config("getup", randomize=False))
    env.apply_action(env.action_for_ctrl())
    np.testing.assert_allclose(env.data.ctrl, ctrl, atol=1e-9)


def test_knuckle_walk_holds_its_stance_on_hands_and_feet():
    """From the stance with a zero action the robot stays on its hands and feet, nothing else touching, and the
    hands count as feet there and as undesired contacts elsewhere."""
    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("knuckle_walk", init_states=(("fours", 1.0),), randomize=False,
                                         obs_noise=0.0, push_velocity=0.0, episode_seconds=3.0))
    env.reset(seed=0)
    assert 0.1 < env.fours_height < env.keyframes["walk_ready"][2] and 0.3 < -env.fours_gravity[2] < 0.6  # leaning
    for _ in range(env.max_steps):
        _, reward, terminated, truncated, _ = env.step(np.zeros(env.action_space.shape))
        assert not terminated and np.isfinite(reward)
    limbs, fatal, undesired, head = env._contacts(hands=True)
    assert limbs.all() and not fatal and undesired == 0 and not head
    assert env._contacts()[2] >= 2  # walking upright, the hands on the floor are undesired
    assert abs(env.data.qpos[2] - env.fours_height) < 0.01 and np.linalg.norm(env.data.qpos[0:2]) < 0.02


def test_skill_controller_goes_on_all_fours_and_gets_up_from_there():
    """fours() switches to the knuckle-walk policy (the command follows), the stance's lean doesn't count as down,
    and stand() hands over to the getup policy from the all-fours part of its reference."""
    import mujoco
    import pytest

    from mico.env import ACT_JOINTS, task_config
    from mico.skills import SkillController, make_sim

    class Zero:  # a policy holding its task's zero action
        def __init__(self, task):
            self.task, self.label = task, task

        def act(self, obs):
            return np.zeros(len(ACT_JOINTS))

    env = make_sim()
    if "getup" in env.reference_problems:
        pytest.skip(env.reference_problems["getup"])
    ctl = SkillController(env, {t: Zero(t) for t in ("walk", "knuckle_walk", "getup")})
    ctl.set_command([0.1, 0.0, 0.2])
    ctl.fours()
    assert ctl.state == "fours" and env.cfg.task == "knuckle_walk"
    assert not ctl.command.any() and not env.command.any()
    ctl.set_command([0.1, 0.0, 0.0])
    assert np.allclose(env.command, [0.1, 0.0, 0.0])
    env.data.qpos[:], env.data.qvel[:] = env.fours[0], 0.0  # on all fours already
    env.targets = env.fours_act.copy()
    mujoco.mj_forward(env.model, env.data)
    for _ in range(25):
        ctl.step()
    assert ctl.state == "fours"
    ctl.stand()
    assert ctl.state == "fours_up" and env.cfg.task == "getup"
    assert env.ref_t > task_config("getup").track_grace  # past the prone start: the all-fours part


def test_getup_starts_on_all_fours_at_the_references_all_fours_point():
    """The getup reference passes through the knuckle-walking stance, and getup trains from that stance: a start
    there begins where the reference is on all fours, so standing up from knuckle walking is part of the task."""
    import pytest

    from mico.env import task_config

    env = MicoWalkEnv(config=task_config("getup", init_states=(("fours", 1.0),), randomize=False, obs_noise=0.0,
                                         init_joint_noise=0.0, init_base_velocity=0.0, init_base_angvel=0.0))
    if "getup" in env.reference_problems:
        pytest.skip(env.reference_problems["getup"])
    env.reset(seed=0)
    assert env.cfg.track_grace < env.ref_t < env.ref_duration and env.ref_t == env.fours_ref_t
    terms, strayed = env._getup_terms(np.zeros(env.action_space.shape))
    assert not strayed and min(terms["track_pose"], terms["track_height"], terms["track_orientation"]) > 0.85
