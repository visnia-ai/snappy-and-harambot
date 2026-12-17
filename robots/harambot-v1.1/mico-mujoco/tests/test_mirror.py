"""mico/mirror.py against the model: a mirrored pose is the mirrored robot, and mirrored actions give mirrored
observations in the simulator."""
import mujoco
import numpy as np
import pytest

from mico.env import ACT_JOINTS, OBS_DIM, MicoWalkEnv, task_config
from mico.mirror import JOINT_PERM, JOINT_SIGN, mirror_action, mirror_normalized_obs, mirror_obs

QUIET = dict(randomize=False, obs_noise=0.0, init_joint_noise=0.0, init_base_velocity=0.0, init_base_angvel=0.0)


def swap(name):
    return name.replace("left", "\0").replace("right", "left").replace("\0", "right")


def test_twice_is_identity():
    rng = np.random.default_rng(0)
    obs, act = rng.normal(size=(5, OBS_DIM)), rng.normal(size=(5, len(ACT_JOINTS)))
    assert np.allclose(mirror_obs(mirror_obs(obs)), obs) and np.allclose(mirror_action(mirror_action(act)), act)
    import torch
    mean, var = torch.tensor(rng.normal(size=OBS_DIM)), torch.tensor(rng.uniform(0.1, 2, size=OBS_DIM))
    o = torch.tensor(obs)
    assert torch.allclose(mirror_normalized_obs(mirror_normalized_obs(o, mean, var), mean, var), o)
    assert not torch.allclose(mirror_normalized_obs(o, mean, var), o)


def test_mirrored_pose_is_the_mirrored_robot():
    env = MicoWalkEnv(config=task_config("walk", **QUIET))
    m = env.model
    names = [m.body(i).name for i in range(m.nbody)]
    pair = np.array([names.index(swap(n)) for n in names])

    def bodies(q):
        d = mujoco.MjData(m)
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[env.act_qpos] = q
        mujoco.mj_kinematics(m, d)
        return d.xpos.copy()

    zero = np.zeros(len(ACT_JOINTS))
    built = np.abs(bodies(zero) * [-1, 1, 1] - bodies(zero)[pair]).max()  # how far the model itself is from symmetric
    assert built < 0.03
    q = np.random.default_rng(1).uniform(-0.5, 0.5, len(ACT_JOINTS))
    assert np.abs(bodies(q) * [-1, 1, 1] - bodies(mirror_action(q))[pair]).max() < built + 1e-6
    wrong = q.copy()
    wrong[JOINT_PERM] = q  # swapped but not sign-changed
    assert np.abs(bodies(q) * [-1, 1, 1] - bodies(wrong)[pair]).max() > 0.02 + built
    assert np.allclose(env.default_act[JOINT_PERM] * JOINT_SIGN, env.default_act)


@pytest.mark.parametrize("task, command", [("walk", (0.1, 0.03, 0.3)), ("run", (0.45, 0.02, 0.2))])
def test_mirrored_actions_give_mirrored_observations(task, command):
    command = np.array(command)
    a, b = (MicoWalkEnv(config=task_config(task, **QUIET)) for _ in range(2))
    a.fixed_command, b.fixed_command = command, command * (1, -1, -1)
    for env, phase in ((a, 0.21), (b, 0.71)):  # half a cycle apart, off the run clock's 0.4 and 0.9 edges
        env.reset(seed=0)
        env.data.qpos[3:7] = (1, 0, 0, 0)
        mujoco.mj_forward(env.model, env.data)
        env.phase = phase
    rng = np.random.default_rng(1)
    for _ in range(10):
        act = rng.uniform(-0.5, 0.5, len(ACT_JOINTS))
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(mirror_action(act))
        # the model is not exactly symmetric, and the run's larger actions show it in the speeds once a foot lands
        # a little differently (gyro 0.3 in size here); angles and gravity stay close
        diff = np.abs(mirror_obs(oa) - ob)
        speeds = np.r_[0:3, 9 + len(ACT_JOINTS) : 9 + 2 * len(ACT_JOINTS)]
        assert np.delete(diff, speeds).max() < 0.02 and diff[speeds].max() < (0.02 if task == "walk" else 0.1)
        if task == "walk":  # running, a foot that slides a little differently costs up to 1
            assert abs(ra - rb) < 0.05
    assert np.abs(oa - ob).max() > 0.1  # and the mirror is not the identity


def test_symmetric_policy_acts_mirrored_on_mirrored_observations(tmp_path):
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO

    from mico.symmetric_policy import SymmetricPolicy

    class Stub(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (len(ACT_JOINTS),), np.float32)

        def reset(self, **_):
            return np.zeros(OBS_DIM, np.float32), {}

        def step(self, action):
            return np.zeros(OBS_DIM, np.float32), 0.0, False, False, {}

    model = PPO(SymmetricPolicy, Stub(), device="cpu", n_steps=8, batch_size=8)
    rng = np.random.default_rng(0)
    mean, var = rng.normal(size=OBS_DIM), rng.uniform(0.2, 2.0, size=OBS_DIM)
    with torch.no_grad():
        model.policy.obs_mean.copy_(torch.tensor(mean, dtype=torch.float32))
        model.policy.obs_var.copy_(torch.tensor(var, dtype=torch.float32))
    model.save(tmp_path / "model.zip")
    model = PPO.load(tmp_path / "model.zip", device="cpu")  # the buffers and the class come back with the file
    assert isinstance(model.policy, SymmetricPolicy)
    raw = rng.normal(size=(4, OBS_DIM))
    normalize = lambda o: ((o - mean) / np.sqrt(var + 1e-8)).astype(np.float32)
    act, _ = model.predict(normalize(raw), deterministic=True)
    mirrored, _ = model.predict(normalize(mirror_obs(raw)), deterministic=True)
    assert np.allclose(mirrored, mirror_action(act), atol=1e-5)
    plain = model.policy.mean_action(torch.tensor(normalize(raw))).detach().numpy()
    assert not np.allclose(np.clip(plain, -1, 1), act, atol=1e-3)  # the network itself is not symmetric
