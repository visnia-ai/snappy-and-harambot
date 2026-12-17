"""The MJX env (mico/mjx_env.py) must behave like MicoWalkEnv: same physics, observations and rewards."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("brax")

import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402

from mico.env import MicoWalkEnv, WalkConfig, task_config  # noqa: E402
from mico.mjx_env import MicoWalkMjx, wrap_for_training  # noqa: E402

COMMAND = np.array([0.15, 0.0, 0.3])


def paired_envs(task="walk", **mjx_kwargs):
    # BAM servos need the Warp backend; the JAX backend is compared with MuJoCo position actuators.
    servo = "bam" if mjx_kwargs.get("impl") == "warp" else "position"
    cfg = task_config(task, randomize=False, obs_noise=0.0, resample_seconds=(1e9, 1e9), goal_seconds=(1e9, 1e9),
                      init_joint_noise=0.0, init_base_velocity=0.0, init_base_angvel=0.0, servo=servo)
    cpu, gpu = MicoWalkEnv(config=cfg), MicoWalkMjx(config=cfg, **mjx_kwargs)
    state = jax.jit(gpu.reset)(jax.random.PRNGKey(0))
    command = COMMAND if task in ("walk", "knuckle_walk") else np.zeros(3)
    state.info.update(command=jnp.asarray(command, jnp.float32))
    state.info.update(style_ref=gpu.style_reference(state.info["phase"], state.info["command"]))
    # Start the CPU env from the MJX env's initial state.
    cpu.reset(seed=0)
    cpu.data.qpos[:] = np.asarray(state.pipeline_state.qpos)
    cpu.data.qvel[:] = 0
    mujoco.mj_forward(cpu.model, cpu.data)
    cpu.phase, cpu.command, cpu.goal = float(state.info["phase"]), command.copy(), int(state.info["goal"])
    cpu.ref_t = float(state.info["ref_t"])
    cpu.rotation, cpu.pitch = float(state.info["rotation"]), float(state.info["pitch"])
    return cpu, gpu, state


def sync(gpu, state, cpu):
    """Put the CPU env's state into the MJX state, so one step of each can be compared."""
    from mujoco import mjx

    data = state.pipeline_state.replace(qpos=jnp.asarray(cpu.data.qpos, jnp.float32),
                                        qvel=jnp.asarray(cpu.data.qvel, jnp.float32))
    state.info.update(phase=jnp.float32(cpu.phase), last_action=jnp.asarray(cpu.last_action, jnp.float32),
                      feet_air_time=jnp.asarray(cpu.feet_air_time, jnp.float32),
                      last_contact=jnp.asarray(cpu.last_contact), goal=jnp.int32(cpu.goal), ref_t=jnp.float32(cpu.ref_t),
                      rotation=jnp.float32(cpu.rotation), pitch=jnp.float32(cpu.pitch))
    # Same friction state on both sides, and both recompute the forces BAM reads from the current state (the
    # CPU env otherwise carries them over from its last step).
    sys = gpu.sys.tree_replace({"dof_frictionloss": jnp.asarray(cpu.model.dof_frictionloss, jnp.float32),
                                "dof_damping": jnp.asarray(cpu.model.dof_damping, jnp.float32)})
    mujoco.mj_forward(cpu.model, cpu.data)
    return state.replace(pipeline_state=mjx.forward(sys, data))


TRAIN_SOLVER = {"solver_iterations": 4, "ls_iterations": 8}


WARP = {"impl": "warp", "max_envs": 1}


@pytest.mark.parametrize("task, solver", [
    ("walk", {}), ("walk", TRAIN_SOLVER), ("walk", WARP), ("getup", WARP), ("posture", WARP), ("posture", TRAIN_SOLVER),
    ("somersault", WARP), ("knuckle_walk", WARP), ("knuckle_walk", TRAIN_SOLVER), ("pushup", WARP),
], ids=["walk-jax-model-solver", "walk-jax-train-solver", "walk-warp", "getup-warp", "posture-warp", "posture-jax",
        "somersault-warp", "knuckle-warp", "knuckle-jax", "pushup-warp"])
def test_matches_cpu_env(task, solver):
    """Over a 2 s rollout of the CPU env, each MJX step from the same state gives the same result, also with
    the solver iterations train_mjx.py uses (MuJoCo's Newton solver needs 2-4 here).

    (Free-running trajectories drift apart within a few steps: MJX generates slightly different contact
    points at touchdown, and a walking robot is chaotic.)"""
    cpu, gpu, state = paired_envs(task, **solver)
    step = jax.jit(gpu.step)
    rng = np.random.default_rng(0)
    prev_terms: dict[str, float] = {}
    bad = []
    for i in range(100):
        state = sync(gpu, state, cpu)
        a = rng.uniform(-0.5, 0.5, gpu.action_size)
        obs, reward, terminated, _, _ = cpu.step(a)
        state = step(state, jnp.asarray(a, jnp.float32))
        assert bool(state.done) == terminated
        if terminated:
            break
        qpos_err = np.abs(np.asarray(state.pipeline_state.qpos) - cpu.data.qpos).max()
        qvel_err = np.abs(np.asarray(state.pipeline_state.qvel) - cpu.data.qvel).max()
        terms = {k: v - prev_terms.get(k, 0.0) for k, v in cpu.episode_terms.items()}
        prev_terms = dict(cpu.episode_terms)
        if qpos_err > 1e-3 or qvel_err > 2e-3:  # a contact point differs: the step is not comparable
            bad.append(i)
            continue
        np.testing.assert_allclose(np.asarray(state.obs), obs, atol=0.02, err_msg=f"obs at step {i}")
        for k, v in terms.items():
            if k in ("feet_slip", "undesired_contacts", "contact_phase", "feet_air_time", "feet_down", "feet_flat"):  # contacts
                continue
            np.testing.assert_allclose(float(state.metrics[k]), v, atol=1e-3 + 0.02 * abs(v), err_msg=f"{k} at step {i}")
    # Steps where a contact point differs; a few more with the capped solver (velocity errors still ~1e-4)
    max_bad = (0.3 if solver != TRAIN_SOLVER else 0.45) * (i + 1)
    assert len(bad) <= max_bad, f"MJX and MuJoCo disagree on {len(bad)} of {i + 1} steps: {bad}"
    print(f"{i + 1 - len(bad)} of {i + 1} steps compared")


def test_foot_velocity_matches_mujoco():
    """Same state in both: the foot site velocity must match mj_objectVelocity."""
    cpu, gpu, state = paired_envs()
    for _ in range(5):
        cpu.step(np.full(gpu.action_size, 0.3))
    mujoco.mj_forward(cpu.model, cpu.data)  # after mj_step, cvel is from the start of the last substep
    state = sync(gpu, state, cpu)
    for i, sid in enumerate(cpu.foot_sites):
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(cpu.model, cpu.data, mujoco.mjtObj.mjOBJ_SITE, sid, vel, 0)
        assert np.abs(vel[3:]).max() > 1e-3  # actually moving
        np.testing.assert_allclose(np.asarray(gpu._site_velocity(state.pipeline_state, i)), vel[3:], atol=1e-4)


def test_warp_contact_sensors_match_contacts():
    """The contact sensors (Warp) count the same floor contacts as MicoWalkEnv._contacts."""
    cpu, gpu, state = paired_envs(impl="warp", max_envs=1)
    for _ in range(20):
        cpu.step(np.full(gpu.action_size, 0.3))
    mujoco.mj_forward(cpu.model, cpu.data)
    state = sync(gpu, state, cpu)
    foot, fatal, undesired, head = gpu._contacts(state.pipeline_state)
    cpu_foot, cpu_fatal, cpu_undesired, cpu_head = cpu._contacts()
    assert list(np.asarray(foot)) == list(cpu_foot) and bool(fatal) == cpu_fatal and int(undesired) == cpu_undesired
    assert bool(head) == cpu_head
    limbs, _, undesired, _ = gpu._contacts(state.pipeline_state, hands=True)  # on all fours: the hands are feet
    cpu_limbs, _, cpu_undesired, _ = cpu._contacts(hands=True)
    assert list(np.asarray(limbs)) == list(cpu_limbs) and int(undesired) == cpu_undesired


def test_hand_velocity_matches_mujoco():
    """Same state in both: the hand box velocity (knuckle_walk's slip) must match mj_objectVelocity."""
    cpu, gpu, state = paired_envs("knuckle_walk")
    for _ in range(5):
        cpu.step(np.full(gpu.action_size, 0.3))
    mujoco.mj_forward(cpu.model, cpu.data)
    state = sync(gpu, state, cpu)
    for i, g in enumerate(cpu.hand_geoms):
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(cpu.model, cpu.data, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
        assert np.abs(vel[3:]).max() > 1e-3  # actually moving
        np.testing.assert_allclose(np.asarray(gpu._hand_velocity(state.pipeline_state, i)), vel[3:], atol=1e-4)


@pytest.mark.parametrize("impl", ["jax", "warp"])
def test_auto_reset_draws_new_episodes(impl):
    cfg = WalkConfig(min_base_height=10.0, servo="bam" if impl == "warp" else "position",
                     target_filter=True, action_delay=(.008, .016))  # every step terminates
    gpu = MicoWalkMjx(config=cfg, impl=impl, max_envs=4)
    env = wrap_for_training(gpu, episode_length=1000)
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 4))
    step = jax.jit(env.step)
    yaws = []
    for _ in range(3):
        state = step(state, jnp.zeros((4, gpu.action_size)))
        assert np.all(np.asarray(state.done) == 1)
        assert np.all(np.asarray(state.info["step"]) == 0)  # reset happened
        np.testing.assert_array_equal(state.info["target_delta"], 0.)
        np.testing.assert_allclose(state.info["targets"], state.pipeline_state.qpos[:, gpu.act_qpos])
        np.testing.assert_array_equal(state.metrics["target_jitter"], 0.)
        yaws.append(np.asarray(state.pipeline_state.qpos[:, 6]))
    assert not np.allclose(yaws[0], yaws[1]) and not np.allclose(yaws[1], yaws[2])


def test_sb3_export_gives_the_same_actions(tmp_path):
    """A Brax policy saved by SB3Exporter acts like the Brax policy, loaded the way the studio loads it."""
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from mico.policy_export import OBS_EPS, SB3Exporter, network_factory

    env = MicoWalkEnv()  # (sizes from the env: they change when servos are added)
    obs_size, act_size = env.observation_space.shape[0], env.action_space.shape[0]
    nets = network_factory()(obs_size, act_size, preprocess_observations_fn=running_statistics.normalize)
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    norm = running_statistics.init_state(jax.ShapeDtypeStruct((obs_size,), jnp.float32), std_eps=OBS_EPS)
    norm = running_statistics.update(norm, jax.random.normal(k3, (512, obs_size)) * 3.0 + 1.0)
    params = (norm, nets.policy_network.init(k1), nets.value_network.init(k2))

    SB3Exporter().save(params, tmp_path / "model.zip", tmp_path / "vecnormalize.pkl")
    model = PPO.load(tmp_path / "model.zip", device="cpu")
    vn = VecNormalize.load(str(tmp_path / "vecnormalize.pkl"), DummyVecEnv([lambda: MicoWalkEnv()]))
    vn.training = False

    obs = np.asarray(jax.random.normal(jax.random.PRNGKey(1), (32, obs_size)) * 3.0 + 1.0, np.float32)
    brax_act, _ = ppo_networks.make_inference_fn(nets)(params, deterministic=True)(jnp.asarray(obs), jax.random.PRNGKey(2))
    sb3_act, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
    np.testing.assert_allclose(sb3_act, np.clip(np.asarray(brax_act), -1, 1), atol=1e-5)
    np.testing.assert_allclose(model.policy.log_std.detach().numpy(), np.asarray(params[1]["params"]["std_logparam"]["log_value"]), atol=1e-7)


def test_bam_training_penalizes_the_same_held_peak_as_cpu():
    """Exercise the compiled delay and reward calculation without an NVIDIA device."""
    from collections import namedtuple
    from types import SimpleNamespace
    from mico.servo import current_reward, supply_current

    MotorData = namedtuple("MotorData", ("qvel", "ctrl"))
    zero = jnp.zeros(19)
    full = jnp.ones(19)
    start = MotorData(zero, zero)
    # A speed change inside the simulated step distinguishes using the new
    # velocity from the one paired with the motor torque at the start.
    stub = SimpleNamespace(n_substeps=10, bam_act=jnp.arange(19), bam_dof=jnp.arange(19),
                           cfg=SimpleNamespace(supply_voltage=7.4),
                           _bam_step=lambda _, data, cmd, *args: MotorData(data.qvel + 1., cmd))

    @jax.jit
    def simulate(held, delay):
        _, peak = MicoWalkMjx._integrate_bam(stub, None, start, zero, None, None, None, held, delay)
        return peak, current_reward(jnp, peak)

    expected = supply_current(np, np.ones(19), np.zeros(19), 7.4)
    peak, reward = simulate(full, 1)
    assert float(peak) == pytest.approx(expected)
    assert float(reward) == pytest.approx(current_reward(np, expected), rel=1e-5)
    assert float(reward) < 0
    assert float(simulate(full, 0)[0]) == 0.
    assert float(simulate(None, None)[0]) == 0.
