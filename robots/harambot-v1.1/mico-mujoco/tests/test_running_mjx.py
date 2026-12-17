"""Targeted CPU/GPU reward parity for the running task, including both flight phases."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("brax")
import jax.numpy as jnp

from test_mjx_env import paired_envs, test_matches_cpu_env as compare_rollout


def test_running_warp_rollout_matches_cpu():
    compare_rollout("run", {"impl": "warp", "max_envs": 1})


def test_running_rewards_match_cpu_through_stride():
    from mico.env import heading_yaw

    cpu, gpu, state = paired_envs("run", impl="warp", max_envs=1)
    command = np.array([.45, 0., 0.])
    yaw = heading_yaw(cpu._base_rotation())
    cpu.data.qvel[:2] = .45 * np.array([np.cos(yaw), np.sin(yaw)])
    state = state.replace(pipeline_state=state.pipeline_state.replace(qvel=jnp.asarray(cpu.data.qvel, jnp.float32)))
    action = np.zeros(19)
    for phase, feet in [(0.2, [1, 0]), (.45, [0, 0]), (.7, [0, 1]), (.95, [0, 0])]:
        contact = np.array(feet, bool)
        cpu.phase, cpu.command = phase, command
        cpu.style_ref = cpu.style_reference()
        cpu.feet_air_time[:] = 0.
        cpu.last_contact[:] = False
        info = {**state.info, "phase": jnp.float32(phase), "command": jnp.asarray(command, jnp.float32),
                "style_ref": jnp.asarray(cpu.style_ref, jnp.float32),
                "feet_air_time": jnp.zeros(2), "last_contact": jnp.zeros(2, bool)}
        expected = cpu._walk_terms(action, contact, False)
        actual, _ = gpu._walk_terms(state.pipeline_state, info, jnp.asarray(action, jnp.float32),
                                    jnp.asarray(contact), jnp.float32(0))
        for key, value in expected.items():
            np.testing.assert_allclose(float(actual[key]), value, atol=1e-4, err_msg=key)
