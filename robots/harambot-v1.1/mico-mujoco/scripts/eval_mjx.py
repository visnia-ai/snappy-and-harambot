"""Evaluate a GPU-trained policy in the GPU env (MJX, MuJoCo Warp): many envs per start state, deterministic.

    uv run python scripts/remote.py eval runs/getup_ref_20261015_b --starts fallen,sit,walk_ready
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/eval_mjx.py --run runs/<name>        # on the server

Uses the run's latest Brax parameters (brax_params.pkl) and the task it was trained on (task.json). For each start
state: how many envs end standing (getup: upright, torso high, both feet down) or reach the goal, how many end
early (strayed from the reference / fell), how far along the reference they got, and the highest torso;
somersault: also how many went round once and how far they turned; knuckle_walk: per command held, how many fell,
how fast they went and turned, and how many end on all fours.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from mico.env import task_config  # noqa: E402
from mico.mjx_env import MicoWalkMjx  # noqa: E402
from mico.policy_export import network_factory  # noqa: E402
from mico.skills import Thresholds  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--starts", default=None,
                   help="start states, as in TaskConfig.init_states (default: fallen,sit,walk_ready; knuckle_walk: "
                        "fours,walk_ready)")
    p.add_argument("--n-envs", type=int, default=256)
    p.add_argument("--seconds", type=float, default=None, help="default: the task's episode length")
    p.add_argument("--impl", default="warp")
    args = p.parse_args()

    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    task = json.loads((args.run / "task.json").read_text())["task"] if (args.run / "task.json").exists() else "walk"
    with open(args.run / "brax_params.pkl", "rb") as f:
        saved = pickle.load(f)
    params = saved["params"]
    print(f"{args.run.name}: task {task}, policy at {saved['steps']:,} steps, {args.n_envs} envs per start, "
          f"{jax.devices()[0]}", flush=True)

    if task == "posture":
        return eval_posture(args, params)
    if task == "knuckle_walk":
        return eval_knuckle_walk(args, params)
    args.starts = args.starts or "fallen,sit,walk_ready"
    for start in args.starts.split(","):
        cfg = task_config(task, init_states=((start, 1.0),))
        env = MicoWalkMjx(config=cfg, impl=args.impl, max_envs=args.n_envs)
        nets = network_factory()(env.observation_size, env.action_size,
                                 preprocess_observations_fn=running_statistics.normalize)
        policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
        n_steps = int((args.seconds or cfg.episode_seconds) / env.dt)

        @jax.jit
        def rollout(key):
            state = jax.vmap(env.reset)(jax.random.split(key, args.n_envs))

            def step(carry, _):
                state, ended, ended_ref_t, zmax, turned = carry
                action, _ = policy(state.obs, jax.random.PRNGKey(0))
                nxt = jax.vmap(env.step)(state, action)
                done = (nxt.done > 0) & ~ended
                ended_ref_t = jnp.where(done, nxt.info["ref_t"], ended_ref_t)
                ended = ended | (nxt.done > 0)
                zmax = jnp.maximum(zmax, nxt.pipeline_state.qpos[:, 2])
                turned = jnp.where(ended & ~done, turned, jnp.maximum(turned, nxt.info["rotation"]))
                return (nxt, ended, ended_ref_t, zmax, turned), ()

            init = (state, jnp.zeros(args.n_envs, bool), jnp.zeros(args.n_envs), state.pipeline_state.qpos[:, 2],
                    state.info["rotation"])
            (state, ended, ended_ref_t, zmax, turned), _ = jax.lax.scan(step, init, (), n_steps)
            d = state.pipeline_state
            up = d.xmat[:, env.torso_id, 2, 2]
            feet = jax.vmap(lambda dd: env._contacts(dd)[0])(d)
            standing = ~ended & (up > 0.93) & (d.qpos[:, 2] > Thresholds.standing_height) & feet.all(axis=1)
            reached = jnp.where(ended, ended_ref_t, state.info["ref_t"])
            return standing, ended, reached, zmax, turned, state.info["rotation"] - init[4]

        t0 = time.time()
        standing, ended, reached, zmax, turned, gained = jax.device_get(rollout(jax.random.PRNGKey(1)))
        n = args.n_envs
        print(f"  from {start:<10}: standing at the end {standing.sum()}/{n} ({100 * standing.mean():.0f}%), "
              f"ended early {ended.sum()}/{n}, reference reached {np.median(reached):.1f} s (median), "
              f"max torso z {np.median(zmax):.3f} (median)  [{time.time() - t0:.0f} s]", flush=True)
        if task == "somersault":
            print(f"  {'':<16}  went round {(turned >= cfg.somersault_turn).sum()}/{n}, furthest turn "
                  f"{np.median(turned):.2f} rad (median, {cfg.somersault_turn:.2f} = round), turned "
                  f"{np.median(gained):.2f} rad in the episode (median)", flush=True)


def eval_posture(args, params):
    """Posture: from each start, hold the goal at stand and at sit (no switching) and count the envs that reach it
    (skills.py's thresholds, held to the end), how soon they first get there and how many tip over on the way."""
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks


    th = Thresholds()
    for start in (args.starts or "fallen,sit,walk_ready").split(","):
        cfg = task_config("posture", init_states=((start, 1.0),), goal_seconds=(1e6, 1e6))
        env = MicoWalkMjx(config=cfg, impl=args.impl, max_envs=args.n_envs)
        nets = network_factory()(env.observation_size, env.action_size,
                                 preprocess_observations_fn=running_statistics.normalize)
        policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
        n_steps = int((args.seconds or 6.0) / env.dt)
        for goal, name in ((1, "sit"), (0, "stand")):

            @jax.jit
            def rollout(key):
                state = jax.vmap(env.reset)(jax.random.split(key, args.n_envs))
                state = state.replace(info={**state.info, "goal": jnp.full(args.n_envs, goal, jnp.int32)})

                def at_goal(d):
                    up, z = d.xmat[:, env.torso_id, 2, 2], d.qpos[:, 2]
                    still = jnp.linalg.norm(d.qvel[:, 0:2], axis=1) < th.still_speed
                    if goal == 1:
                        err = d.qpos[:, env.act_qpos] - env.goal_act[1]
                        return (jnp.abs(z - env.goal_height[1]) < th.sit_height) & (jnp.sum(err**2, axis=1) < th.sit_pose) & still
                    feet = jax.vmap(lambda dd: env._contacts(dd)[0])(d)
                    return (up > th.standing_up) & (z > th.standing_height) & feet.all(axis=1) & still

                def step(carry, i):
                    state, first, tipped = carry
                    action, _ = policy(state.obs, jax.random.PRNGKey(0))
                    nxt = jax.vmap(env.step)(state, action)
                    d = nxt.pipeline_state
                    first = jnp.where((first < 0) & at_goal(d), i * env.dt, first)
                    tipped = tipped | (d.xmat[:, env.torso_id, 2, 2] < th.fallen_up)
                    jitter = jnp.abs(action - state.info["last_action"]).mean(axis=1)
                    torque = jnp.abs(d.actuator_force[:, env.act_ids] / env.force_max).max(axis=1)
                    return (nxt, first, tipped), (d.qpos[:, 0:2], jitter, jnp.abs(d.qvel[:, 2]), torque)

                init = (state, jnp.full(args.n_envs, -1.0), jnp.zeros(args.n_envs, bool))
                (state, first, tipped), (xy, jitter, vz, torque) = jax.lax.scan(step, init, jnp.arange(1, n_steps + 1))
                last = int(2.0 / env.dt)  # the last 2 s: how far the torso drifted and how much the actions chatter
                drift = jnp.linalg.norm(xy[-1] - xy[-last], axis=1)
                jitter = jitter[-last:].mean(axis=0)
                d = state.pipeline_state
                err = jnp.sum((d.qpos[:, env.act_qpos] - env.goal_act[goal]) ** 2, axis=1)
                feet = jax.vmap(lambda dd: env._contacts(dd)[0])(d).all(axis=1)
                stats = (d.qpos[:, 2], d.xmat[:, env.torso_id, 2, 2], err, jnp.linalg.norm(d.qvel[:, 0:2], axis=1), feet,
                         drift, jitter, vz.max(axis=0), torque.max(axis=0))
                return at_goal(d), first, tipped, stats

            t0 = time.time()
            done, first, tipped, (z, up, err, speed, feet, drift, jitter, vz, torque) = jax.device_get(rollout(jax.random.PRNGKey(1)))
            n = args.n_envs
            t = np.median(first[first >= 0]) if (first >= 0).any() else float("nan")
            print(f"  from {start:<10} goal {name:<5}: at the goal after {n_steps * env.dt:.0f} s {done.sum()}/{n} "
                  f"({100 * done.mean():.0f}%), first there {t:.1f} s (median), tipped over {tipped.sum()}/{n}  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
            print(f"  {'':<27} end (median): torso z {np.median(z):.3f} (goal {float(env.goal_height[goal]):.3f}), "
                  f"up {np.median(up):.3f}, pose error {np.median(err):.2f} rad^2, speed {np.median(speed):.3f} m/s, "
                  f"feet down {feet.mean():.0%}", flush=True)
            print(f"  {'':<27} last 2 s (median): drift {1000 * np.median(drift):.0f} mm, mean |action change| per step "
                  f"{np.median(jitter):.3f}; whole run (median): peak vertical speed {np.median(vz):.2f} m/s, "
                  f"peak servo torque {np.median(torque):.0%} of stall", flush=True)


KNUCKLE_COMMANDS = (("stand still", (0.0, 0.0, 0.0)), ("forward", (0.15, 0.0, 0.0)), ("back", (-0.06, 0.0, 0.0)),
                    ("sideways", (0.0, 0.04, 0.0)), ("turn", (0.0, 0.0, 0.5)))


def eval_knuckle_walk(args, params):
    """Knuckle walk: from each start, hold each command (no resampling, no pushes) and count the envs that fall, the
    speed and turn rate they reach over the last half (heading frame, as the tracking rewards) and how many end with
    hands and feet down."""
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    for start in (args.starts or "fours,walk_ready").split(","):
        cfg = task_config("knuckle_walk", init_states=((start, 1.0),), resample_seconds=(1e6, 1e6), push_velocity=0.0)
        env = MicoWalkMjx(config=cfg, impl=args.impl, max_envs=args.n_envs)
        nets = network_factory()(env.observation_size, env.action_size,
                                 preprocess_observations_fn=running_statistics.normalize)
        policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
        n_steps = int((args.seconds or 8.0) / env.dt)
        for name, command in KNUCKLE_COMMANDS:

            @jax.jit
            def rollout(key):
                state = jax.vmap(env.reset)(jax.random.split(key, args.n_envs))
                state = state.replace(info={**state.info, "command": jnp.tile(jnp.asarray(command, jnp.float32), (args.n_envs, 1))})

                def step(carry, _):
                    state, ended = carry
                    action, _ = policy(state.obs, jax.random.PRNGKey(0))
                    nxt = jax.vmap(env.step)(state, action)
                    d = nxt.pipeline_state
                    R = d.xmat[:, env.torso_id]
                    yaw = jnp.arctan2(-R[:, 1, 1], -R[:, 0, 1])
                    c, s = jnp.cos(yaw), jnp.sin(yaw)
                    fwd = c * d.qvel[:, 0] + s * d.qvel[:, 1]
                    left = -s * d.qvel[:, 0] + c * d.qvel[:, 1]
                    wz = jnp.einsum("nj,nj->n", R[:, 2], d.qvel[:, 3:6])  # (R @ w_body)[2]
                    return (nxt, ended | (nxt.done > 0)), (jnp.stack([fwd, left, wz], axis=1), ended)

                (state, ended), (vel, was_ended) = jax.lax.scan(step, (state, jnp.zeros(args.n_envs, bool)), (), n_steps)
                half = n_steps // 2
                up = ~was_ended[half:, :, None]
                mean_vel = jnp.sum(vel[half:] * up, axis=0) / jnp.maximum(jnp.sum(up, axis=0), 1)
                limbs = jax.vmap(lambda dd: env._contacts(dd, hands=True)[0])(state.pipeline_state).all(axis=1)
                return ended, mean_vel, limbs & ~ended

            t0 = time.time()
            ended, vel, fours = jax.device_get(rollout(jax.random.PRNGKey(1)))
            n, up = args.n_envs, ~ended
            v = np.median(vel[up], axis=0) if up.any() else np.full(3, np.nan)
            print(f"  from {start:<10} {name:<11} {command}: fell {ended.sum()}/{n}, last half (median of those up) "
                  f"forward {v[0]:+.3f} m/s, left {v[1]:+.3f} m/s, turn {v[2]:+.2f} rad/s; hands and feet down at the "
                  f"end {fours.sum()}/{n}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
