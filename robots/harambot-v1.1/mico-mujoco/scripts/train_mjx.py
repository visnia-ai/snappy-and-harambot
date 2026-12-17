"""Train the walking policy on a GPU: MJX env (mico/mjx_env.py, MuJoCo Warp physics) with thousands of envs + Brax PPO.

    CUDA_VISIBLE_DEVICES=3 uv run --group gpu python scripts/train_mjx.py --total-steps 150_000_000

Normally started from the Mac with scripts/remote.py (or the studio), which runs it on a remote GPU and
copies the run back. Writes the same runs/<name>/ layout as scripts/train.py, so play.py and the studio
use it unchanged:
- ckpt_<steps>_steps.zip + vecnormalize_<steps>.pkl at every evaluation, model.zip + vecnormalize.pkl at
  the end (also on Ctrl-C / SIGTERM): SB3 PPO policies (mico/policy_export.py);
- TensorBoard scalars in runs/<name>_<n>/ under the tags train.py uses (rollout/, reward_terms/, train/);
- preview.npz: 16 envs driven by the latest policy for 10 s, replayed live in the studio;
- brax_params.pkl: the raw Brax parameters, for --resume.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from mico.env import GAIT_TASKS, TASKS, task_config  # noqa: E402
from mico.mjx_env import MicoWalkMjx, wrap_for_training  # noqa: E402
from mico.policy_export import OBS_EPS, SB3Exporter, network_factory  # noqa: E402

PREVIEW_ENVS, PREVIEW_SECONDS = 16, 10.0


def next_tb_dir(name: str) -> Path:
    """runs/<name>_<n>/ with a new n, like SB3."""
    n = 1
    while (ROOT / "runs" / f"{name}_{n}").exists():
        n += 1
    return ROOT / "runs" / f"{name}_{n}"


def make_preview(env: MicoWalkMjx, make_policy, seed: int):
    """Jitted (params) -> frames of PREVIEW_ENVS envs driven by the deterministic policy."""
    wrapped = wrap_for_training(env, episode_length=env.max_steps)
    n_steps = int(PREVIEW_SECONDS / env.dt)

    @jax.jit
    def run(params):
        policy = make_policy(params, deterministic=True)
        state = wrapped.reset(jax.random.split(jax.random.PRNGKey(seed), PREVIEW_ENVS))

        def step(state, key):
            action, _ = policy(state.obs, key)
            state = wrapped.step(state, action)
            fell = (state.done > 0) & (state.info["truncation"] == 0)
            frame = (state.pipeline_state.qpos, state.info["command"], state.info["step"] * env.dt, fell)
            return state, frame

        _, frames = jax.lax.scan(step, state, jax.random.split(jax.random.PRNGKey(seed + 1), n_steps))
        return frames

    return run


def main():  # noqa: C901
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, default="walk", help="walk, getup, posture, somersault or knuckle_walk (see mico/env.py)")
    p.add_argument("--terrain", choices=("flat", "rough", "mixed", "home", "all"), default="flat",
                   help="rigid flat floor by default; mixed: flat/rough; home: the tiled floor with rugs as a heightfield; "
                        "all: flat/rough/home (mico.terrain.ALL_FLOORS)")
    p.add_argument("--sole-clearance", type=float, default=0., help="walk: weight of the sole_clearance penalty (0: off)")
    p.add_argument("--foot-clearance", type=float, default=None, help="m: the swing height foot/sole clearance asks for")
    p.add_argument("--walk-balance", action="store_true", help="walk only: penalize excessive rearward COM and backward torso lean during forward commands")
    p.add_argument("--rearward-com-weight", type=float, default=.75)
    p.add_argument("--backward-lean-weight", type=float, default=6.)
    p.add_argument("--fallen-prob", type=float, help="getup only: fraction of starts drawn from random fallen orientations")
    p.add_argument("--run-starts", type=float, help="walk: fraction of starts from recorded running states with a stop command "
                                                     "(mico/assets/run_states.npz, scripts/run_states.py)")
    p.add_argument("--episode-seconds", type=float, help="override the task's episode duration")
    p.add_argument("--terrain-extent", type=float, help="rough patch half-width; defaults to 16 m for locomotion and 3 m for other tasks")
    p.add_argument("--name", default=None, help="default: <task>_gpu_<date>_<time>")
    p.add_argument("--total-steps", type=float, default=150e6)
    p.add_argument("--n-envs", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=Path, help="run directory to continue from (uses its brax_params.pkl)")
    p.add_argument("--resume-std", type=float, help="explicitly reset action exploration std when resuming a new task")
    p.add_argument("--push-velocity", type=float, help="override maximum training velocity kick per horizontal axis (m/s)")
    p.add_argument("--zero-command-prob", type=float, help="override probability of standing commands")
    p.add_argument("--eval-every", type=float, default=10e6, help="steps between checkpoints / evaluations")
    # MuJoCo's Newton solver converges in 2-4 iterations on this robot (6 at most). Warp stops each env when it
    # has converged, so it keeps the model's caps (100/50): 283k env steps/s on one GPU. The JAX backend in
    # float32 never reaches the 1e-8 tolerance and runs to the cap: 25k steps/s at 100/50, 96k at 4/8, which
    # matches the physics as well (tests/test_mjx_env.py; 2/4 is visibly off). Default: 4/8 for jax only.
    p.add_argument("--solver-iterations", type=int, default=None, help="Newton iterations (model: 100)")
    p.add_argument("--ls-iterations", type=int, default=None, help="line-search iterations (model: 50)")
    p.add_argument("--impl", choices=["warp", "jax"], default="warp", help="MJX physics backend (warp: MuJoCo Warp)")
    p.add_argument("--unroll-length", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)  # x unroll-length samples per minibatch
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--updates-per-batch", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--entropy-cost", type=float, default=1e-3)
    # train.py's VecNormalize divides rewards by the running std of the return (~67 for this task). Without it
    # the value loss is ~1e4 times larger, dominates the shared gradient-norm clip and starves the policy.
    p.add_argument("--reward-scaling", type=float, default=0.015)
    # A constant learning rate let PPO's large-batch updates wreck a walking policy (30M steps in: episodes
    # 18 s -> 0.5 s, no recovery). The adaptive-KL rate (as in rsl_rl) keeps every update near --desired-kl.
    p.add_argument("--lr-schedule", choices=["adaptive_kl", "none"], default="adaptive_kl")
    p.add_argument("--desired-kl", type=float, default=0.01)
    # Initial action noise (std, in action units). getup and posture move every joint over +-2 / 1.5 rad, so
    # walk's 0.37 makes a robot fall at once even from standing and it never learns that standing pays.
    p.add_argument("--init-std", type=float, default=None, help="default: 0.37 for walk, 0.15 for getup/posture")
    args = p.parse_args()
    if args.walk_balance and args.task != "walk":
        p.error("--walk-balance requires --task walk")
    if args.rearward_com_weight < 0 or args.backward_lean_weight < 0:
        p.error("walking balance weights must be nonnegative")
    if (args.terrain_extent is not None and args.terrain_extent < 3) or (args.episode_seconds is not None and args.episode_seconds <= 0):
        p.error("terrain extent must be at least 3 m and episode duration must be positive")
    if args.fallen_prob is not None and (args.task != "getup" or not 0 < args.fallen_prob < 1):
        p.error("--fallen-prob requires getup and a probability strictly between 0 and 1")
    if args.resume_std is not None and (args.resume is None or args.resume_std <= 0):
        p.error("--resume-std requires --resume and a positive value")
    if args.push_velocity is not None and args.push_velocity < 0:
        p.error("--push-velocity must be nonnegative")
    if args.zero_command_prob is not None and not 0 <= args.zero_command_prob <= 1:
        p.error("--zero-command-prob must be between zero and one")
    args.name = args.name or time.strftime(f"{args.task}_gpu_%Y%m%d_%H%M%S")
    if args.impl == "jax":
        args.solver_iterations = args.solver_iterations or 4
        args.ls_iterations = args.ls_iterations or 8

    from brax.training.agents.ppo import train as ppo
    from torch.utils.tensorboard import SummaryWriter

    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "task.json").write_text(json.dumps({"task": args.task}))
    (run_dir / "training_args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(f"jax {jax.__version__} on {jax.devices()}, physics: mjx {args.impl}", flush=True)

    cfg = task_config(args.task, terrain=args.terrain)
    if args.walk_balance:
        cfg.rewards = {**cfg.rewards, "rearward_com": -args.rearward_com_weight,
                       "backward_lean": -args.backward_lean_weight}
    if args.sole_clearance > 0:
        cfg.rewards = {**cfg.rewards, "sole_clearance": -args.sole_clearance}
    if args.foot_clearance is not None:
        cfg.foot_clearance = args.foot_clearance
    for field in ("push_velocity", "zero_command_prob", "terrain", "terrain_extent", "episode_seconds"):
        if getattr(args, field) is not None:
            setattr(cfg, field, getattr(args, field))
    if cfg.terrain != "flat":
        if args.terrain_extent is None:
            cfg.terrain_extent = 16. if args.task in ("walk", "run", "knuckle_walk") else 3.
        if args.task == "run" and args.episode_seconds is None:
            cfg.episode_seconds = 20.
    cfg.terrain_random_starts = cfg.terrain != "flat"
    if args.fallen_prob is not None:
        others = sum(prob for name, prob in cfg.init_states if name != "fallen")
        cfg.init_states = tuple((name, args.fallen_prob if name == "fallen" else
                                prob / others * (1 - args.fallen_prob)) for name, prob in cfg.init_states)
    if args.run_starts:
        cfg.init_states = tuple((name, prob * (1 - args.run_starts)) for name, prob in cfg.init_states) + (("run", args.run_starts),)
    (run_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    env = MicoWalkMjx(config=cfg, solver_iterations=args.solver_iterations, ls_iterations=args.ls_iterations,
                      impl=args.impl, max_envs=args.n_envs)
    exporter = SB3Exporter()
    exporter.model.gait_clock = args.task in GAIT_TASKS
    writer = SummaryWriter(str(next_tb_dir(args.name)))
    start_steps, restore = 0, None
    if args.resume:
        with open(args.resume / "brax_params.pkl", "rb") as f:
            saved = pickle.load(f)
        restore, start_steps = saved["params"], saved["steps"]
        if args.resume_std is not None:
            std = restore[1]["params"]["std_logparam"]
            std["log_value"] = np.full_like(std["log_value"], np.log(args.resume_std))
            print(f"reset resumed action exploration std to {args.resume_std}", flush=True)
        print(f"resuming {args.resume} from {start_steps} steps", flush=True)

    latest = {"params": restore, "steps": start_steps}
    stop = {"requested": False}
    preview = {}
    t0 = time.time()

    def progress(step, metrics):
        step += start_steps
        m = {k: float(np.asarray(v)) for k, v in metrics.items() if np.ndim(v) == 0}
        tags = {}
        if "episode/sum_reward" in m:  # training episodes (every few M steps)
            tags["rollout/ep_rew_mean"] = m["episode/sum_reward"]
            tags["rollout/ep_len_mean"] = m["episode/length"]
            tags["time/fps"] = m.get("episode/sps", 0.0)
            for k in cfg.rewards:
                if f"episode/{k}" in m:
                    tags[f"reward_terms/{k}"] = m[f"episode/{k}"]
            for k in ("policy_loss", "v_loss", "entropy_loss", "total_loss", "kl_mean", "learning_rate"):
                if f"episode/{k}" in m:
                    tags[f"train/{k}"] = m[f"episode/{k}"]
            print(f"steps {step:>12,} | {tags['time/fps']:>9,.0f} steps/s | ep reward {tags['rollout/ep_rew_mean']:8.1f}"
                  f" | ep length {tags['rollout/ep_len_mean'] * env.dt:5.1f} s | {(time.time() - t0) / 60:6.1f} min", flush=True)
        if "eval/episode_reward" in m:
            tags["eval/ep_rew_mean"] = m["eval/episode_reward"]
            tags["eval/ep_len_mean"] = m["eval/avg_episode_length"]
            sps = f", training {m['training/sps']:,.0f} steps/s" if "training/sps" in m else ""
            if "training/sps" in m:
                tags["time/train_fps"] = m["training/sps"]  # without compilation and evaluation
            print(f"steps {step:>12,} | eval: reward {tags['eval/ep_rew_mean']:.1f}, "
                  f"length {tags['eval/ep_len_mean'] * env.dt:.1f} s{sps}", flush=True)
        for k, v in tags.items():
            writer.add_scalar(k, v, step)
        writer.flush()

    def save_final():
        if latest["params"] is None:
            return
        exporter.save(latest["params"], run_dir / "model.zip", run_dir / "vecnormalize.pkl", latest["steps"])
        print(f"saved to {run_dir}", flush=True)

    def checkpoint(step, make_policy, params):
        step += start_steps
        params = jax.device_get(params)
        latest.update(params=params, steps=step)
        with open(run_dir / "brax_params.pkl.tmp", "wb") as f:
            pickle.dump({"params": params, "steps": step}, f)
        os.replace(run_dir / "brax_params.pkl.tmp", run_dir / "brax_params.pkl")
        if step > start_steps:
            # Keep the resumable parameters paired with every evaluated checkpoint, not just the final one.
            with open(run_dir / f"brax_params_{step}.pkl", "wb") as f:
                pickle.dump({"params": params, "steps": step}, f)
            exporter.save(params, run_dir / f"ckpt_{step}_steps.zip", run_dir / f"vecnormalize_{step}.pkl", step)
        writer.add_scalar("train/std", float(np.exp(params[1]["params"]["std_logparam"]["log_value"]).mean()), step)
        if "run" not in preview:
            preview["run"] = make_preview(env, make_policy, args.seed)
        qpos, command, t, fell = jax.device_get(preview["run"](params))
        np.savez(run_dir / "preview.tmp.npz", qpos=qpos.astype(np.float32), command=command.astype(np.float32),
                 time=t.astype(np.float32), fell=fell, dt=env.dt, steps=step)
        os.replace(run_dir / "preview.tmp.npz", run_dir / "preview.npz")
        if stop["requested"]:
            raise KeyboardInterrupt  # here we are in plain Python, between training epochs

    # Ctrl-C and SIGTERM (scripts/remote.py stop): stop at the next checkpoint, save, exit. Raising straight from
    # the signal handler is not safe: with Warp the physics runs in Python callbacks from XLA, and an exception
    # inside one crashes the process (free(): invalid size) before anything is saved. A second signal: exit now.
    # (SIGINT must be set explicitly: a process started in the background by a non-interactive shell, as
    # remote.py does, inherits it ignored.)
    def request_stop(*_):
        if stop["requested"]:
            raise KeyboardInterrupt
        stop["requested"] = True
        print("stopping at the next checkpoint (signal again to stop now, without saving)", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    remaining = int(args.total_steps)
    num_evals = max(2, int(remaining // args.eval_every) + 1)
    try:
        ppo.train(
            environment=env,
            wrap_env_fn=wrap_for_training,
            num_timesteps=remaining,
            num_envs=args.n_envs,
            episode_length=env.max_steps,
            num_evals=num_evals,
            num_eval_envs=128,
            log_training_metrics=True,
            training_metrics_steps=int(2e6),
            normalize_observations=True,
            normalize_observations_std_eps=OBS_EPS,
            network_factory=network_factory(args.init_std or (0.37 if args.task in ("walk", "run", "knuckle_walk") else 0.15)),
            unroll_length=args.unroll_length,
            batch_size=args.batch_size,
            num_minibatches=args.num_minibatches,
            num_updates_per_batch=args.updates_per_batch,
            learning_rate=args.learning_rate,
            learning_rate_schedule=args.lr_schedule.upper(),
            desired_kl=args.desired_kl,
            entropy_cost=args.entropy_cost,
            discounting=0.99,
            gae_lambda=0.95,
            clipping_epsilon=0.2,
            max_grad_norm=1.0,
            reward_scaling=args.reward_scaling,
            bootstrap_on_timeout=True,
            seed=args.seed,
            restore_params=restore,
            progress_fn=progress,
            policy_params_fn=checkpoint,
        )
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        save_final()
        writer.close()


if __name__ == "__main__":
    main()
