"""Train a PPO walking policy for Harambot.

    uv run python scripts/train.py --total-steps 50_000_000
    uv run tensorboard --logdir runs

Outputs runs/<name>/: checkpoints, final model (model.zip) and observation-normalisation
stats (vecnormalize.pkl), both needed by scripts/play.py.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import json

import mujoco
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from mico.env import GAIT_TASKS, SCENE_XML, TASKS, MicoWalkEnv, stream_row_size, task_config
from mico.vec_env import BatchedSubprocVecEnv

ROOT = Path(__file__).resolve().parent.parent
ROLLOUT_SAMPLES = 16384  # samples per PPO update, whatever the number of envs


class RewardTermsCallback(BaseCallback):
    """Logs the mean per-episode contribution of every reward term to TensorBoard."""

    def __init__(self):
        super().__init__()
        self._sums: dict[str, list[float]] = defaultdict(list)

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            for k, v in info.get("episode_terms", {}).items():
                self._sums[k].append(v)
        return True

    def _on_rollout_end(self) -> None:
        for k, vals in self._sums.items():
            self.logger.record(f"reward_terms/{k}", float(np.mean(vals)))
        self._sums.clear()


class SaveNormalizeCallback(BaseCallback):
    def __init__(self, save_freq: int, path: Path):
        super().__init__()
        self.save_freq, self.path = save_freq, path

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.model.get_vec_normalize_env().save(str(self.path / f"vecnormalize_{self.num_timesteps}.pkl"))
        return True


def create_stream(run_dir: Path, n_envs: int) -> Path:
    """Shared memory-mapped file every env writes its pose into (read by scripts/watch_training.py)."""
    nq = mujoco.MjModel.from_xml_path(str(SCENE_XML)).nq
    path = run_dir / "stream.bin"
    np.memmap(path, dtype=np.float64, mode="w+", shape=(n_envs, stream_row_size(nq))).flush()
    (run_dir / "stream.json").write_text(json.dumps({"n_envs": n_envs, "nq": nq, "row_size": stream_row_size(nq)}))
    return path


def make_env(index: int, stream_path: Path | None, task: str = "walk"):
    def _init():
        return Monitor(MicoWalkEnv(config=task_config(task), stream_path=stream_path, stream_index=index))

    return _init


def linear_schedule(start: float, end: float):
    return lambda progress: end + (start - end) * progress


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=float, default=50e6)
    p.add_argument("--n-workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) - 2)),
                   help="worker processes; the envs are spread over them")
    p.add_argument("--n-envs", type=int, help="total envs (default: 4 per worker)")
    p.add_argument("--n-steps", type=int, help=f"steps per env per update (default: {ROLLOUT_SAMPLES} / n-envs)")
    p.add_argument("--task", choices=TASKS, default="walk", help="walk, getup, posture, somersault or knuckle_walk (see mico/env.py)")
    p.add_argument("--name", default=None, help="default: <task>_<date>_<time>")
    p.add_argument("--resume", type=Path, help="run directory to continue from (uses its model.zip/vecnormalize.pkl)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-stream", action="store_true", help="don't publish env poses for scripts/watch_training.py")
    args = p.parse_args()
    args.name = args.name or time.strftime(f"{args.task}_%Y%m%d_%H%M%S")
    args.n_envs = args.n_envs or 4 * args.n_workers
    n_steps = args.n_steps or max(32, round(ROLLOUT_SAMPLES / args.n_envs))

    torch.set_num_threads(2)
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "task.json").write_text(json.dumps({"task": args.task}))

    stream_path = None if args.no_stream else create_stream(run_dir, args.n_envs)
    venv = BatchedSubprocVecEnv([make_env(i, stream_path, args.task) for i in range(args.n_envs)], args.n_workers)
    print(f"{args.n_envs} envs on {venv.n_workers} workers, {n_steps} steps per env per update")
    venv.seed(args.seed)
    if args.resume:
        venv = VecNormalize.load(str(args.resume / "vecnormalize.pkl"), venv)
        venv.training = True
        model = PPO.load(args.resume / "model.zip", env=venv, device="cpu", tensorboard_log=str(ROOT / "runs"),
                         custom_objects={"n_steps": n_steps})  # the run may have used another number of envs
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=n_steps,
            batch_size=4096,
            n_epochs=5,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.001,
            vf_coef=0.5,
            max_grad_norm=1.0,
            learning_rate=linear_schedule(3e-4, 3e-5),
            policy_kwargs=dict(
                net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                activation_fn=torch.nn.ELU,
                log_std_init=-1.0,
            ),
            tensorboard_log=str(ROOT / "runs"),
            device="cpu",
            seed=args.seed,
            verbose=1,
        )

    model.gait_clock = args.task in GAIT_TASKS
    save_every = max(1, int(2e6 // args.n_envs))
    callbacks = [
        RewardTermsCallback(),
        CheckpointCallback(save_freq=save_every, save_path=str(run_dir), name_prefix="ckpt"),
        SaveNormalizeCallback(save_every, run_dir),
    ]
    try:
        model.learn(total_timesteps=int(args.total_steps), callback=callbacks, tb_log_name=args.name,
                    reset_num_timesteps=not args.resume)
    finally:
        model.save(run_dir / "model.zip")
        venv.save(str(run_dir / "vecnormalize.pkl"))
        venv.close()
        print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
