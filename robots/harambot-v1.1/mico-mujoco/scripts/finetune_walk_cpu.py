"""Fine-tune the walk policy on this computer's CPU, in the robot-like simulator, to lift its feet and hold its line.
Written 2026-12-03: on the robot the walk of 2026-11-20 drags its feet and drifts sideways; in mico.env.robot_like()
it does the same (scripts/walk_gait_eval.py --robot: feet lifted 3-8 mm, sliding 18-35 mm/s, 3 falls of 6 at 0.2 m/s).

    PYTHONPATH=. ../../../.venv/bin/python scripts/finetune_walk_cpu.py --name walk_lift_cpu_<date> [--total-steps 20e6]

Starts from a run's model.zip and vecnormalize.pkl (default: the walk in runs/default_policies.json) and writes only
into the new run folder. As the GPU training of that walk: its balance rewards, 70 % running starts, rewards scaled by
0.015 (the exported value network's scale) and a low learning rate. New: the robot's servo fit, delay and target
limiter, servo zeros off by up to 1 deg, softer ground under the feet, and the rewards "foot_clearance" and
"mean_velocity". The observation normalisation is kept as it is; the critic alone learns for the first updates,
since the rewards changed.

--mirror: after every PPO update the actor is also pulled towards left/right symmetry on that rollout's observations
(mico/mirror.py): the action for a mirrored observation should be the mirrored action, squared difference, its own
Adam. (Training PPO on mirrored copies of the samples with the samples' own old probabilities did not work: the
walk is far from symmetric, the first batch's KL was about 6 and every update stopped at once.)
**--mirror as it is does not work either** (2026-12-03, 6M steps from walk_lift_cpu_20261203's 2M checkpoint, lr 1e-4,
2 epochs): the loss fell from 0.55 to 0.002 and the policy stopped stepping altogether (0 m walked at every command).
What worked, without training: acting with the mean of the policy's action and the mirrored action for the mirrored
observation (scripts/walk_gait_eval.py --symmetric). --plain-share: this share of the envs are the simulator as first
trained (rigid floor contact, exact zeros, ideal loop), so the walk does not depend on the softer feet.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

REWARD_SCALE = 0.015
ROLLOUT_SAMPLES = 16384


def walk_config(clearance_weight: float, drift_weight: float, run_starts: float, foot_clearance: float = 0.015,
                sole: bool = False, plain: bool = False, terrain: str = "flat"):
    from mico.env import WALK_REWARDS, robot_like, task_config

    rewards = dict(WALK_REWARDS, rearward_com=-2.0, backward_lean=-30.0, mean_velocity=-drift_weight,
                   **{"sole_clearance" if sole else "foot_clearance": -clearance_weight})
    return task_config("walk", rewards=rewards, init_states=(("walk_ready", 1 - run_starts), ("run", run_starts)),
                       foot_clearance=foot_clearance, terrain=terrain, **({} if plain else robot_like()))


def scale_reward(r):
    return REWARD_SCALE * r


def make_env(index: int, stream_path, cfg_args, plain: bool = False, terrain: str = "flat"):
    def _init():
        from stable_baselines3.common.monitor import Monitor

        from mico.env import MicoWalkEnv

        env = MicoWalkEnv(config=walk_config(*cfg_args, plain=plain, terrain=terrain), stream_path=stream_path,
                          stream_index=index)
        return gym.wrappers.TransformReward(Monitor(env), scale_reward)

    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="new run folder under runs/")
    p.add_argument("--resume", type=Path, default=None, help="default: the walk policy in runs/default_policies.json")
    p.add_argument("--model-file", default="model.zip", help="a checkpoint of --resume, e.g. ckpt_1999968_steps.zip")
    p.add_argument("--mirror", action="store_true", help="pull the actor towards left/right symmetry after each update")
    p.add_argument("--mirror-lr", type=float, default=1e-4)
    p.add_argument("--mirror-epochs", type=int, default=2)
    p.add_argument("--plain-share", type=float, default=0.0, help="share of envs in the simulator as first trained")
    p.add_argument("--total-steps", type=float, default=20e6)
    p.add_argument("--n-workers", type=int, default=6)
    p.add_argument("--envs-per-worker", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--std", type=float, default=0.15, help="action noise to restart exploring with")
    p.add_argument("--critic-updates", type=int, default=4, help="first updates that train the critic alone")
    p.add_argument("--clearance-weight", type=float, default=1.0)
    p.add_argument("--drift-weight", type=float, default=0.5)
    p.add_argument("--run-starts", type=float, default=0.7)
    p.add_argument("--foot-clearance", type=float, default=0.015, help="m: swing height foot_clearance asks for")
    p.add_argument("--sole", action="store_true", help="clearance at the foot box's lowest corner (sole_clearance)")
    p.add_argument("--tiled-terrain", default="tiled", choices=("tiled", "tiled_dense"),
                   help="tiled_dense: three times the items plus 5-15 mm boards (training only)")
    p.add_argument("--tiled-share", type=float, default=0.0,
                   help="share of envs on the tiled floor with rugs (mico/terrain.py), the others on the flat floor")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.vec_env import VecNormalize
    from train import RewardTermsCallback, SaveNormalizeCallback, create_stream

    from mico.vec_env import BatchedSubprocVecEnv

    source = a.resume or ROOT / "runs" / json.loads((ROOT / "runs" / "default_policies.json").read_text())["walk"]
    run_dir = ROOT / "runs" / a.name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists: choose a new name (nothing is written into an existing run)")
    run_dir.mkdir(parents=True)
    cfg_args = (a.clearance_weight, a.drift_weight, a.run_starts, a.foot_clearance, a.sole)
    (run_dir / "task.json").write_text(json.dumps({"task": "walk"}))
    (run_dir / "config.json").write_text(json.dumps(dataclasses.asdict(walk_config(*cfg_args)), indent=2))
    (run_dir / "training_args.json").write_text(json.dumps(dict(vars(a), resume=str(source), trainer="finetune_walk_cpu.py",
                                                                reward_scaling=REWARD_SCALE), default=str, indent=2))

    torch.set_num_threads(2)
    n_envs = a.n_workers * a.envs_per_worker
    n_steps = max(32, round(ROLLOUT_SAMPLES / n_envs))
    stream = create_stream(run_dir, n_envs)
    every = round(1 / a.plain_share) if a.plain_share > 0 else 0  # spread over the workers
    tiled = set(np.flatnonzero(np.diff(np.floor(np.arange(n_envs + 1) * a.tiled_share)) > 0))  # spread evenly
    venv = BatchedSubprocVecEnv([make_env(i, stream, cfg_args, plain=bool(every) and i % every == 0,
                                          terrain=a.tiled_terrain if i in tiled else "flat")
                                 for i in range(n_envs)], a.n_workers)
    venv.seed(a.seed)
    normalize = a.model_file.replace("ckpt_", "vecnormalize_").replace("_steps.zip", ".pkl")
    venv = VecNormalize.load(str(source / (normalize if a.model_file != "model.zip" else "vecnormalize.pkl")), venv)
    venv.training, venv.norm_reward = False, False
    lr = a.learning_rate
    model = PPO.load(source / a.model_file, env=venv, device="cpu", tensorboard_log=str(ROOT / "runs"), verbose=1,
                     custom_objects=dict(n_steps=n_steps, batch_size=4096, n_epochs=5, learning_rate=lr,
                                         lr_schedule=lambda _: lr, clip_range=lambda _: 0.2, ent_coef=0.001,
                                         target_kl=0.02, gamma=0.99, gae_lambda=0.95, seed=a.seed))
    with torch.no_grad():
        model.policy.log_std.fill_(math.log(a.std))
    actor = [model.policy.log_std, *model.policy.action_net.parameters(), *model.policy.mlp_extractor.policy_net.parameters()]

    class CriticFirst(BaseCallback):
        def _on_training_start(self):
            self.updates = 0
            for w in actor:
                w.requires_grad_(False)

        def _on_rollout_start(self):
            if self.updates == a.critic_updates:
                for w in actor:
                    w.requires_grad_(True)
                print(f"actor released after {self.updates} critic-only updates", flush=True)
            self.updates += 1

        def _on_step(self):
            return True

    class Symmetry(BaseCallback):
        """Squared difference between the action for an observation and the mirrored action for its mirror image."""

        def _on_training_start(self):
            from mico.mirror import mirror_action, mirror_normalized_obs

            mean, var = (torch.as_tensor(x, dtype=torch.float32) for x in (venv.obs_rms.mean, venv.obs_rms.var))
            self.flip = lambda o: mirror_normalized_obs(o, mean, var, venv.epsilon)
            self.flip_action, self.obs, self.updates = mirror_action, None, 0
            self.optimizer = torch.optim.Adam(actor[1:], lr=a.mirror_lr)

        def mean_action(self, obs):
            policy = self.model.policy
            return policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(obs)))

        def _on_rollout_end(self):  # PPO trains next; keep this rollout's observations for after it
            buffer = self.model.rollout_buffer
            self.obs = torch.as_tensor(buffer.observations.reshape(-1, buffer.observations.shape[-1]))

        def _on_rollout_start(self):
            self.updates += 1
            if self.obs is None or self.updates <= a.critic_updates + 1:
                return
            losses = []
            for _ in range(a.mirror_epochs):
                for idx in torch.randperm(len(self.obs)).split(4096):
                    o = self.obs[idx]
                    loss = ((self.mean_action(o) - self.flip_action(self.mean_action(self.flip(o)))) ** 2).sum(-1).mean()
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    losses.append(float(loss))
            self.logger.record("train/mirror_loss", losses[0])
            self.obs = None

        def _on_step(self):
            return True

    save_every = max(1, int(2e6 // n_envs))
    print(f"{source.name} -> {run_dir.name}: {n_envs} envs on {a.n_workers} workers, {n_steps} steps per env per update", flush=True)
    start = time.time()
    try:
        model.learn(total_timesteps=int(a.total_steps), tb_log_name=a.name, reset_num_timesteps=True,
                    callback=[CriticFirst(), *([Symmetry()] if a.mirror else []), RewardTermsCallback(),
                              CheckpointCallback(save_freq=save_every, save_path=str(run_dir), name_prefix="ckpt"),
                              SaveNormalizeCallback(save_every, run_dir)])
    finally:
        model.save(run_dir / "model.zip")
        venv.save(str(run_dir / "vecnormalize.pkl"))
        venv.close()
        print(f"saved to {run_dir} after {(time.time() - start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
