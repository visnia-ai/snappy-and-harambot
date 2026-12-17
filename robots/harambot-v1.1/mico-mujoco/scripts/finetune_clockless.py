"""Adapt SB3 body policies to observations without the two gait clock inputs.

Use independent traces of the old, fitted controller. Only the teacher gets
the recorded phase. Keep the final reference/goal scalar and the observation
shape, including when a checkpoint is exported to a previous runtime.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from eval_stability import DELAYS, policy
from mico.env import REFERENCE_TASKS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels(teacher, files, role, smoothing):
    rows = []
    delays, floors, seeds = set(), set(), set()
    for path in files:
        with np.load(path) as trace:
            if str(trace["role"]) != role:
                continue
            delays.add(int(trace["delay"]))
            floors.add(str(trace["terrain"]))
            seeds.add(int(trace["seed"]))
            obs = torch.as_tensor(teacher.norm.normalize_obs(trace["obs"]), dtype=torch.float32)
            with torch.no_grad():
                logits = teacher.model.policy._predict(obs, deterministic=True)
            base, scale = trace["base"], trace["scale"]
            # Smooth each continuous motion separately, in servo coordinates.
            # Keep the original margins for actions beyond the clipping limit.
            clipped = logits.clamp(-1, 1).numpy()
            targets = base + clipped * scale
            smoothed = gaussian_filter1d(targets, 1.5, axis=0, mode="nearest")
            delta = np.clip((smoothed - base) / scale, -1, 1) - clipped
            desired = logits + smoothing * torch.as_tensor(delta, dtype=logits.dtype)
            obs[:, -3:-1] = 0
            rows.append((obs, desired, path))
    if delays != set(DELAYS):
        raise ValueError(f"{role} requires traces across all fitted delays, got {delays}")
    meta = dict(delay_ms=sorted(delays), terrains=sorted(floors), seeds=sorted(seeds),
                episodes=len(rows), trace_sha256=hashlib.sha256(
                    "".join(digest(row[2]) for row in rows).encode()).hexdigest())
    return torch.cat([x for x, _, _ in rows]), torch.cat([y for _, y, _ in rows]), meta


def fit(source, files, role, dest, epochs, lr, smoothing, seed):
    torch.manual_seed(seed)
    teacher = policy(str(source))
    if teacher.task != role or role not in (*REFERENCE_TASKS, "posture"):
        raise ValueError(f"Expected non-locomotion actor {role}, got {teacher.task}")
    x, y, data = labels(teacher, files, role, smoothing)
    model = teacher.model
    model.gait_clock = False
    actor = model.policy
    net = actor.mlp_extractor
    with torch.no_grad():
        for branch in (net.policy_net, net.value_net):
            if not isinstance(branch[0], torch.nn.Linear) or branch[0].in_features != x.shape[1]:
                raise ValueError("Expected direct observations into the policy and value MLPs")
            branch[0].weight[:, -3:-1].zero_()
    # Do not let a resumed optimizer reintroduce the removed inputs.
    actor.optimizer.state.clear()
    params = [*net.policy_net.parameters(), *actor.action_net.parameters()]
    initial = torch.cat([p.detach().flatten() for p in params])
    opt = torch.optim.Adam(params, lr=lr)
    for epoch in range(max(epochs) + 1):
        if epoch:
            for index in torch.randperm(len(x)).split(384):
                pred = actor._predict(x[index], deterministic=True)
                loss = (pred - y[index]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
                opt.step()
        if epoch not in epochs:
            continue
        with torch.no_grad():
            for branch in (net.policy_net, net.value_net):
                assert torch.count_nonzero(branch[0].weight[:, -3:-1]) == 0
            err = (actor._predict(x, deterministic=True).clamp(-1, 1) - y.clamp(-1, 1)).square().mean().sqrt()
            delta = float(torch.linalg.vector_norm(torch.cat([p.detach().flatten() for p in params])-initial))
            assert np.isfinite(delta) and (epoch == 0 or delta > 0)
        folder = dest / f"{role}_e{epoch}"
        folder.mkdir(parents=True)
        for name in ("config.json", "task.json", "vecnormalize.pkl", "getup_entry.json"):
            if (source/name).is_file():
                shutil.copyfile(source/name, folder/name)
        model.save(folder/"model.zip")
        meta = dict(task=role, source=source.name, source_sha256=digest(source/"model.zip"),
                    model_sha256=digest(folder/"model.zip"), actor_delta_after_mask_l2=delta,
                    gait_clock=False, method="fitted trajectory distillation", epochs=epoch,
                    observations=len(x), learning_rate=lr, smoothing=smoothing, seed=seed,
                    train_action_rmse=float(err), simulation_only=True, **data)
        (folder/"training_args.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(role, epoch, len(x), round(float(err), 5), round(delta, 5), flush=True)
    policy.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teachers", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, nargs="+", default=[0, 4, 16, 48])
    p.add_argument("--lr", type=float, default=.00013)
    p.add_argument("--smoothing", type=float, default=.18)
    p.add_argument("--seed", type=int, default=48940)
    p.add_argument("tasks", nargs="+", choices=(*REFERENCE_TASKS, "posture"))
    args = p.parse_args()
    if not 0 <= args.smoothing <= 1 or min(args.epochs) < 0:
        p.error("Expected smoothing in [0, 1] and non-negative epoch numbers")
    torch.set_num_threads(1)
    paths = json.loads(args.teachers.read_text())
    for task in args.tasks:
        episodes = sorted(f for directory in args.traces for f in directory.glob(task + "_*.npz"))
        fit((args.teachers.parent/paths[task]).resolve(), episodes, task, args.output, args.epochs,
            args.lr, args.smoothing, args.seed)
