"""Distill smoother servo targets into an existing SB3 actor from delayed Studio rollouts.

Keeps the observation statistics, architecture, reference motion and simulation
unchanged. Fit only active steps for the selected role. Evaluate saved runs in
closed loop with eval_stability.py before selecting any candidate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from eval_stability import DELAYS, SKATE, trial, policy
from mico.env import ROLL_TASKS
from mico.servo import ERROR_GAIN, HD1910_M6
from mico.terrain import LABELS


def collect(paths, task, offset, repeats, effort_weight=0., terrains=("flat", "rough")):
    series = []
    teacher = policy(paths[task])
    for n in range(repeats):
        for j, delay in enumerate(DELAYS):
            rows = []

            def record(controller, i):
                if controller.task_of(controller.state) == task:
                    env = controller.env
                    obs = teacher.norm.normalize_obs(controller.obs)
                    # The target for zero motor current at the estimated application time.
                    # This is a training label only. The actor still sees its ordinary observation.
                    speed = env.data.qvel[env.act_qvel]
                    pos = env.data.qpos[env.act_qpos] + env.zero_offset
                    gain = env.cfg.servo_kp * env.servo_gain * ERROR_GAIN * HD1910_M6["error_gain_ratio"]
                    coast = pos + speed * (delay*.001 + (env.cfg.servo_kd +
                             HD1910_M6["kt"]/env.cfg.supply_voltage)/gain)
                    rows.append((obs.copy(), env._action_base().copy(), env.action_scales.copy(), coast))

            scenario = "knuckle_walk" if task == "recovery" else task
            result = trial(paths, scenario, terrains[n % len(terrains)], delay, offset + 5*n+j,
                           0 if n == 0 else .06*(-1)**j, recorder=record)
            if len(rows) < 10:
                continue
            obs, base, scale, coast = (np.array(column) for column in zip(*rows))
            with torch.no_grad():
                actions = teacher.model.policy._predict(torch.Tensor(obs), deterministic=True).clamp(-1,1).numpy()
            # Smooth each episode independently, in radians. Never mix the end of one trial into the next.
            target = base + actions*scale
            filtered = gaussian_filter1d(target, 1.65, axis=0, mode="nearest")
            # Regularize high load across all joints together. Limit influence
            # of the extrapolation during fast contact changes.
            lead = filtered - coast
            overload = np.linalg.norm(lead, axis=1, keepdims=True)
            weight = effort_weight * np.clip(overload / .32, .25, 1.)
            filtered -= weight * np.clip(lead, -.25, .25)
            smooth = np.clip((filtered-base)/scale, -1, 1)
            series.append((obs, actions, smooth, delay, bool(result["completed"])))
    if not series or {s[3] for s in series} != set(DELAYS):
        raise ValueError(f"{task} did not run at all five delays")
    return series


def collect_skating(paths, offset, repeats):
    """Keep contiguous active periods separate at wheel-controller handoffs.

    Steering uses a mirrored observation/action pair. Smooth residuals in
    the actor's canonical coordinates to retain the built-in skating stride.
    """
    roles = [k for k in paths if k.startswith("rollerblade_")]
    series = {k: [] for k in roles}
    for n in range(repeats):
        for j, delay in enumerate(DELAYS):
            for scenario in SKATE:
                blocks = []
                originals = {k: policy(paths[k]).act for k in roles}

                def recording(k, obs):
                    if not blocks or blocks[-1][0] != k:
                        blocks.append((k, [], []))
                    action = originals[k](obs)
                    blocks[-1][1].append(policy(paths[k]).norm.normalize_obs(obs).copy())
                    blocks[-1][2].append(action.copy())
                    return action

                try:
                    for k in roles:
                        policy(paths[k]).act = lambda obs, role=k: recording(role, obs)
                    result = trial(paths, scenario, "flat", delay, offset+5*n+j, .05 if n%2 else 0.)
                finally:
                    for k in roles:
                        policy(paths[k]).act = originals[k]
                for k, obs, actions in blocks:
                    if len(actions) < 10:
                        continue
                    filtered = gaussian_filter1d(actions, 1.3, axis=0, mode="nearest")
                    series[k].append((np.array(obs), np.array(actions), filtered, delay, result["completed"]))
    return series


def fit(paths, task, output, offset, repeats, epochs, lr, series=None, effort_weight=0., terrains=("flat", "rough")):
    torch.manual_seed(offset)
    torch.set_num_threads(1)
    if series is None:
        series = collect(paths, task, offset, repeats, effort_weight, terrains)
    if {s[3] for s in series} != set(DELAYS):
        raise ValueError(f"{task} did not run at all five delays")
    teacher = policy(paths[task])
    model = teacher.model
    actor = model.policy
    x, old, target = [torch.Tensor(np.concatenate([s[i] for s in series])) for i in range(3)]
    weights = torch.Tensor(np.concatenate([np.full(len(s[0]), 1. if s[4] else .35) for s in series]))
    params = [*actor.mlp_extractor.policy_net.parameters(), *actor.action_net.parameters()]
    initial = torch.cat([p.detach().flatten() for p in params])
    opt = torch.optim.Adam(params, lr=lr)
    source = Path(paths[task])
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for epoch in range(1, max(epochs)+1):
        for idx in torch.randperm(len(x)).split(384):
            pred = actor._predict(x[idx], deterministic=True)
            desired = target[idx] if task in ROLL_TASKS else .8*target[idx]+.2*old[idx]
            error = (pred-desired).square().mean(dim=1)
            loss = (weights[idx]*error).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, .5)
            opt.step()
        if epoch in epochs:
            delta = float(torch.linalg.vector_norm(torch.cat([p.detach().flatten() for p in params])-initial))
            assert 0 < delta < float("inf")
            folder = output / f"{task}_e{epoch}"
            folder.mkdir(parents=True)
            for name in ("config.json", "task.json", "vecnormalize.pkl"):
                shutil.copyfile(source/name, folder/name)
            model.save(folder/"model.zip")
            meta = dict(task=task, source=source.name, source_sha256=digest(source/"model.zip"),
                        model_sha256=digest(folder/"model.zip"), actor_delta_l2=delta, epochs=epoch,
                        observations=len(x), learning_rate=lr, offset=offset, repeats=repeats, effort_weight=effort_weight,
                        terrains=["flat"] if task.startswith("rollerblade_") else list(terrains[:repeats]),
                        delay_ms=sorted({s[3] for s in series}), simulation_only=True)
            (folder/"training_args.json").write_text(json.dumps(meta, indent=2))
            print(task, epoch, len(x), delta, flush=True)
    policy.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--offset", type=int, default=43500)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--terrains", choices=tuple(LABELS), nargs="+", default=["flat", "rough"],
                   help="Cycle through these floors, one repeat per floor. Skating stays on flat ground.")
    p.add_argument("--epochs", type=int, nargs="+", default=[2, 8, 24])
    p.add_argument("--lr", type=float, default=.00025)
    p.add_argument("--effort-weight", type=float, default=0., help="Body only. Fraction of predicted load to shed.")
    p.add_argument("tasks", nargs="+")
    a = p.parse_args()
    if not 0 <= a.effort_weight <= 1 or (a.effort_weight and any(t.startswith("rollerblade_") for t in a.tasks)):
        p.error("Use an effort weight between 0 and 1 for body training only")
    paths = {k:str((a.manifest.parent/v).resolve()) for k,v in json.loads(a.manifest.read_text()).items()}
    skating = collect_skating(paths, a.offset, a.repeats) if any(t.startswith("rollerblade_") for t in a.tasks) else {}
    for task in a.tasks:
        fit(paths, task, a.output, a.offset, a.repeats, a.epochs, a.lr, skating.get(task), a.effort_weight, a.terrains)
