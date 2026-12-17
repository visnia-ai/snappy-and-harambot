"""PPO for any robot and any task.

Nothing here depends on which robot or task is being trained: sizes come from
the environment. Runs on CPU; the algorithm is the standard one (GAE, clipped
surrogate, KL-adaptive learning rate, running observation normaliser).

A run directory holds everything needed to pick the policy up again or deploy
it: the weights, an ONNX file with the normaliser baked in, and ``policy.json``
describing the interface (joint order, standing pose, action scale, control
rate) and which version of the design it was trained on.
"""

from __future__ import annotations

import copy
import json
import os
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .robot import Robot, load_robot
from .tasks import Env, load_task


@dataclass
class TrainConfig:
    robot: str = "crab-mini"
    task: str = "walk"
    run: str = "runs/crab-mini-walk"
    n_worlds: int = 1024
    iterations: int = 300
    horizon: int = 24                   # control steps per rollout (about half a second)
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    target_kl: float = 0.01
    entropy: float = 0.003
    max_grad_norm: float = 1.0
    init_std: float = 0.7
    final_std: float = 0.25             # exploration noise is capped, and the cap falls to this
    anneal_share: float = 0.6           # ... over this share of the run
    hidden: tuple[int, ...] = (256, 256, 128)
    eval_every: int = 25
    stream_worlds: int = 64             # worlds published to runs/<run>/stream.bin for Robot Studio (0: none)
    seed: int = 0
    resume: str | None = None
    backend: str = "cpu"                # "gpu" steps the physics with MuJoCo Warp
    clips: bool = True                  # film each evaluation (needs a display or EGL, and ffmpeg)
    critic_warmup: int = 5              # after a resume: iterations of value-only updates
    device: str | None = None           # the GPU backend's device (default cuda:0, the one CUDA_VISIBLE_DEVICES shows)
    # Rewards are multiplied by this before the returns are computed (Brax's reward_scaling; Mico's GPU trainer uses
    # 0.015). Actor and critic share one gradient-norm clip: with large returns the value loss's gradient fills it
    # and the policy's is scaled away. 1.0: as before.
    reward_scale: float = 1.0
    mem_fraction: float | None = None   # GPU: cap this process's share of the device's memory (shared GPUs)


class RunningNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        n = x.shape[0]
        total = self.count + n
        delta = x.mean(0) - self.mean
        self.var.copy_((self.var * self.count + x.var(0, unbiased=False) * n
                        + delta ** 2 * self.count * n / total) / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -8.0, 8.0)


def mlp(sizes: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-2], sizes[1:-1], strict=True):
        layers += [nn.Linear(a, b), nn.ELU()]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (256, 256, 128),
                 init_std: float = 0.7):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp((obs_dim, *hidden, act_dim))
        self.critic = mlp((obs_dim, *hidden, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def act_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.norm(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm(obs)).squeeze(-1)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.act_mean(obs), self.log_std.exp())


def widen_inputs(state: dict, obs_dim: int, resume: Path, robot: Robot, task: dict) -> dict:
    """A saved network (state dict) for fewer inputs than `obs_dim`, when its own inputs come first in this task's
    observation and the new ones after them (a fine-tune that adds an input: grasp-carry's stage input on a claws-up
    walk): zero weights from the new inputs, so the policy and the value start as they were, and the input normaliser
    at mean 0, variance 1 for them until it learns their statistics. The saved run's policy.json, if there is one,
    must show its observation as a prefix of this task's."""
    from .tasks import observation_layout

    old = int(state["norm.mean"].shape[0])
    if old > obs_dim:
        raise ValueError(f"{resume} takes {old} inputs, more than this task's {obs_dim}")
    meta = resume.with_name("policy.json")
    if meta.exists():
        same = {"joint_pos_minus_reference": "joint_pos_minus_home"}       # a reference is home where none moves
        theirs = [list(b) for b in json.loads(meta.read_text()).get("observation", [])]
        ours = [[same.get(name, name), size] for name, size in observation_layout(robot, task)]
        if theirs and [[same.get(name, name), size] for name, size in theirs] != ours[:len(theirs)]:
            raise ValueError(f"{resume}'s observation {theirs} is not the start of this task's {ours}")
    out = dict(state)
    extra = obs_dim - old
    mean, var = state["norm.mean"], state["norm.var"]
    out["norm.mean"] = torch.cat([mean, torch.zeros(extra, dtype=mean.dtype, device=mean.device)])
    out["norm.var"] = torch.cat([var, torch.ones(extra, dtype=var.dtype, device=var.device)])
    for net in ("actor", "critic"):
        w = state[f"{net}.0.weight"]
        out[f"{net}.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], extra, dtype=w.dtype, device=w.device)], 1)
    return out


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def export(model: ActorCritic, robot: Robot, task: dict, run: Path, obs_dim: int, env=None) -> Path:
    """Write policy.onnx and policy.json: the network, and what its inputs and outputs mean (robogym/skills.py and
    Robot Studio drive a policy from these two files alone)."""
    from .tasks import action_scales, observation_layout

    class Deploy(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, obs):
            return self.m.act_mean(obs)

    path = run / "policy.onnx"
    torch.onnx.export(Deploy(model).eval(), torch.zeros(1, obs_dim), str(path), input_names=["obs"],
                      output_names=["actions"], opset_version=17, dynamo=False,
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}})
    scales = action_scales(robot, task)
    act = task.get("action", {})
    goals = task.get("goals", {}).get("poses")
    ref = task.get("reference")
    (run / "policy.json").write_text(json.dumps(dict(
        robot=robot.name, task=task["name"], model_hash=robot.model_hash, control_hz=round(1 / robot.dt),
        observation=observation_layout(robot, task),
        clock_hz=float(task.get("params", {}).get("clock_hz", 0.0)),
        action="target = home + action_scale * action (the filtered action), clipped to joint limits",
        # one number for every joint, or one per joint (a task with action groups)
        action_scale=float(scales[0]) if np.allclose(scales, scales[0]) else scales.round(5).tolist(),
        action_filter=float(act.get("filter", robot.action_filter)),
        action_filter_rule="action += action_filter * (network_output - action), once per control step",
        joints=robot.joints, home=(env.home_np if env is not None else robot.home).round(5).tolist(),
        limits=robot.limits.round(4).tolist(), network_output_clip=float(act.get("clip", 4.0)),
        **({"goals": goals, "goal_input": "index into goals (0 = the first)"} if goals else {}),
        **({"style": task["style"], "style_rule": "the style joints' targets are their style reference (robogym/tasks.py "
            "style_reference: gait phase and command) + action_scale * action, the others home + ..."}
           if task.get("style") else {}),
        **({"moves": [m.get("name") for m in task["style"]["move"]], "move_input": "index into moves (0 = the first)"}
           if (task.get("style") or {}).get("move") else {}),
        **({"reference": ref["name"], "reference_input": "time along the reference / its duration, capped at 1",
            "reference_duration_s": round(env.ref_duration, 4) if env is not None else None} if ref else {}),
        # [stages]: the operator's commands; the joints' reference passes through each command's keys (a smoothstep
        # from where it was to each key's pose, in order), the targets are that reference + action_scale * action, and
        # the observation's joint positions are measured from it
        **({"stages": env.stages, "stage_input": "the last command's index, and the seconds since it / 3 capped at 1",
            "stage_keys": {name: [{"at": round(at, 4), "pose": "here" if pose is None else [round(float(v), 5) for v in
                np.asarray(env.xp.host(pose))]} for at, pose in keys] for name, keys in zip(env.stages, env.stage_keys)},
            "stage_rule": "u = clip((t - t_prev) / (at - t_prev), 0, 1); reference = prev + (3u^2 - 2u^3)(pose - prev); "
                          "the first key's prev is the reference when the command came; a pose \"here\" is that reference",
            "walk_after_s": float(env.stage_sched["walk_s"])} if env is not None and env.stages else {}),
        # command input = command / command_scale, command in m/s forward, m/s left, rad/s turn
        **({"command_scale": env.cmd_scale_np.round(6).tolist(), "home_height_m": round(robot.home_height, 5)}
           if env is not None else {})), indent=1))
    return path


def train(cfg: TrainConfig) -> Path:
    from .evaluate import evaluate_task, is_skill_task, load_policy, render_grid, render_video

    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    frac = cfg.mem_fraction or (float(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"])
                                if cfg.backend == "gpu" and "XLA_PYTHON_CLIENT_MEM_FRACTION" in os.environ else None)
    if frac and cfg.backend == "gpu" and torch.cuda.is_available():
        # A shared GPU: hold this process to its share of the memory (robogym remote sets the profile's share).
        torch.cuda.set_per_process_memory_fraction(min(1.0, frac))
    run = Path(cfg.run)
    run.mkdir(parents=True, exist_ok=True)
    log_file = (run / "log.txt").open("a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    robot, task = load_robot(cfg.robot, seed=cfg.seed), load_task(cfg.task)
    (run / "config.json").write_text(json.dumps(dict(asdict(cfg), model_hash=robot.model_hash), indent=2))
    env = Env(robot, task, cfg.n_worlds, seed=cfg.seed, backend=cfg.backend, device=cfg.device)
    if cfg.stream_worlds:
        env.attach_stream(run, cfg.stream_worlds)      # Robot Studio's live training view
    # On the GPU backend the environment lives on the device: observations, rewards and actions stay there.
    on_device = env.xp.name == "torch"
    dev = env.xp.device if on_device else torch.device("cpu")
    model = ActorCritic(env.obs_dim, env.act_dim, cfg.hidden, cfg.init_std).to(dev)
    N, T = env.B, cfg.horizon
    log(f"{robot.name} / {task['name']}: {robot.n} joints, obs {env.obs_dim}, {N} worlds x {T} steps = "
        f"{N * T} samples per iteration, design {robot.model_hash}, physics on {cfg.backend}, network on {dev}")

    obs = env.reset()
    warmup, widened = 0, False
    if cfg.resume:
        state = torch.load(cfg.resume, weights_only=True, map_location=dev)
        had = int(state["norm.mean"].shape[0])
        widened = had != env.obs_dim
        if widened:
            state = widen_inputs(state, env.obs_dim, Path(cfg.resume), robot, task)
            log(f"resumed from {cfg.resume} with {env.obs_dim - had} more inputs than it had ({had}): the new ones get "
                "zero weights (the policy starts as it was) and a fresh optimiser state")
        model.load_state_dict(state)
        warmup = cfg.critic_warmup
    else:
        model.norm.update(obs.float() if isinstance(obs, torch.Tensor) else torch.from_numpy(obs).to(dev))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    lr = cfg.lr
    if cfg.resume:
        # Carry on at the step size the earlier run had settled to. Starting again from the
        # default takes one step a hundred times too large and wrecks the policy it loaded.
        saved = Path(cfg.resume).with_name("trainer.pt")
        if saved.exists():
            state = torch.load(saved, weights_only=True, map_location=dev)
            if not widened:                     # (the first layers' moments are for the narrower network)
                opt.load_state_dict(state["opt"])
            lr = float(state["lr"])
        else:
            lr = 1e-5                           # no record: start at the smallest and let it grow
        for group in opt.param_groups:
            group["lr"] = lr

    obs_buf = torch.zeros(T, N, env.obs_dim, device=dev)
    act_buf = torch.zeros(T, N, env.act_dim, device=dev)
    logp_buf, val_buf, rew_buf, done_buf = (torch.zeros(T, N, device=dev) for _ in range(4))
    def host(x):
        """The trainer's tensor for an environment array: as it is on the device, else from the host's numpy."""
        if isinstance(x, torch.Tensor):
            return x.float()
        return torch.from_numpy(np.ascontiguousarray(x)).float().to(dev)
    history = []
    t_start = time.time()

    stop = {"asked": False}

    def ask_stop(*_):  # Ctrl-C, or Robot Studio's "Stop & save": finish this iteration, save, and stop
        if not stop["asked"]:
            log("stop asked: saving after this iteration (again to quit at once)")
            stop["asked"] = True
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, ask_stop)
    # `robogym remote stop` sends SIGTERM: save as for Ctrl-C (2026-11-03: a remote run stopped at iteration 225 with no
    # evaluation yet had no model.pt to resume from)
    signal.signal(signal.SIGTERM, ask_stop)
    actor_params = [*model.actor.parameters(), model.log_std]
    critic_params = list(model.critic.parameters())

    def grad_norm(params) -> torch.Tensor:
        norms = [q.grad.norm() for q in params if q.grad is not None]
        # none during a resume's critic warm-up, where only the value loss is backpropagated
        return torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.zeros((), device=dev)
    stopped_at = None

    for it in range(1, cfg.iterations + 1):
        t0 = time.time()
        env.training_progress = (it - 1) / max(1, cfg.iterations - 1)     # the task's [curriculum] ramps follow it
        for t in range(T):
            o = host(obs)
            with torch.no_grad():
                d = model.dist(o)
                a = d.sample()
                obs_buf[t], act_buf[t] = o, a
                logp_buf[t], val_buf[t] = d.log_prob(a).sum(-1), model.value(o)
            obs, r, term, trunc = env.step(a if on_device else a.cpu().numpy())
            r = host(r) * cfg.reward_scale
            # A time-limit cut is not a failure: stand in for the lost future with the value.
            r += cfg.gamma * val_buf[t] * host(trunc)
            rew_buf[t], done_buf[t] = r, host(term | trunc)
        with torch.no_grad():
            last_val = model.value(host(obs))

        adv = torch.zeros(T, N, device=dev)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nxt = last_val if t == T - 1 else val_buf[t + 1]
            delta = rew_buf[t] + cfg.gamma * nxt * (1 - done_buf[t]) - val_buf[t]
            gae = delta + cfg.gamma * cfg.lam * (1 - done_buf[t]) * gae
            adv[t] = gae
        ret = adv + val_buf

        flat = lambda x: x.reshape(T * N, *x.shape[2:])  # noqa: E731
        b_obs, b_act, b_logp, b_adv, b_ret = map(flat, (obs_buf, act_buf, logp_buf, adv, ret))
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        kls, diag = [], []
        for _ in range(cfg.epochs):
            for idx in torch.randperm(T * N, device=dev).split(T * N // cfg.minibatches):
                d = model.dist(b_obs[idx])
                logp = d.log_prob(b_act[idx]).sum(-1)
                ratio = (logp - b_logp[idx]).exp()
                surr = torch.min(ratio * b_adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b_adv[idx]).mean()
                v_loss = ((model.value(b_obs[idx]) - b_ret[idx]) ** 2).mean()
                loss = v_loss if it <= warmup else -surr + v_loss - cfg.entropy * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                with torch.no_grad():   # before the shared clip: how much of it each network's gradient takes
                    diag.append(torch.stack([grad_norm(actor_params), grad_norm(critic_params), v_loss.detach()]))
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = (b_logp[idx] - logp).mean().item()
                kls.append(kl)
                if it > warmup:
                    if kl > 2 * cfg.target_kl:
                        lr = max(lr / 1.5, 1e-5)
                    elif kl < 0.5 * cfg.target_kl:
                        lr = min(lr * 1.5, 1e-3)
                    for group in opt.param_groups:
                        group["lr"] = lr
            with torch.no_grad():
                # The cap on exploration noise falls through the run. Left alone, a policy
                # that gets about by being shaken keeps its noise high for ever, and does
                # nothing once the noise is switched off for deployment.
                frac = min(1.0, it / max(1, cfg.anneal_share * cfg.iterations))
                cap = cfg.init_std + (cfg.final_std - cfg.init_std) * frac
                model.log_std.clamp_(np.log(0.05), np.log(max(cap, 0.05)))
        # The normaliser only moves between iterations, so the log-probabilities
        # recorded during a rollout stay valid for the whole update that uses them.
        model.norm.update(b_obs)

        stats = env.pop_stats()
        g_actor, g_critic, v_loss_mean = (float(x) for x in torch.stack(diag).mean(0).cpu())
        row = dict(it=it, steps=it * N * T, sps=int(N * T / (time.time() - t0)), kl=float(np.mean(kls)), lr=lr,
                   std=model.log_std.detach().exp().mean().item(), grad_actor=g_actor, grad_critic=g_critic,
                   v_loss=v_loss_mean, **stats)
        history.append(row)
        if it % 5 == 0 or it == 1:
            lead = "track_velocity" if "track_velocity" in env.weights else next(iter(env.weights))
            log(f"it {it:4d} | {row['steps'] / 1e6:5.1f}M | {row['sps']:6d} sps | ret {stats.get('ret', float('nan')):7.1f} | "
                f"ep {stats.get('length_s', float('nan')):5.1f}s | falls {stats.get('fall_rate', float('nan')):.2f} | "
                f"{lead} {stats.get('term/' + lead, float('nan')):.2f} | over-rated {stats.get('term/over_rated', 0):.3f} | "
                f"std {row['std']:.2f} | kl {row['kl']:.4f} | grad actor {g_actor:.2g} critic {g_critic:.2g}")

        if it % cfg.eval_every == 0 or it == cfg.iterations:
            torch.save(model.state_dict(), run / "model.pt")
            torch.save({"opt": opt.state_dict(), "lr": lr}, run / "trainer.pt")
            export(copy.deepcopy(model).cpu(), robot, task, run, env.obs_dim, env)
            # the evaluation that suits the task (getting up: success from the task's own start poses; terrain: each
            # band; walking: fixed commands), in its quick form
            report = evaluate_task(robot, task, load_policy(run / "policy.onnx"), quick=True)
            row["eval"] = {c["label"]: c["tracking"] for c in report["commands"]}
            row["eval_falls"] = report["falls"]
            row["eval_worst"] = report["worst_rms_over_rated"]
            report["iteration"] = it
            _write_atomic(run / "report.json", json.dumps(report, indent=1))
            try:        # a clip per evaluation, so progress can be watched and not just plotted
                if is_skill_task(task):
                    raise RuntimeError("no clips for skill tasks yet")
                if not cfg.clips:
                    raise RuntimeError("clips are off for this run; `robogym follow` films them elsewhere")
                render_video(robot, task, load_policy(run / "policy.onnx"), run / "clips" / f"it{it:04d}.mp4", "brief")
                render_grid(robot, task, load_policy(run / "policy.onnx"), run / "clips" / f"grid{it:04d}.mp4",
                            noise_std=model.log_std.detach().exp().cpu().numpy(), seconds=6.0)
            except Exception as exc:  # noqa: BLE001  no display, no ffmpeg: training goes on without pictures
                if cfg.clips:
                    log(f"   (no clip: {exc})")
            log("   eval: " + ", ".join(f"{c['label']} {c['tracking']:.0%}" for c in report["commands"])
                + (" (success)" if report.get("kind") == "skill" else "")
                + f" | falls {report['falls']} | worst servo {report['worst_joint']} at "
                  f"{report['worst_rms_over_rated']:.0%} of rated (rms)")
        _write_atomic(run / "history.json", json.dumps(history))   # read while it trains: never half-written
        if stop["asked"]:
            torch.save(model.state_dict(), run / "model.pt")
            torch.save({"opt": opt.state_dict(), "lr": lr}, run / "trainer.pt")
            export(copy.deepcopy(model).cpu(), robot, task, run, env.obs_dim, env)
            stopped_at = it
            break

    if stopped_at is not None:   # not "done": the run can be resumed from model.pt
        log(f"stopped at iteration {stopped_at} of {cfg.iterations} after {(time.time() - t_start) / 60:.1f} min; "
            f"model.pt and {run / 'policy.onnx'} saved (not evaluated)")
    else:
        log(f"done in {(time.time() - t_start) / 60:.1f} min -> {run / 'policy.onnx'}")
    env.close()
    return run / "policy.onnx"
