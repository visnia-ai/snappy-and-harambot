"""Distill a smoother actor from an existing one, corrected on the student's own states. Simulation only.

    python scripts/distill_smooth.py run --output runs/stress_20261213/distill/a --rounds 4
    python scripts/distill_smooth.py skate --output runs/stress_20261213/distill/s      # the four skating actors

Round 0 rolls out the teacher; every later round the student of the round before. Each visited observation is
labelled with the teacher's action there. The labels of each stretch of the skill are then low-passed as servo
targets with a zero-phase filter (it sees the whole stretch, so nothing lags), and the student is fitted to all
rounds' labels. It learns the teacher's motion without its chatter, on the states it reaches itself.

Rollouts use the fitted controller with mico.env.stress_tuned(): the standard suite's scenario of the task
(scripts/eval_stability.py: floors, write delays, a shove) and the stress harness's family of the same name at
every level (mico/stress.py) on robots from TRAIN_SEED on, which no split of the stress tests holds.
The filtered gait can settle at another lean and speed than the teacher's: --lean-bias labels each state with
the teacher's action for a torso leaning that much further forward, and --speed-gain with its action for a
command that much higher, so the student holds itself further back or runs faster than plain imitation would.
Skating distils its four actors together (they hand over to one another), each on the observations the
skating controller gave it, with the labels low-passed as actions: they are residuals on a stride that is
smooth already. The observation statistics, the architecture and the critic are the teacher's. Each round's
actor is saved as OUTPUT/ROLE_rN; choose one in closed loop (runs/stress_20261213/ab_supply.py, trick_ab.py
with STRESS_MANIFEST).
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

TRAIN_SEED = 300_000  # the stress splits start at 510,000 (mico/stress.py: SPLITS)
SUITE_SEED = 884_300
TERRAINS = ("flat", "rough", "soft", "obstacles")
DELAYS = (8, 10, 12, 14, 16)
SPEEDS = (.45, .55, .65)
SKATE_ROLES = ("rollerblade_normal", "rollerblade_arc", "rollerblade_fast", "rollerblade_brake")
SKATE_SCENARIOS = ("glide", "fast_left", "fast_right", "left_leg", "right_leg")


def rollout(job):
    """One trial with the actor in `paths` acting. Returns the task's steps (tick, observation, action base,
    action scale) and whether the trial went well."""
    kind, paths, task, spec = job
    import torch
    torch.set_num_threads(1)
    import eval_stability as es
    from mico.env import stress_tuned
    from mico.skills import SkillController
    if not hasattr(es, "plain_robot_like"):
        es.plain_robot_like = es.robot_like
        es.robot_like = lambda: {**es.plain_robot_like(), **stress_tuned()}
    if task == "skate":
        return skate_rollout(kind, paths, spec)
    rows, tick = [], [0]

    def record(ctl, i=None):
        if ctl.task_of(ctl.state) == task and ctl.obs is not None:
            env = ctl.env
            rows.append((tick[0], np.asarray(ctl.obs, dtype=np.float32).copy(), env._action_base().copy(),
                         env.action_scales.copy()))
        tick[0] += 1

    if kind == "suite":
        terrain, delay, seed, push, speed = spec
        result = es.trial(paths, task, terrain, delay, seed, push, 10., speed, recorder=record)
        ok = bool(result["completed"])
    else:
        from mico import stress
        seed, level = spec
        plain = SkillController.step

        def step(self):
            record(self)
            return plain(self)

        SkillController.step = step
        try:
            row = stress.trial(paths, task, seed, level, None, tuple(stress_tuned().items()))
        finally:
            SkillController.step = plain
        ok = not row["falls"]
    if not rows:
        return None
    ticks, obs, base, scale = (np.array(column) for column in zip(*rows))
    return {task: (ticks, obs, base, scale)}, ok


def skate_rollout(kind, paths, spec):
    """One skating trial: per actor, the control steps it acted in and the observations the controller gave it."""
    import eval_stability as es
    from mico import rollerblade_policy, stress
    from mico.env import stress_tuned
    controller = rollerblade_policy.RollerbladeController
    if not hasattr(controller, "plain_act"):
        controller.plain_act = controller.act

        def act(self, obs, env):
            controller.now = round(env.data.time / env.dt)
            return controller.plain_act(self, obs, env)

        controller.act = act
    actors = {k: (es.policy if kind == "suite" else stress.policy)(paths[k]) for k in SKATE_ROLES}
    rows = {k: [] for k in SKATE_ROLES}

    def recording(role, obs):
        rows[role].append((controller.now, np.asarray(obs, dtype=np.float32).copy()))
        return type(actors[role]).act(actors[role], obs)

    try:
        for k, actor in actors.items():
            actor.act = lambda obs, role=k: recording(role, obs)
        if kind == "suite":
            scenario, delay, seed, push = spec
            ok = bool(es.trial(paths, scenario, "flat", delay, seed, push)["completed"])
        else:
            seed, level = spec
            ok = not stress.trial(paths, "skate", seed, level, None, tuple(stress_tuned().items()))["falls"]
    finally:
        for actor in actors.values():
            del actor.act
    out = {}
    for k, steps in rows.items():
        if steps:
            ticks, obs = (np.array(column) for column in zip(*steps))
            out[k] = (ticks, obs, 0., 1.)  # labels are low-passed as actions
    return (out, ok) if out else None


def jobs(paths, task, round_index, suite, stress, levels=("fitted", "mild", "stress")):
    out = []
    if task == "skate":
        for n in range(suite):
            out.append(("suite", paths, task, (SKATE_SCENARIOS[n % 5], DELAYS[(n // 5) % len(DELAYS)],
                                               SUITE_SEED + 1000 * round_index + n, .05 if n % 2 else 0.)))
        suite = 0
    for n in range(suite):
        terrain, delay = TERRAINS[n % len(TERRAINS)], DELAYS[(n // len(TERRAINS)) % len(DELAYS)]
        push = 0. if n % 3 == 0 else .08 * (-1) ** n
        out.append(("suite", paths, task, (terrain, delay, SUITE_SEED + 1000 * round_index + n, push,
                                           SPEEDS[n % len(SPEEDS)])))
    for n in range(stress):
        out.append(("stress", paths, task, (TRAIN_SEED + 1000 * round_index + n, levels[n % len(levels)])))
    return out


def label(teacher, ticks, obs, base, scale, cutoff_hz, dt=.02, lean_bias=0., speed_gain=1.):
    """The teacher's actions on these observations, and the same after each stretch's targets are low-passed.
    lean_bias [rad]: the teacher is shown gravity turned that far towards a forward lean (observations 3:6,
    forward is -y); speed_gain: and the forward command (observation 6) times this."""
    import torch
    from scipy.signal import butter, filtfilt
    x = torch.as_tensor(teacher.norm.normalize_obs(obs), dtype=torch.float32)
    shown = obs
    if lean_bias or speed_gain != 1.:
        shown = obs.copy()
        c, s = np.cos(lean_bias), np.sin(lean_bias)
        shown[:, 4] = obs[:, 4] * c + obs[:, 5] * s
        shown[:, 5] = -obs[:, 4] * s + obs[:, 5] * c
        shown[:, 6] = obs[:, 6] * speed_gain
    with torch.no_grad():
        seen = torch.as_tensor(teacher.norm.normalize_obs(shown), dtype=torch.float32)
        action = teacher.model.policy._predict(seen, deterministic=True).clamp(-1, 1).numpy()
    target = base + action * scale
    smooth = target.copy()
    b, a = butter(3, cutoff_hz * 2 * dt)
    for stretch in np.split(np.arange(len(ticks)), np.flatnonzero(np.diff(ticks) != 1) + 1):
        if len(stretch) > 30:
            smooth[stretch] = filtfilt(b, a, target[stretch], axis=0)
    return x, torch.as_tensor(np.clip((smooth - base) / scale, -1, 1), dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("run", "walk", "skate"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs/studio_policies.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--suite", type=int, default=40, help="suite trials per round")
    parser.add_argument("--stress", type=int, default=40, help="stress-harness trials per round")
    parser.add_argument("--cutoff", type=float, default=7., help="Hz, the labels' low-pass")
    parser.add_argument("--epochs", type=int, default=6, help="passes over all labels after each round")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--levels", default="fitted,mild,stress", help="stress-harness levels of the rollouts")
    parser.add_argument("--bad-weight", type=float, default=1.,
                        help="weight of the labels from trials that went badly (they hold the states to recover from)")
    parser.add_argument("--lean-bias", type=float, default=0., help="deg, see the module text")
    parser.add_argument("--speed-gain", type=float, default=1., help="see the module text")
    args = parser.parse_args()
    import torch
    from mico.skills import load_policy
    torch.manual_seed(0)
    torch.set_num_threads(4)
    paths = {k: str((args.manifest.parent / v).resolve()) for k, v in json.loads(args.manifest.read_text()).items()}
    roles = SKATE_ROLES if args.task == "skate" else (args.task,)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    made = {}
    for role in roles:
        source = Path(paths[role])
        teacher, student = load_policy(source), load_policy(source)
        actor = student.model.policy
        params = [*actor.mlp_extractor.policy_net.parameters(), *actor.action_net.parameters()]
        made[role] = dict(source=source, teacher=teacher, student=student, actor=actor, params=params, data=[],
                          initial=torch.cat([p.detach().flatten() for p in params]),
                          optimiser=torch.optim.Adam(params, lr=args.lr))
    acting = dict(paths)
    args.output.mkdir(parents=True, exist_ok=True)
    for r in range(args.rounds):
        todo, results = jobs(acting, args.task, r, args.suite, args.stress, tuple(args.levels.split(","))), []
        for attempt in range(4):  # MuJoCo now and then takes a worker down, and the pool with it
            futures, failed = [], []
            with ProcessPoolExecutor(args.workers) as pool:
                futures = [(job, pool.submit(rollout, job)) for job in todo]
                for job, future in futures:
                    try:
                        results.append(future.result())
                    except BrokenProcessPool:
                        failed.append(job)
            todo = failed
            if not todo:
                break
            print(f"round {r}: {len(todo)} trials run again after a worker crash", flush=True)
        results = [x for x in results if x]
        went_well = sum(ok for _, ok in results)
        for steps, ok in results:
            for role, (ticks, obs, base, scale) in steps.items():
                x, y = label(made[role]["teacher"], ticks, obs, base, scale, args.cutoff,
                             lean_bias=np.radians(args.lean_bias), speed_gain=args.speed_gain)
                made[role]["data"].append((x, y, torch.full((len(x),), 1. if ok else args.bad_weight)))
        print(f"round {r}: {len(results)} trials, {went_well} went well", flush=True)
        for role, m in made.items():
            actor, params = m["actor"], m["params"]
            x, y, w = (torch.cat([d[i] for d in m["data"]]) for i in range(3))
            with torch.no_grad():
                before = float((actor._predict(x, deterministic=True) - y).abs().mean())
            for _ in range(args.epochs):
                for idx in torch.randperm(len(x)).split(512):
                    error = (actor._predict(x[idx], deterministic=True) - y[idx]).square().mean(dim=1)
                    loss = (w[idx] * error).mean()
                    m["optimiser"].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, .5)
                    m["optimiser"].step()
            with torch.no_grad():
                after = float((actor._predict(x, deterministic=True) - y).abs().mean())
            folder = args.output / f"{role}_r{r}"
            folder.mkdir(parents=True)
            for name in ("config.json", "task.json", "vecnormalize.pkl"):  # not approval.json: a new actor is not reviewed
                if (m["source"] / name).exists():
                    shutil.copyfile(m["source"] / name, folder / name)
            m["student"].model.save(folder / "model.zip")
            delta = float(torch.linalg.vector_norm(torch.cat([p.detach().flatten() for p in params])
                                                   - m["initial"]))
            meta = dict(task=role, source=m["source"].name, source_sha256=digest(m["source"] / "model.zip"),
                        model_sha256=digest(folder / "model.zip"), method="scripts/distill_smooth.py",
                        round=r, rounds=args.rounds, suite_trials=args.suite, stress_trials=args.stress,
                        cutoff_hz=args.cutoff, epochs=args.epochs, learning_rate=args.lr, observations=len(x),
                        levels=args.levels, bad_weight=args.bad_weight, lean_bias_deg=args.lean_bias,
                        speed_gain=args.speed_gain,
                        actor_delta_l2=delta, simulation_only=True)
            (folder / "training_args.json").write_text(json.dumps(meta, indent=2))
            print(f"  {role}: {len(x)} labels, mean |action - label| {before:.4f} -> {after:.4f}, "
                  f"actor moved {delta:.3f}", flush=True)
            acting[role] = str(folder.resolve())


if __name__ == "__main__":
    main()
