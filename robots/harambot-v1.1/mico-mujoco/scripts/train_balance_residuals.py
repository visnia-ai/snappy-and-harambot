"""Learn small feedback policies on top of a frozen Harambot Walk actor in CPU MuJoCo.

Run with --help. Uses simulated sensors only. Neither training nor evaluation
writes to the policy registry, exported bundle or hardware runtime.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "hardware")]

from harambot_runtime import robot, shove, studio_control

from mico.env import (
    ACT_JOINTS,
    JITTER_WEIGHT,
    SCENE_XML,
    MicoWalkEnv,
    robot_like,
    target_jitter,
    task_config,
)
from mico.hardware_control import WalkRamp, encoder
from mico.stability import oscillation, quiet_frames, within_budget
from mico.stand_balance import STAND, StandTrial

DT = .02
ARMS = (.678, .341, 0., 0., .68, .88)
NOD = (*ARMS[:2], 0., 1., *ARMS[4:])
ZERO = np.zeros(3)


@dataclass(frozen=True)
class Case:
    seed: int
    terrain: str
    task: str
    push: float = 0.
    drive: int = 0
    speed: float = 0.
    turn: float = 0.
    hz: float = 0.
    amplitude: float = 0.
    axis: int = 0
    grip: float = 0.
    archive: bool = False


@lru_cache(None)
def bundle():
    path = ROOT.parent / "bundle"
    if not path.is_dir():
        path = ROOT.parent / "out_robot_walk_lift2m_sym"
    cfg, files = robot.load(path)
    if [j["name"] for j in cfg["joints"]] != ACT_JOINTS or cfg["dt"] != DT:
        raise ValueError("Incompatible bundle")
    return cfg, {k: files[k] for k in ("walk", "getup")}


@lru_cache(None)
def world(terrain, archive):
    options = robot_like()
    # The exported actor and the write path below already apply the runtime filters.
    options.update(target_filter=False, hardware_control=False)
    cfg = task_config("walk", terrain="flat" if terrain == "rocker" else terrain,
                      terrain_extent=12. if terrain != "tiled" else 4.,
                      init_states=(("walk_ready", 1.),), init_joint_noise=0., init_base_velocity=0.,
                      init_base_angvel=0., push_velocity=0., randomize=True, **options)
    scene = ROOT.parent / "reference/assets/scene.xml" if archive else SCENE_XML
    if terrain == "rocker":
        from scripts.sysid_rocker import make_env

        env = make_env(cfg, .325)
    else:
        env = MicoWalkEnv(config=cfg, xml_path=scene)
    if archive and env.model_id != bundle()[0]["body_model_hash"]:
        raise ValueError("The reference scene must match the actor's original body")
    if not (np.allclose(env.ctrl_lo, bundle()[1]["walk"]["ctrl_lo"]) and
            np.allclose(env.ctrl_hi, bundle()[1]["walk"]["ctrl_hi"]) and env.dt == DT):
        raise ValueError("Joint ranges or control time step changed")
    return env, env.model.geom_friction[env.foot_geoms, 0].copy()


class StandPolicy:
    """Learned bounded hip roll, pitch and ankle corrections in a mirrored joint frame."""

    def __init__(self, weights):
        self.w = weights.reshape(3, 5)
        self.rates = np.zeros((6, 2))
        self.index = 0

    def apply(self, goal, q, gyro, gravity):
        self.rates[self.index] = gyro[:2]
        self.index = (self.index + 1) % len(self.rates)
        p, r = self.rates.mean(axis=0)
        # Both feedback and the planned upper-body motion are observable on the robot.
        sagittal = np.array([-gravity[1] / .08, gyro[0], p, (q[13] - q[10]) / 2, goal[17] - q[17]])
        lateral = np.array([gravity[0] / .08, gyro[1], r, (q[11] + q[14]) / 2, goal[16] - q[16]])
        hip, ankle = .12 * np.tanh(self.w[:2] @ sagittal)
        roll = .10 * math.tanh(self.w[2] @ lateral)
        result = goal.copy()
        result[[1, 2, 4, 6, 7, 9]] += (roll, hip, ankle, roll, -hip, -ankle)
        return result


def harmonics(phase):
    a = math.tau * phase
    return (1., math.sin(a), math.cos(a), math.sin(2*a), math.cos(2*a))


class WalkPolicy:
    """A phase-conditioned residual actor with a second output for ordinary joystick release."""

    def __init__(self, weights):
        self.legs = weights[:27].reshape(3, 9)
        self.stop = weights[27:]

    def apply(self, goal, phase, command, gyro, gravity):
        vx, _, turn = command
        result = goal.copy()
        for sign, start, t in ((1, 2, phase), (-1, 7, phase + .5)):
            features = (*harmonics(t), abs(turn), sign * gravity[0], gravity[1], gyro[0] * .05)
            result[start:start+3] += sign * vx * np.tanh(self.legs @ features)
        return result

    def duration(self, phase, command, gyro, gravity):
        # The same upper time bound as the runtime. Never used on loss of contact or an emergency stop.
        obs = (*harmonics(2*phase), command[0] * 4, abs(command[2]), gravity[1] * 8, gyro[0] * .5)
        return round(1 + .5 * (studio_control.WALK_BRAKE_MAX - 1) * (1 + math.tanh(self.stop @ obs)))


def initial(task):
    if task == "stand":
        return np.zeros(15)
    # Imitate a curved stride at startup. No lift envelope, activation rule or
    # phase-based stopping rule is used by the learned policy during a rollout.
    joints = bundle()[0]["joints"]
    teacher = robot.FootPlacement(joints)
    samples, actions = [], []
    for t in np.arange(50) / 50:
        goal = np.zeros(19)
        target = teacher.walk(goal, t, (.25, 0., .25), goal, goal, ZERO, ZERO)
        samples.append(harmonics(t))
        actions.append(np.arctanh(target[2:5] / .25))
    w = np.zeros((3, 9))
    w[:, :5] = np.linalg.lstsq(samples, actions, rcond=None)[0].T
    return np.r_[w.ravel(), np.zeros(9)]


def disturbance(case, tick, gyro, g):
    """Stress sensitivity to rocking sensed during a nod. Score only the real simulated motion."""
    if not case.hz or not 78 <= tick < 113:
        return gyro, g
    phase = (tick - 78) * DT * math.tau * case.hz
    amp = case.amplitude * min(1., (tick - 77) / 10, (113 - tick) / 6)
    gyro, g = gyro.copy(), g.copy()
    gyro[case.axis] += amp * math.sin(phase)
    a = (-1 if case.axis else 1) * amp * math.cos(phase) / (math.tau * case.hz)
    i = 1 - case.axis
    g[i], g[2] = math.cos(a)*g[i] - math.sin(a)*g[2], math.sin(a)*g[i] + math.cos(a)*g[2]
    return gyro, g


def simulate(job):
    """Matched no-reset trials. The variants differ only in the selected feedback policy."""
    case, kind, weights = job
    walk = case.task == "walk"
    baseline = kind in ("stock", "off", "no_lift", "instant")
    if baseline != (weights is None):
        raise ValueError(f"Unexpected or missing learned weights for {kind}")
    if (kind in ("instant", "no_lift", "learn_lift", "learn_stop") and not walk) or (
            walk and (case.speed <= 0. or case.drive <= 15)):
        raise ValueError(f"Invalid forward walking trial for {kind}")
    cfg, files = bundle()
    e, default_grip = world(case.terrain, case.archive)
    e.model.geom_friction[e.foot_geoms, 0] = default_grip
    e.reset(seed=case.seed)
    d, m = e.data, e.model
    if case.grip:
        m.geom_friction[e.foot_geoms, 0] = case.grip
        mujoco.mj_forward(m, d)
    ctl = robot.Controller(cfg, files)
    target = np.array([j["default"] for j in cfg["joints"]])
    ctl.start("stand", target)
    e.targets = encoder(target)
    e._set_ctrl()
    q = encoder(d.qpos[e.act_qpos] + e.zero_offset)
    smooth = robot.TargetSmoothing(target, q)
    handoff = robot.PoseHandoff()
    pose = studio_control.StandPose(cfg["joints"], range(19))
    pose.CROUCH, pose.BRACE_RATE = shove.STAND_CROUCH, shove.BRACE_RATE
    pose.enable(True)
    trial = StandTrial(case.task, e, case.push) if case.task in STAND else None
    if trial:
        trial.pose = pose
    actor = None if weights is None else (WalkPolicy if walk else StandPolicy)(weights)
    feet, ramp = robot.FootPlacement(cfg["joints"]), WalkRamp()
    request = np.array([case.speed, 0., case.turn])
    warm = 70
    length = case.drive + 180 if walk else trial.length if trial else 300
    release, catches, brake, failed = None, 0, 0, False
    positions, written, states = [], [], []
    for i in range(-warm, length):
        if trial:
            trial.drive(e, i)
        elif not walk:
            if i in (0, 77, 144, 173):
                pose.levels = {0: ARMS, 77: NOD, 144: ARMS, 173: pose.NEUTRAL}[i]
            if i == 94 and case.push:
                e.push(case.push * e._base_rotation()[:2, 0] if case.axis else
                       -case.push * e._base_rotation()[:2, 1])
        gyro, gravity = disturbance(case, i, *e.imu())
        last, q = q, encoder(d.qpos[e.act_qpos] + e.zero_offset)
        dq = (q - last) / DT
        if walk and i >= 0:
            if i == case.drive:
                if kind in ("stock", "no_lift", "learn_lift"):
                    ramp.brake(ctl.current.phase, ctl.current.gait_period / DT)
                    brake = ramp.stop_steps
                elif actor:
                    brake = actor.duration(ctl.current.phase, ctl.command, gyro, gravity)
            if i < case.drive:
                command = ramp.advance(request)
            elif i < case.drive + brake:
                command = ramp.advance(ZERO, steps=brake)
                if np.max(np.abs(command)) <= .001:
                    command = ZERO
            else:
                command = ZERO
            if ctl.state == "walk" and not np.any(command):
                release = (i, target.copy())
            if not np.array_equal(ctl.command, command):
                ctl.set_command(command)
        state, phase = ctl.state, ctl.current.phase
        raw = ctl.step(gyro, gravity, *pose.observed(q, dq))
        if ctl.state != state:
            failed = True
            break
        goal = raw
        if state == "walk":
            if kind in ("stock", "instant", "learn_stop"):
                goal = feet.walk(goal, phase, ctl.command, target, q, gravity, gyro)
            elif actor:
                goal = actor.apply(goal, phase, ctl.command, gyro, gravity)
        goal, upper = handoff.apply(state, target, goal)
        if release:
            age = i - release[0] + 1
            if age > robot.WALK_RELEASE_STEPS:
                release = None
            else:
                goal = robot.walk_release_targets(release[1], goal, age)
        if walk or kind == "stock":
            goal = pose.apply(state, target, goal, gyro=gyro, gravity=gravity)
            catches += int(bool(pose.recovery and pose.recovery[0] and pose.recovery_tick == 1))
        else:
            # Keep gesture input, crouch and limits. Bypass tip thresholds,
            # step selection, rocking classifier and hip/ankle feedback together.
            goal = pose.apply(state, target, goal)
            if actor:
                goal = actor.apply(goal, q, gyro, gravity)
        goal = np.clip(goal, e.ctrl_lo, e.ctrl_hi)
        rapid = smooth.update(goal, q, gyro, gravity, state=state,
                              run_stopping=False, elapsed=(i + warm + 1)*DT)
        target = robot.limit_targets(target, goal, walk_command=ctl.command, policy_state=state,
                                     reversals=None if release else rapid, upper_step=upper,
                                     body_step=handoff.body_step)
        pose.wrote(target, raw, DT)
        delivered = encoder(np.clip(target, e.ctrl_lo, e.ctrl_hi))
        for sub in range(e.n_substeps):
            if sub == e.delay_substeps:
                e.targets = delivered
                e._set_ctrl()
            e._physics_step()
        if e.delay_substeps == e.n_substeps:
            e.targets = delivered
            e._set_ctrl()
        contact, body, _, head = e._contacts(hands=True)
        if trial:
            trial.record(e, state, contact[:2])
        rot = e._base_rotation()
        if i >= 0:
            positions.append(d.qpos[e.act_qpos].copy())
            written.append(delivered)
            vel = rot.T @ d.qvel[:3]
            states.append((rot[2, 2], *d.qvel[3:6], *d.qpos[:2], -vel[1], vel[0],
                           np.mean(np.abs(d.qvel[e.act_qvel])), float(contact[:2].all()),
                           float(contact[:2].any()), *e.sole_heights(d)))
        if body or head or rot[2, 2] < .6 or not np.isfinite(d.qpos).all():
            failed = True
            break
    row = dict(**asdict(case), kind=kind, model=e.model_id, frames=len(states), fall=failed,
               catches=catches, brake=brake, peak_a=float(e.peak_a), delay=e.delay_substeps)
    if len(states) < 3:
        return dict(row, passed=False, settled=False, reached=False, utility=-30., jitter_cost=0.)
    a, q, u = map(np.array, (states, positions, written))
    tilt = np.degrees(np.arccos(np.clip(a[:, 0], -1, 1)))
    speed = np.linalg.norm(a[:, 6:8], axis=1)
    rates = np.linalg.norm(a[:, 1:4], axis=1)
    quiet = quiet_frames(a[:, 8], rates, speed) & (tilt < 8) & (a[:, 9] > 0)
    settled = len(a) == length and not failed and quiet[-100:].mean() >= .95
    budget = within_budget(e.peak_a)
    if walk:
        span = slice(15, case.drive)
        vx = float(a[span, 6].mean()) if len(a) > 15 else 0.
        yaw = float(a[span, 3].mean()) if len(a) > 15 else 0.
        # Both loss of contact and a rise of the lower sole above the stance sole.
        clearance = (np.abs(a[span, 11] - a[span, 12]) > .003) & (a[span, 9] == 0) & (a[span, 10] > 0)
        clear = float(clearance.mean()) if len(clearance) else 0.
        reached = len(a) >= case.drive and vx >= .65 * case.speed and abs(yaw - case.turn) < .20
        post = a[case.drive:, 4:6]
        drift = np.linalg.norm(post - post[0], axis=1).max() if len(post) else None
        row.update(vx=vx, yaw=yaw, clearance=clear, before_release=bool(failed and len(a) <= case.drive),
                   stop_drift=None if drift is None else float(drift))
        utility = (2 * min(clear, .55) - abs(vx - case.speed) * 7 - abs(yaw - case.turn)
                   - float(a[span, 7].std() if len(clearance) else 0.) - 6 * (drift if drift is not None else .25))
    else:
        if trial:
            result = trial.score(warm)
            reached = result["executed"]
            settled = settled and result["recovered"]
        else:
            # Neither withholding the head movement nor lowering both arms is a success.
            reached = (len(q) >= 143 and q[120:143, 17].mean() > math.radians(24)
                       and q[120:143, 11].mean() > math.radians(80)
                       and q[120:143, 14].mean() < math.radians(-38)
                       and np.max(np.abs(q[-30:, [11, 14, 17]] - q[:1, [11, 14, 17]])) < .22)
        utility = -.6 * float((1 - a[:, 9]).mean()) - .35 * float(rates.max())
    # Only observations available to the policy are used to choose actions.
    # True motion and contacts are reserved for rewards and independent metrics.
    moves = np.diff(u, axis=0)
    jitter = target_jitter(np, moves[1:], moves[:-1], DT)
    band = np.fft.rfftfreq(len(a), DT)
    spectrum = np.fft.rfft(a[:, 1:3], axis=0)
    rocking = float(np.sqrt(2 * np.sum(np.abs(spectrum[(band >= 3) & (band <= 8)])**2)) / len(a))
    joint = oscillation(q, ACT_JOINTS)
    cmd = oscillation(u, ACT_JOINTS, threshold_deg=2.)
    success = bool(settled and reached and budget)
    utility += (5 * success + 2 * settled + 2 * bool(reached) - 7 * failed - 3 * (not budget)
                + len(a) / length - .025 * float(tilt.max()) - .1 * float(tilt.mean()))
    return dict(row, passed=success, reached=bool(reached), settled=bool(settled), within_budget=bool(budget),
                tilt=float(tilt.max()), rocking=rocking, jitter_cost=float(jitter.mean()),
                tail_rate=float(np.linalg.norm(a[-50:, 1:3], axis=1).max()),
                joint_jitter=joint["failed"], command_jitter=cmd["failed"],
                joint_deg=joint["peak_deg"], command_deg=cmd["peak_deg"],
                delta2_deg=float(np.degrees(np.mean(np.diff(u, n=2, axis=0)**2)**.5)),
                utility=float(utility))


def cases(task, seed, n, refine=False):
    """Common random numbers within a generation, disjoint seeds across splits."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        floor = ("flat", "rough", "tiled")[(i + seed) % 3]
        if task == "walk":
            if refine and i % 2 == 0:
                floor = "rough"
            yield Case(seed + i, floor, task, drive=int(rng.integers(108, 159)),
                       speed=float(rng.choice([.14, .19, .23, .25])),
                       turn=float(rng.choice([-.30, -.15, 0., 0., .20, .30])),
                       grip=float(rng.choice([0., 1.4, 1.7])))
        else:
            if refine and (i + seed // 100) % 3 == 0:
                floor = "rocker"
            axis = (i // 2 + seed // 100) % 2
            push = float(rng.choice([-.28, -.21, .22, .30])) if i % 2 else 0.
            hz = float(rng.uniform(3.6, 5.) + 1.8 * axis) if i % 4 < 2 else 0.
            yield Case(seed + i, floor, "nod", push=push, hz=hz,
                       amplitude=float(rng.uniform(.9, 1.6)) if hz else 0., axis=axis)


def reward(row, weight, strict_hold=False):
    # The task score is per episode. Scale the mean 50 Hz term to an effective
    # 3 s horizon, independent of how long a policy survived. Falls lose separately.
    score = row["utility"] - weight * (150 * row["jitter_cost"] + 5 * row.get("joint_jitter", False)
                                       + 2 * row.get("command_jitter", False))
    if strict_hold:
        rate = row.get("tail_rate", 1.)
        score -= 4 * min(rate, 1.) + 2 * (rate >= .2)
        if row.get("task") == "walk":
            # During brake refinement the entire pre-release policy is fixed.
            # Penalize brief repeated strokes that an episode mean can hide.
            score -= weight * (15 * min(row.get("joint_deg", 0.), 2.) +
                               4 * min(row.get("command_deg", 0.), 4.))
    return score


def train(pool, task, out, seed, generations, population, batch, weight, resume=None):
    """Cross-entropy policy search. The base actor and observation normalization stay frozen."""
    rng = np.random.default_rng(seed)
    center = initial(task)
    if resume:
        with np.load(resume) as checkpoint:
            if str(checkpoint["task"]) != task or checkpoint["actor"] != bundle()[1]["walk"]["run"]:
                raise ValueError(f"Incompatible weights in {resume}")
            center = checkpoint["weights"].copy()
    scale = (np.tile([.23, .10, .18, .07, .13], 3) if task == "stand" else
             np.r_[np.tile([.023, .033, .033, .021, .021, .06, .12, .12, .10], 3), np.full(9, .18)])
    if resume and task == "walk":
        scale[:27] = 0.
    sigma = scale.copy()
    run = out / (task + ("_smooth" if weight else "_plain"))
    run.mkdir(parents=True)
    config = {"task": task, "generations": generations, "population": population, "batch": batch,
              "seed": seed, "jitter_weight": weight, "actor": str(bundle()[1]["walk"]["run"]),
              "scene": world("flat", False)[0].model_id, "resume": str(resume) if resume else None}
    (run / "training_args.json").write_text(json.dumps(config, indent=2))
    records = []
    with (run / "train.jsonl").open("x") as log:
        for iteration in range(generations):
            eps = rng.standard_normal((population // 2, len(center)))
            candidates = center + np.vstack((eps, -eps)) * sigma
            trials = list(cases(task, seed + 100 * iteration, batch, refine=bool(resume)))
            jobs = [(c, "train", w) for w in candidates for c in trials]
            rows = list(pool.map(simulate, jobs))
            returns = [reward(r, weight, strict_hold=bool(resume)) for r in rows]
            scores = np.array(returns).reshape(population, batch).mean(axis=1)
            winners = candidates[np.argsort(-scores)[:max(2, population // 4)]]
            center = .25 * center + .75 * winners.mean(axis=0)
            sigma = np.maximum(.25 * scale, .75 * sigma + .25 * winners.std(axis=0))
            if resume and task == "walk":
                center[:27], sigma[:27] = candidates[0, :27], 0.
            np.savez(run / f"step_{iteration+1:02}.npz", weights=center, sigma=sigma, scores=scores,
                     candidates=candidates, seed=seed, jitter_weight=weight, task=task, actor=bundle()[1]["walk"]["run"])
            for i, row in enumerate(rows):
                print(json.dumps(dict(row, iteration=iteration, member=i // batch, reward=returns[i])), file=log)
            log.flush()
            records.append(center.copy())
            print(run.name, iteration+1, "mean/best", round(scores.mean(), 3), round(scores.max(), 3),
                  "passes", sum(r["passed"] for r in rows), "/", len(rows), flush=True)
    # Select a checkpoint on development episodes, never on the final evaluation set.
    checkpoints = sorted({generations // 3, 2 * generations // 3, generations - 1})
    dev = list(cases(task, seed + 10000, 18, refine=bool(resume)))
    rows = list(pool.map(simulate, [(c, f"step_{i+1:02}", records[i]) for i in checkpoints for c in dev]))
    returns = [reward(r, weight, strict_hold=bool(resume)) for r in rows]
    scores = np.array(returns).reshape(len(checkpoints), len(dev)).mean(axis=1)
    best = checkpoints[int(scores.argmax())] + 1
    (run / "development.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "selection.json").write_text(json.dumps({"selected": best, "candidates": [i+1 for i in checkpoints],
                                                      "scores": scores.tolist()}, indent=2))
    print(run.name, "selected", best, scores, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", choices=("stand", "walk"), nargs="+", default=["stand", "walk"])
    parser.add_argument("--seed", type=int, default=416000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--weights", type=float, nargs="+", default=[-JITTER_WEIGHT, 0.])
    adapt = parser.add_mutually_exclusive_group()
    adapt.add_argument("--adapt-rocker", type=Path, help="Fine-tune a Stand checkpoint with curved soles and a quiet hold")
    adapt.add_argument("--refine-stop", type=Path, help="Train only the release head of a Walk checkpoint on more rough trials")
    args = parser.parse_args()
    if args.adapt_rocker and args.tasks != ["stand"]:
        parser.error("--adapt-rocker requires --tasks stand")
    if args.refine_stop and args.tasks != ["walk"]:
        parser.error("--refine-stop requires --tasks walk")
    if any(w < 0 or not math.isfinite(w) for w in args.weights) or len(set(map(bool, args.weights))) != len(args.weights):
        parser.error("Use at most one positive jitter weight and one zero per experiment folder")
    if args.population < 4 or args.population % 2 or not (1 <= args.batch <= 99 and 3 <= args.generations <= 100):
        parser.error("Use an even population >=4, batch 1..99 and 3..100 generations")
    with ProcessPoolExecutor(args.workers) as pool:
        for weight in args.weights:
            for task in args.tasks:
                train(pool, task, args.out, args.seed, args.generations, args.population, args.batch, weight,
                      args.adapt_rocker or args.refine_stop)


if __name__ == "__main__":
    main()

