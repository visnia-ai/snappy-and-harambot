"""Evaluate the Studio combined controller under measured delays, with no reset during a trial.

python scripts/eval_stability.py --output runs/stability.jsonl --workers 6
The full suite has 2,340 trials including 600 Stand balance trials.
Use --tasks stand_push stand_arms stand_swing stand_head stand_combined for these alone.
Use --tasks rise for independent seated starts when the sit phase fails.
Use --tasks posture rise --posture-amps 20 for a simulated 20 A supply budget.
The optional manifest maps roles to run directories relative to its own directory.
A push applies a 100 ms chest force with impulse per kg in m/s. Stand tests can include multiple pushes.
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.env import ACT_JOINTS, ROLL_TASKS, MicoWalkEnv, robot_like, task_config
from mico.football import place_ball
from mico.rollerblade import RollerbladeEnv, skating_config
from mico.rollerblade_policy import RollerbladeController
from mico.skills import SkillController, load_policy
from mico.stability import ContactMonitor, effort, motor_demand, oscillation, settled, within_budget
from mico.stand_balance import STAND, StandTrial, stand_seconds
from mico.terrain import BLOCK_GROUP, LABELS

BODY = ("somersault", "reverse_somersault", "posture", "pushup", "knuckle_walk",
        "chest_beat", "dance", "kick", "walk", "run", "wave", "salute", "getup")
SKATE = ("glide", "fast_left", "fast_right", "left_leg", "right_leg")
DELAYS = (8, 10, 12, 14, 16)
SCENARIOS = BODY + SKATE + ("avoid",) + tuple(STAND)
SEEDS = 6


class Instrumented:
    collision_s = None
    block_ids = None

    def _physics_step(self):
        joint = self.act_qvel
        before = self.data.qvel[joint]
        super()._physics_step()
        if self.block_ids is not None and self.collision_s is None:
            # A kicked ball can hit a block. Only count direct contact with the robot.
            contacts = self.data.contact.geom
            if not self.block_ids.isdisjoint(contacts.ravel()) and any(
                    self.model.body_rootid[self.model.geom_bodyid[b if a in self.block_ids else a]] == self.torso_id
                    for a, b in contacts if a in self.block_ids or b in self.block_ids):
                self.collision_s = float(self.data.time)
        self.before[self.sample] = before
        self.request[self.sample] = self.data.ctrl[self.act_ids]
        self.torque[self.sample] = self.data.qfrc_actuator[joint]
        self.velocity[self.sample] = .5 * (before + self.data.qvel[joint])
        self.sample += 1


class BodyTrial(Instrumented, MicoWalkEnv):
    pass


class SkateTrial(Instrumented, RollerbladeEnv):
    pass


@lru_cache(maxsize=32)
def policy(path):
    torch.set_num_threads(1)
    actor = load_policy(Path(path))
    # Inference needs the statistics only. Don't cache another physics world per actor.
    actor.norm.venv = None
    return actor


def schedule(task, sign, duration, run_speed=.55, slowdown=0., dt=.02):
    """Time in seconds from trigger, event, arguments. Every motion includes its stop."""
    if task in STAND:
        return [], stand_seconds(task)
    if task in ("walk", "run", "avoid"):
        cmd = [run_speed if task == "run" else .2, 0., .3 * sign if task == "walk" else 0.]
        events = [(0, "set_command", cmd)]
        steps = round(slowdown/dt) if task == "run" else 0
        if steps:
            ramp = np.linspace(cmd, [.32, 0., 0.], steps+1)[1:]
            events.extend((duration+i*dt, "set_command", v.tolist()) for i,v in enumerate(ramp))
        events.append((duration+steps*dt, "set_command", [0., 0., 0.]))
        return events, duration + 7
    if task == "posture":
        return [(0, "sit", None), (7, "stand", None)], 15
    if task == "rise":
        return [(0, "stand", None)], 8
    if task == "knuckle_walk":
        return [(0, "fours", None), (3, "set_command", [.12, 0., 0.]),
                (7, "set_command", [0., 0., 0.]), (9, "stand", None)], 18
    if task == "dance":
        return [(0, "dance", None), (6, "stand", None)], 16
    if task == "getup":
        return [], 14
    return [(0, task, None)], 22 if task == "pushup" else 13


def skating(task):
    if task == "glide":
        return [(0, [.18, 0, 0]), (5, [.18, 0, .35]), (9, [.18, 0, -.35]), (13, [0, 0, 0])]
    if task.endswith("leg"):
        return [(0, [.14, 0, 0]), (4, [.14, 1 if task == "left_leg" else -1, 0]),
                (12, [.14, 0, 0]), (15, [0, 0, 0])]
    return [(0, [.35, 0, 0]), (9, [.30, 0, .25 if task == "fast_left" else -.25]), (16, [0, 0, 0])]


@lru_cache(maxsize=1)
def pristine(skate, terrain, locomotion, fallen, seated=False, stand_balance_direct=()):
    """Cache only unstarted worlds. Each trial copies its own model, references and data."""
    if skate:
        cfg = skating_config(randomize=False, obs_noise=0., push_velocity=0., episode_seconds=90.,
                             action_delay=robot_like()["action_delay"])
        env = SkateTrial(cfg)
        env.fixed_command = np.zeros(3)
    else:
        start = "fallen" if fallen else "sit" if seated else "walk_ready"
        cfg = task_config("walk", terrain=terrain, terrain_random_starts=terrain == "rough",
                          terrain_extent=22. if locomotion else 3.,
                          randomize=False, init_joint_noise=0., init_base_velocity=0.,
                          init_base_angvel=0., obs_noise=0., push_velocity=0., episode_seconds=100.,
                          init_states=((start, 1.),), stand_balance_direct=stand_balance_direct, **robot_like())
        env = BodyTrial(config=cfg)
    return env


def posture_limiter(amps):
    """Use the same margin as BodyControl. Never change the Pi or another trial."""
    from mico.hardware_control import robot

    if not np.isfinite(amps) or amps <= 0:
        raise ValueError("A posture supply budget must be positive and finite")
    return robot.sit_current_limiter(amps)


def trial(paths, task, terrain, delay, seed, push=0., duration=10, run_speed=.55,
          slowdown=0., avoid=True, posture_amps=None, stand_balance_direct=(), *, recorder=None):
    """A fresh environment per trial, with the same initial conditions across candidates."""
    skate = task in SKATE
    env = copy.deepcopy(pristine(skate, terrain, task in ("walk", "run"), task == "getup", task == "rise",
                                 tuple(stand_balance_direct)))
    cfg = env.cfg
    obs, _ = env.reset(seed=seed)
    if posture_amps is not None:
        if task not in ("posture", "rise"):
            raise ValueError("A posture supply budget only applies to posture and rise")
        env.body_control.limiter = posture_limiter(posture_amps)
    elif task in ("posture", "rise"):
        from mico.hardware_control import robot

        posture_amps = robot.SIT_CURRENT_LIMIT
    if terrain == "obstacles":
        env.block_ids = set(np.flatnonzero(env.model.geom_group == BLOCK_GROUP))
        assert env.block_ids
    if task == "avoid":
        origin = env.data.qpos[:2].copy()
        approach = -env._base_rotation()[:2, 1]
        approach = approach / np.linalg.norm(approach)
    env.delay_substeps = round(delay * .001 / env.model.opt.timestep)
    assert np.isclose(env.delay_substeps * env.model.opt.timestep * 1000, delay)
    dt = env.dt
    start = 0 if task == "getup" else round(1.5 / dt)
    stand = StandTrial(task, env, push) if task in STAND else None
    if skate:
        ctl = RollerbladeController(*(policy(paths["rollerblade_"+k]) for k in ("normal","arc","fast","brake")))
        script = {round(t/dt): v for t, v in skating(task)}
        length = max(script) + round(7/dt)
    else:
        needed = {"walk","getup",task}
        if task == "rise":
            needed.add("posture")
        if task == "getup":
            needed.add("recovery")
        if task in ("pushup","knuckle_walk"):
            needed.update(("knuckle_walk","recovery"))
        ctl = SkillController(env, {k: policy(paths[k]) for k in needed if k in paths})
        if not avoid:
            ctl.avoidance = None
        if task == "getup":
            ctl._enter("getup")
        elif task == "rise":
            ctl._enter("sitting")
        events, seconds = schedule(task, 1 if seed % 2 else -1, duration, run_speed, slowdown, dt)
        script = {round(t/dt): (op, v) for t, op, v in events}
        length = round(seconds/dt)
    q, targets, speeds, states = [], [], [], []
    tilt_rates = []
    env.sample = 0
    env.torque = np.empty(((length+start)*env.n_substeps, len(ACT_JOINTS)))
    env.velocity = np.empty_like(env.torque)
    env.before = np.empty_like(env.torque)
    env.request = np.empty_like(env.torque)
    assert env.servo == "bam" and len(env.bam_act) == len(ACT_JOINTS)
    forward, ball, hit = [], None, False
    fall, turn = None, 0.
    monitor = ContactMonitor(dt)
    push_at = round((duration - .15 if task in ("walk","run") else 5. if task == "avoid" else 1.2) / dt)
    release, travel = None, 0.
    for i in range(-start, length):
        if task in ("walk","run","avoid") and i == round(duration/dt):
            release = env.data.qpos[:2].copy()
        if i in script:
            if skate:
                env.fixed_command = env.command = np.array(script[i], float)
            else:
                op, v = script[i]
                if op == "kick":
                    ball = place_ball(env)
                    heading = -env._base_rotation()[:, 1].copy()
                    heading[2] = 0
                    heading /= np.linalg.norm(heading)
                getattr(ctl, op)(*(() if v is None else (v,)))
        if stand:
            stand.drive(env, i)
        elif push and i == push_at:
            env.push(push * env._base_rotation()[:2, 0])
        if skate:
            action = ctl.act(obs, env)
            obs, _, failed, _, _ = env.step(action)
            state = "skate"
            if failed:
                fall = "wheel support lost"
        else:
            state = ctl.state
            if recorder is not None:
                recorder(ctl, i)
            ctl.step()
            if ball and not hit:
                for contact in env.data.contact:
                    if ball[0] in (contact.geom1, contact.geom2):
                        other = contact.geom2 if contact.geom1 == ball[0] else contact.geom1
                        if env.model.geom(other).name == "right_foot_collision":
                            hit = True
            if state in ROLL_TASKS:
                turn = float(env.rotation * (1 if state == "somersault" else -1))
            feet, body, _, head = env._contacts()
            if stand:
                stand.record(env, ctl.state, feet)
            fall = monitor.update(state, ctl.state, body, head)
        states.append(state)
        if release is not None:
            travel = max(travel, float(np.linalg.norm(env.data.qpos[:2] - release)))
        q.append(env.data.qpos[env.act_qpos].copy())
        targets.append(env.targets.copy())
        v = env.data.qvel
        if stand and i >= 0:
            tilt_rates.append(float(np.linalg.norm(v[3:5])))
        if i >= round(2/dt) and i < round(duration/dt):
            forward.append(float(-v[:2] @ env._base_rotation()[:2, 1]))
        speeds.append((np.abs(v[env.act_qvel]).mean(), np.linalg.norm(v[3:6]), np.linalg.norm(v[:2])))
        if fall:
            break
    if not skate and task in ROLL_TASKS and not fall and states[-1] in ROLL_TASKS:
        fall = "failed landing"
    expected = "stand" if stand else {
        "posture":"sitting", "rise":"standing_up", "knuckle_walk":"fours", "avoid":"walk"}.get(task,task)
    completed = not fall and (skate or (expected in states and states[-1] == "stand"
                 and env._base_rotation()[2, 2] > .93 and env.data.qpos[2] > .15))
    if task in ROLL_TASKS:
        completed &= turn >= cfg.somersault_turn
    progress = float(np.mean(forward)) if forward else 0.
    if task in ("walk", "run"):
        completed &= progress >= .65 * (run_speed if task == "run" else .2)
    if task == "avoid":
        # Clear the far edge of the first block along the original approach direction.
        progress = float((env.data.qpos[:2] - origin) @ approach)
        completed &= progress >= 1.85
    completed &= env.collision_s is None
    balance = stand.score(start) if stand else None
    if stand:
        completed &= balance["executed"] and balance["recovered"]
        balance["direct_pitch_roll"] = list(stand_balance_direct or (0., 0.))
        balance["tilt_rate_rms_rad_s"] = float(np.sqrt(np.mean(np.square(tilt_rates)))) if tilt_rates else None
        balance["tilt_rate_peak_rad_s"] = max(tilt_rates, default=None)
    if skate:
        completed &= progress > (.17 if task.startswith("fast") else .06)
    if ball:
        progress = float((env.data.qpos[ball[1]:ball[1]+3]-ball[2]) @ heading)
        completed &= hit and progress > .1
    quiet = not fall and settled(*np.array(speeds).T, dt)
    energy = effort(env.torque[:env.sample], env.velocity[:env.sample], env.model.opt.timestep)
    demand = motor_demand(env.request[:env.sample], env.before[:env.sample],
                          env.model.opt.timestep, env.cfg.supply_voltage)
    current_ok = within_budget(demand["peak_a"], posture_amps)
    motion = oscillation(q, ACT_JOINTS, dt)
    command = oscillation(targets, ACT_JOINTS, dt, threshold_deg=2.)
    for report in (motion,command):
        if report["start_s"] is not None:
            report["state"] = states[round(report["start_s"]/dt)]
            report["start_s"] = round(report["start_s"]-start*dt, 3)
    env.close()
    return dict(task=task, terrain=terrain, delay_ms=delay, seed=seed, push=push,
                duration=stand_seconds(task) if stand else duration,
                **({"balance": balance} if stand else {}),
                run_speed=run_speed if task == "run" else None, slowdown=slowdown if task == "run" else 0.,
                stop_m=travel if release is not None else None,
                fall=fall, elapsed=round((len(states)-start)*dt, 3), completed=bool(completed),
                rotation=turn, quiet=quiet, motion=motion, command=command, effort=energy, progress=progress,
                demand=demand, collision_s=env.collision_s, posture_amps=posture_amps,
                steering_steps=getattr(getattr(ctl, "avoidance", None), "interventions", 0),
                states=[] if skate else ctl.log,
                current_ok=current_ok, limited_steps=env.current_policy.count if env.current_policy is not None else 0,
                passed=bool(completed and quiet and current_ok and not motion["failed"] and not command["failed"]))


def evaluate(args):
    return trial(*args)


# The tiled floor (2026-12-14) is opt-in (--terrains tiled), so earlier suites stay comparable.
DEFAULT_TERRAINS = tuple(t for t in LABELS if t != "tiled")


def scenarios(tasks=SCENARIOS, terrains=DEFAULT_TERRAINS, delays=DELAYS, seeds=SEEDS, offset=14200, push=.10):
    for task in tasks:
        for terrain in terrains:
            if task in SKATE and terrain != "flat" or task == "avoid" and terrain != "obstacles":
                continue
            for n in range(seeds):
                for ms in delays:
                    j = DELAYS.index(ms)
                    impulse = 0. if n % 2 == 0 else push * (1 if (n//2+j) % 2 else -1)
                    if task == "stand_push":
                        impulse = push  # Each start includes all four directions.
                    yield task, terrain, ms, offset+len(DELAYS)*n+j, impulse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"runs/studio_policies.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=SCENARIOS + ("rise",), default=SCENARIOS)
    parser.add_argument("--delays", type=int, nargs="+", choices=DELAYS, default=DELAYS)
    parser.add_argument("--terrains", nargs="+", default=DEFAULT_TERRAINS, choices=tuple(LABELS))
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--posture-amps", type=float,
                        help="Sit/Rise supply budget before the controller margin. Reject trials whose simulated "
                             "peak exceeds this budget, including between commands")
    parser.add_argument("--stand-balance-direct", type=float, nargs=2, metavar=("PITCH", "ROLL"), default=(),
                        help="Fractions of Stand IMU corrections that bypass smoothing, each between 0 and 1.")
    parser.add_argument("--no-avoid", action="store_true", help="Disable the simulated steering aid for comparison")
    parser.add_argument("--offset", type=int, default=14200)
    parser.add_argument("--push", type=float, default=.10,
                        help="Impulse in m/s. All four directions for stand_push, alternate starts otherwise")
    parser.add_argument("--duration", type=float, default=10.)
    parser.add_argument("--run-speed", type=float, default=.55, help="m/s. Studio's G key uses 0.45")
    parser.add_argument("--slowdown", type=float, default=0.,
                        help="Simulation experiment only. Ramp to 0.32 m/s over this many seconds on Run release")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not np.isfinite(args.push) or args.push < 0:
        parser.error("--push requires a nonnegative finite speed")
    if args.stand_balance_direct:
        if set(args.tasks) - set(STAND):
            parser.error("--stand-balance-direct applies to Stand trials only")
        if not all(0 <= v <= 1 for v in args.stand_balance_direct):
            parser.error("--stand-balance-direct expects fractions between 0 and 1")
    if args.posture_amps is not None:
        if set(args.tasks) - {"posture", "rise"}:
            parser.error("--posture-amps requires --tasks posture and/or rise")
        if not np.isfinite(args.posture_amps) or args.posture_amps <= 0:
            parser.error("--posture-amps requires a positive finite budget")
    if args.duration <= 2 or args.duration > 75 or args.seeds < 1:
        parser.error("Use a duration over 2 and up to 75 seconds and at least one seed")
    if not .32 <= args.run_speed <= .65 or not 0 <= args.slowdown <= 1:
        parser.error("Expected Run speed 0.32–0.65 m/s and slowdown 0–1 seconds")
    if any(len(x) != len(set(x)) for x in (args.delays, args.tasks, args.terrains)):
        parser.error("Duplicate conditions would double-count trials")
    paths = {k:str((args.manifest.parent/v).resolve()) for k,v in json.loads(args.manifest.read_text()).items()}
    jobs = [(paths, task, floor, ms, seed, impulse, max(args.duration, 14.) if task == "avoid" else args.duration,
             args.run_speed, args.slowdown, not args.no_avoid, args.posture_amps, tuple(args.stand_balance_direct))
            for task, floor, ms, seed, impulse in scenarios(args.tasks, args.terrains, args.delays,
                                                          args.seeds, args.offset, args.push)]
    if not jobs:
        parser.error("No applicable trials")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("x") as out:
        for row in pool.map(evaluate, jobs):
            print(json.dumps(row), file=out, flush=True)
            print(row["task"], row["delay_ms"], row["passed"], row["fall"], row["motion"]["peak_deg"], flush=True)


if __name__ == "__main__":
    main()
