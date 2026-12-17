"""Replay a shove during forward Walk without resetting before the stop.

The default sweep matches forward W at four stride phases, five delays and eight
bearings. Use --stages start walk release to test the transitions as well.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.env import heading_yaw
from mico.skills import SkillController
from mico.stability import quiet_frames, within_budget
from scripts.eval_stand_catch import DELAYS, policy, world


def scenarios(terrains, stages, seeds, offset, directions, random, pushes):
    for terrain in terrains:
        for stage in stages:
            for i in range(seeds):
                seed = offset + i
                angles = (np.random.default_rng(seed).uniform(-180., 180., directions) if random
                          else np.arange(directions) * (360 / directions))
                phases = (0, 6, 12, 19)
                for push in pushes:
                    # A zero-strength trial is shared by all bearings at this start.
                    for angle in angles if push else (0.,):
                        yield terrain, stage, seed, DELAYS[i % len(DELAYS)], phases[i % 4], float(angle), push


def trial(paths, job, speed):
    terrain, stage, seed, delay, phase, angle, push = job
    env, cfg = world(terrain)
    env.set_config(cfg)
    env.reset(seed=seed)
    env.delay_substeps = round(delay * .001 / env.model.opt.timestep)
    env.support = set()
    ctl = SkillController(env, {task: policy(paths[task]) for task in ("walk", "getup")})
    d, dt = env.data, env.dt
    start = round(1.5 / dt)
    cruise = start + round(2.5 / dt) + phase
    hit = start + 4 + phase // 2 if stage == "start" else cruise
    release = cruise if stage == "release" else hit + round(3 / dt)
    end = release + round(5 / dt)
    velocities, projected = [], []
    contact, hand, catch, fall, failed_at = False, False, None, None, None
    settled, peak, drift = 0, 0., 0.
    before_yaw = None
    for tick in range(end):
        if tick == start:
            ctl.set_command([speed, 0., 0.])
        if tick == hit:
            before_yaw = heading_yaw(env._base_rotation())
            yaw = before_yaw + math.radians(angle)
            if push:
                ctl.push(push * np.array([math.cos(yaw), math.sin(yaw)]))
        if tick == release:
            ctl.set_command([0., 0., 0.])
            origin = d.qpos[:2].copy()
        env.support.clear()
        ctl.step()
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            raise RuntimeError(f"Nonfinite simulation in {job}")
        v = d.qvel
        up = env._base_rotation()[2, 2]
        if tick >= hit:
            peak = max(peak, math.degrees(math.acos(np.clip(up, -1., 1.))))
            hand |= bool(env.support & {5, 6})
            if catch is None and env.body_control.walk_recovery.active:
                catch = round((tick - hit) * dt, 3)
        if 3 in env.support or ctl.state == "getup":
            contact = 3 in env.support
            fall = "before" if tick < hit else "walk" if tick < release else "stop"
            failed_at = round((tick + 1 - hit) * dt, 3)
            break
        if hit <= tick < release:
            if ctl.state != "walk":
                raise RuntimeError(f"Unexpected {ctl.state} before release")
            yaw = heading_yaw(env._base_rotation())
            velocities.append(float(v[:2] @ [math.cos(yaw), math.sin(yaw)]))
            projected.append(float(v[:2] @ [math.cos(before_yaw), math.sin(before_yaw)]))
        if tick >= release:
            drift = max(drift, float(np.linalg.norm(d.qpos[:2] - origin)))
            quiet = (ctl.state == "stand" and up >= math.cos(math.radians(8))
                     and env._contacts()[0].all() and env.support <= {1, 2} and d.qpos[2] > .15
                     and quiet_frames(np.mean(abs(v[env.act_qvel])), np.linalg.norm(v[3:6]), np.linalg.norm(v[:2])))
            settled = settled + 1 if quiet else 0
    window = round(2 / dt)
    moving = stage != "release" and len(velocities) == release - hit
    forward = float(np.mean(velocities[-window:])) if moving else None
    line = float(np.mean(projected[-window:])) if moving else None
    tracked = bool(moving and forward >= .65 * speed)
    stopped = settled >= window and fall is None
    return dict(terrain=terrain, stage=stage, seed=seed, delay=delay, phase_tick=phase, angle=angle,
                strength=push, command=speed, pushed=push > 0 and before_yaw is not None, fall=fall,
                fall_time=failed_at, body_contact=contact, hand=hand, response=catch, peak_tilt_deg=peak,
                walk_ok=moving, tracked=tracked, speed=forward, projected=line, stopped=stopped,
                turn_deg=abs(math.degrees(math.remainder(yaw - before_yaw, math.tau))) if moving else None,
                settle_s=round((end - release - settled) * dt, 3) if stopped else None,
                stop_travel_m=drift if tick >= release else None, states=ctl.log,
                peak_a=env.peak_a, current_ok=within_budget(env.peak_a),
                passed=bool((stage == "release" or tracked) and stopped and within_budget(env.peak_a)))


def evaluate(args):
    return trial(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrains", nargs="+", choices=("flat", "rough", "soft", "obstacles"), default=["flat", "rough"])
    parser.add_argument("--stages", nargs="+", choices=("start", "walk", "release"), default=["walk"])
    parser.add_argument("--pushes", nargs="+", type=float, default=[0., .1, .25, 1.5])
    parser.add_argument("--speed", type=float, default=.22)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--offset", type=int, default=82940)
    parser.add_argument("--random", action="store_true", help="Sample uniform bearings")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not .001 < args.speed <= .25 or any(not 0 <= f < math.inf for f in args.pushes):
        parser.error("Use a positive forward Walk speed up to .25 and finite nonnegative push strengths")
    if min(args.seeds, args.workers, args.directions) < 1 or args.offset < 0:
        parser.error("Counts must be positive and the seed offset nonnegative")
    manifest = ROOT / "runs/studio_policies.json"
    paths = {task: str(manifest.parent / path) for task, path in json.loads(manifest.read_text()).items()}
    jobs = scenarios(args.terrains, args.stages, args.seeds, args.offset, args.directions, args.random, args.pushes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as out, ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(evaluate, ((paths, job, args.speed) for job in jobs)):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
