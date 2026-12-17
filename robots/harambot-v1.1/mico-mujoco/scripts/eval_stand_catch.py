"""Single full-strength chest shoves, with steps and temporary hand support allowed.

Run from mico-mujoco. Example:
python scripts/eval_stand_catch.py --seeds 5 --terrains flat rough --output runs/catches.jsonl
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mico.env import MicoWalkEnv, heading_yaw, robot_like, task_config
from mico.skills import SkillController
from mico.stability import quiet_frames, within_budget
from scripts.eval_stability import DELAYS, policy


class CatchWorld(MicoWalkEnv):
    """Observe ground contacts at the physics rate, including between commands."""

    def _physics_step(self):
        super()._physics_step()
        for a, b in self.data.contact.geom:
            if a in self.floor_ids or b in self.floor_ids:
                self.support.add(int(self._geom_kind[b if a in self.floor_ids else a]))


@lru_cache(maxsize=1)
def world(terrain):
    cfg = task_config("walk", terrain=terrain, terrain_random_starts=terrain == "rough",
                      terrain_extent=3., randomize=False, init_joint_noise=0., init_base_velocity=0.,
                      init_base_angvel=0., obs_noise=0., push_velocity=0., episode_seconds=30., **robot_like())
    return CatchWorld(config=cfg), cfg


def trial(paths, terrain, seed, delay, direction, strength=1.5, *, baseline=False):
    env, cfg = world(terrain)
    env.set_config(cfg)
    env.reset(seed=seed)
    env.delay_substeps = round(delay * .001 / env.model.opt.timestep)
    env.support = set()
    ctl = SkillController(env, {task: policy(paths[task]) for task in ("walk", "getup")})
    if baseline:
        env.body_control.stand_catch = None
    d, dt = env.data, env.dt

    def steady():
        feet, _, _, _ = env._contacts()
        v = d.qvel
        return (ctl.state == "stand" and feet.all() and d.qpos[2] > .15
                and env._base_rotation()[2, 2] > math.cos(math.radians(8))
                and quiet_frames(np.mean(abs(v[env.act_qvel])), np.linalg.norm(v[3:6]), np.linalg.norm(v[:2])))

    ready = 0
    for _ in range(round(1.5 / dt)):
        ctl.step()
        ready = ready + 1 if steady() else 0
    started = ready >= round(.4 / dt)
    origin = d.qpos[:2].copy()
    env.support.clear()
    heading = heading_yaw(env._base_rotation()) + math.radians(direction)
    ctl.push(strength * np.array([math.cos(heading), math.sin(heading)]))
    peak, held, bearing, fall = 0., 0, None, None
    contacts = set()
    for tick in range(round(5 / dt)):
        ctl.step()
        contacts.update(env.support)
        catch = env.body_control.stand_catch
        active = catch is not None and catch.bearing is not None
        if active:
            bearing = catch.bearing
        peak = max(peak, math.degrees(math.acos(np.clip(env._base_rotation()[2, 2], -1, 1))))
        if 3 in env.support or ctl.state != "stand":
            fall = "head or torso contact" if 3 in env.support else ctl.state
            break
        held = held + 1 if not active and steady() and env.support <= {1, 2} else 0
        if held >= round(2 / dt):
            break
        env.support.clear()
    settled = held >= round(2 / dt)
    return dict(terrain=terrain, seed=seed, delay_ms=delay, direction_deg=direction, push_mps=strength,
                hand_support=bool(contacts & {5, 6}), leg_contact=4 in contacts,
                started_stable=started, bearing_deg=bearing, fall=fall, peak_tilt_deg=round(peak, 2),
                displacement_m=round(float(np.linalg.norm(d.qpos[:2] - origin)), 4),
                recovered_s=round((tick + 1 - held) * dt, 3) if settled else None,
                peak_a=env.peak_a, current_ok=within_budget(env.peak_a),
                passed=bool(started and not fall and settled and within_budget(env.peak_a)))


def evaluate(job):
    return trial(*job[:-1], baseline=job[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrains", nargs="+", choices=("flat", "rough", "soft", "obstacles"), default=["flat"])
    parser.add_argument("--push", type=float, default=1.5)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--random", action="store_true", help="Sample uniform bearings instead of equally spaced ones")
    parser.add_argument("--baseline", action="store_true", help="Only the original Stand brace and step")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seeds, args.workers, args.directions) < 1 or args.offset < 0 or not 0 < args.push < math.inf:
        parser.error("Use positive counts and push strength, and a nonnegative seed offset")
    manifest = ROOT / "runs/studio_policies.json"
    paths = {task: str(manifest.parent / path) for task, path in json.loads(manifest.read_text()).items()}
    jobs = []
    for terrain in args.terrains:
        for i in range(args.seeds):
            seed = args.offset + i
            angles = (np.random.default_rng(seed).uniform(0, 360, args.directions) if args.random
                      else np.arange(args.directions) * (360 / args.directions))
            for angle in angles:
                jobs.append((paths, terrain, seed, DELAYS[i % len(DELAYS)], float(angle), args.push, args.baseline))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as out, ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(evaluate, jobs):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
