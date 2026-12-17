"""Search the somersault reference's waypoints again (scripts/somersault_reference.py WAYPOINTS) after the robot changed.

    uv run python scripts/somersault_search.py                  # ~30 min on 6 processes; prints the new WAYPOINTS

Cross-entropy search over every waypoint's joint angles (left-side signs, within the joint limits) and timings,
started from the current WAYPOINTS; each candidate is played open-loop through the BAM servos
(somersault_reference.play) on the nominal robot and ROBOTS - 1 randomised ones and scored by the forward turn and
by how it lands: crouched, both feet flat on the floor, nothing else down but the hands, the torso upright and the
centre of mass over the feet, so the rise can start. The best is then played on VALIDATE unseen randomised robots.
Paste the printed WAYPOINTS into somersault_reference.py, check them with its --randomize, then --save.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

JOINTS = ("hip", "knee", "ankle", "shoulder", "elbow", "neck")  # sym() keywords
SIDE_JOINT = {"hip": "left_hip_pitch", "knee": "left_knee", "ankle": "left_ankle", "shoulder": "left_shoulder_pitch",
              "elbow": "left_elbow", "neck": "neck_pitch"}
ROBOTS, VALIDATE = 8, 20
MOVE_MIN, MAX_S = 0.05, 1.5  # s: shortest move, longest move or hold

_envs = None  # per worker process: the robots each candidate is played on


def _init_worker(robots: int, first_seed: int):
    global _envs
    from mico.env import MicoWalkEnv, task_config

    _envs = []
    for k in range(robots):
        e = MicoWalkEnv(config=task_config("walk", randomize=k > 0, push_velocity=0.0, episode_seconds=1e9))
        _envs.append((e, first_seed + k))


def to_waypoints(x: np.ndarray, base: list) -> list:
    """Parameter vector -> WAYPOINTS (the first one, walk_ready, stays as it is)."""
    import somersault_reference as sr

    out, k = [base[0]], 0
    for name, _, _, _ in base[1:]:
        angles = dict(zip(JOINTS, (round(float(v), 2) for v in x[k : k + 6])))
        move, hold = (round(float(v), 2) for v in x[k + 6 : k + 8])
        out.append((name, sr.sym(**angles), move, hold))
        k += 8
    return out


def score_robot(env, seed: int) -> tuple[float, bool]:
    """Turn (up to once round) and landing of one open-loop playback; and whether it landed (somersault_reference)."""
    import mujoco

    import somersault_reference as sr

    env.reset(seed=seed)
    _, turned = sr.play(env)
    m, d = env.model, env.data
    goal = env.cfg.somersault_turn
    s = 3.0 * min(turned[-1], goal) / goal
    touching = {m.geom(c.geom1 if c.geom2 == env.floor_id else c.geom2).name for c in d.contact[: d.ncon]
                if env.floor_id in (c.geom1, c.geom2)}
    feet = {"left_foot_collision", "right_foot_collision"}
    others = touching - feet - {"left_hand_collision", "right_hand_collision"}
    up = env._base_rotation()[2, 2]
    soles = d.geom_xmat[env.foot_geoms].reshape(2, 3, 3)[:, 2, 2]  # z of the soles' up axes: 1 flat
    mujoco.mj_comPos(m, d)
    com = d.subtree_com[env.torso_id][:2]
    off = float(np.linalg.norm(com - d.geom_xpos[env.foot_geoms][:, :2].mean(axis=0)))
    s += up + 0.5 * len(feet & touching) + 0.5 * float(soles.clip(0, 1).sum()) - 0.5 * len(others) - 10.0 * off
    landed = sr.landed(env, turned) and off < 0.03
    return s + 2.0 * landed, landed


def evaluate(args) -> tuple[float, int]:
    """Mean score over the worker's robots plus half the worst (robust landings), and how many landed."""
    x, base = args
    import somersault_reference as sr

    sr.WAYPOINTS[:] = to_waypoints(x, base)
    results = [score_robot(e, seed) for e, seed in _envs]
    scores = np.array([r[0] for r in results])
    return float(scores.mean() + 0.5 * scores.min()), sum(r[1] for r in results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=25)
    p.add_argument("--population", type=int, default=48)
    p.add_argument("--elites", type=int, default=8)
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))  # more ran this Mac out of memory
    p.add_argument("--angle-std", type=float, default=0.25)  # rad
    p.add_argument("--time-std", type=float, default=0.08)  # s
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--robots", type=int, default=ROBOTS, help="robots per candidate; use 1 for an initial nominal-model repair")
    p.add_argument("--validate", type=int, default=VALIDATE, help="unseen randomised validation trials")
    p.add_argument("--output", type=Path, help="save the best candidate after each iteration, without activating it")
    args = p.parse_args()

    import mujoco

    import somersault_reference as sr
    from mico.env import SCENE_XML, model_hash

    base = list(sr.WAYPOINTS)
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    lo, hi = [], []
    for _ in base[1:]:
        for j in JOINTS:
            r = m.jnt_range[m.joint(SIDE_JOINT[j]).id]
            lo.append(r[0]), hi.append(r[1])
        lo += [MOVE_MIN, 0.0]
        hi += [MAX_S, MAX_S]
    lo, hi = np.array(lo), np.array(hi)
    mean = np.concatenate([[*(wp[1][SIDE_JOINT[j]] for j in JOINTS), wp[2], wp[3]] for wp in base[1:]])
    std = np.tile(np.r_[[args.angle_std] * 6, [args.time_std] * 2], len(base) - 1)
    rng = np.random.default_rng(args.seed)

    best = (-np.inf, mean, 0)
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.robots, 1000)) as pool:
        for it in range(args.iterations):
            t0 = time.time()
            xs = np.clip(mean + std * rng.standard_normal((args.population, len(mean))), lo, hi)
            xs[0] = best[1]  # keep the best so far
            res = list(pool.map(evaluate, [(x, base) for x in xs]))
            scores = np.array([r[0] for r in res])
            order = np.argsort(scores)[::-1]
            if scores[order[0]] > best[0]:
                best = (scores[order[0]], xs[order[0]].copy(), res[order[0]][1])
            elite = xs[order[: args.elites]]
            mean, std = elite.mean(axis=0), np.maximum(elite.std(axis=0), 0.2 * std)
            if args.output:
                np.savez(args.output, x=best[1], score=best[0], landed=best[2], robots=args.robots,
                         iteration=it + 1, model_hash=model_hash(m))
            print(f"iteration {it + 1:>2}: best {scores[order[0]]:.2f} (landed {res[order[0]][1]}/{args.robots}), "
                  f"elite mean {scores[order[: args.elites]].mean():.2f}, overall best {best[0]:.2f} "
                  f"(landed {best[2]}/{args.robots})  [{time.time() - t0:.0f} s]", flush=True)
            if best[2] == args.robots and it >= 5 and scores[order[: args.elites]].mean() > best[0] - 0.3:
                break

    waypoints = to_waypoints(best[1], base)
    from mico.env import MicoWalkEnv, task_config

    sr.WAYPOINTS[:] = waypoints
    ok = 0
    for seed in range(args.validate):
        e = MicoWalkEnv(config=task_config("walk", randomize=True, push_velocity=0.0, episode_seconds=1e9))
        ok += score_robot(e, 5000 + seed)[1]
    print(f"\nunseen randomised robots landing crouched over their feet: {ok}/{args.validate}\n")
    print("WAYPOINTS = [")
    for name, joints, move, hold in waypoints:
        if joints is None:
            print(f"    ({name!r}, None, {move}, {hold}),")
            continue
        left = {j: joints[SIDE_JOINT[j]] for j in JOINTS}
        print(f"    ({name!r}, sym({', '.join(f'{j}={v:g}' for j, v in left.items())}), {move:g}, {hold:g}),")
    print("]")


if __name__ == "__main__":
    main()
