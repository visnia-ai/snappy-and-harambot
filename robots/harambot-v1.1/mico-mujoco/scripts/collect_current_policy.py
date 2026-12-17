"""Generate delayed-command training examples from the 16 selected Studio policies.

Run from mico-mujoco. Sensor histories and *unmodified* issued targets are
sampled at 50 Hz. The next 20 ms of motor current and the true joint state
when the write reaches the servos are offline supervision only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.env import MicoWalkEnv
from scripts import eval_stability as stability
from scripts import eval_stand_catch as stand
from scripts import eval_walk_recovery as walk


class Recorder:
    """Replace only the final action layer for the duration of a teacher rollout."""
    limited = False
    count = 0

    def __init__(self, roles):
        self.roles = roles
        self.x, self.ids, self.amps = [], [], []
        self.q = self.last_target = None

    def apply(self, role, target, previous, q, cfg, bracing):
        speed = (q - self.q) / cfg.ctrl_dt if self.q is not None else np.zeros_like(q)
        older = self.last_target if self.last_target is not None else previous
        self.ids.append(self.roles.index(role))
        self.issued = (previous - q, speed, older - q, self.speed if self.q is not None else speed, target - q)
        self.q, self.last_target, self.speed = q, previous, speed
        return target

    def step(self, env, original):
        if len(self.amps) % env.n_substeps == env.delay_substeps:
            offset = env.data.qpos[env.act_qpos] + env.zero_offset - self.q
            self.x.append(np.stack((*self.issued, offset, env.data.qvel[env.act_qvel])))
        original(env)
        self.amps.append(env.bus_current_a)

    def save(self, path, delay):
        # Account for the previous command still being held during the delay.
        if len(self.x) != len(self.ids) or len(self.amps) != 10 * len(self.ids):
            raise ValueError("Expected 50 Hz commands and 2 ms motor samples")
        shift = delay // 2
        peak = np.pad(self.amps[shift:], (0, shift)).reshape(-1, 10).max(axis=1)
        role = np.array(self.ids, dtype=np.int8)
        keep = (role != self.roles.index("walk")) | (peak > 3.) | (np.arange(len(role)) % 10 == 0)
        np.savez(path, x=np.asarray(self.x, dtype=np.float32)[keep], role=role[keep],
                 peak=peak[keep].astype(np.float32), delay=delay)
        return int(keep.sum()), float(peak.max())


def cases():
    for job in walk.scenarios(("flat", "rough"), ("walk", "start", "release"),
                              10, 511470, 5, True, (1.5, .9)):
        yield "walk", job
    for terrain in ("flat", "rough"):
        for i in range(10):
            for angle in np.random.default_rng(515790 + i).uniform(-180, 180, 6):
                yield "stand", (terrain, 515790 + i, stability.DELAYS[i % 5], float(angle), 1.5)
    for task in (*stability.BODY, "rise", *stability.SKATE, "avoid", *stability.STAND):
        for i in range(10):
            terrain = ("flat", "rough", "soft", "obstacles")[i % 4]
            if task in stability.SKATE:
                terrain = "flat"
            elif task == "avoid":
                terrain = "obstacles"
            push = 0. if i < 5 and task != "stand_push" else .1 * (-1)**i
            yield "body", (task, terrain, stability.DELAYS[i % 5], 532000 + i, push)


def record(item, *, paths, folder):
    i, (kind, job) = item
    recorder = Recorder(list(paths))
    integrate = MicoWalkEnv._physics_step
    # Workers run one trial at a time. Never modify a source checkpoint or
    # persist the collector on a cached world between two trials.
    with patch("mico.current_policy.CurrentPolicy", return_value=recorder), \
         patch.object(MicoWalkEnv, "_physics_step", lambda env: recorder.step(env, integrate)):
        if kind == "walk":
            row = walk.trial(paths, job, .22)
        elif kind == "stand":
            row = stand.trial(paths, *job)
        else:
            row = stability.trial(paths, *job, duration=14 if job[0] == "avoid" else 10)
    delay = job[3] if kind == "walk" else job[2]
    n, peak = recorder.save(folder / "samples" / f"{i:05d}.npz", delay)
    if i % 4 == 0:
        gc.collect()
    return dict(job=job, kind=kind, i=i, n=n, passed=row["passed"], peak=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs/studio_policies.json")
    args = parser.parse_args()
    paths = {k: str((args.manifest.parent / v).resolve()) for k, v in json.loads(args.manifest.read_text()).items()}
    (args.folder / "samples").mkdir(parents=True)
    (args.folder / "roles.json").write_text(json.dumps(list(paths), indent=2))
    runner = partial(record, paths=paths, folder=args.folder)
    with ProcessPoolExecutor(args.workers) as pool, (args.folder / "training.jsonl").open("x") as out:
        for row in pool.map(runner, enumerate(cases())):
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
