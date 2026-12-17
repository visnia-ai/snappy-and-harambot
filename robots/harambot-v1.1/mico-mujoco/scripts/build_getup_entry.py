"""Decode a trained fall-recovery plan for a Studio Get-up + Recovery pair."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from train_fall_recovery import (PREPARE_SECONDS, authored_poses, push_points,
                                 read_policy, roll_points)
from mico.env import MicoWalkEnv


def decode(source):
    env = MicoWalkEnv()
    plant = SimpleNamespace(env=env, dt=env.dt, lo=env.ctrl_lo, hi=env.ctrl_hi)
    stages = read_policy(source, plant)
    poses = authored_poses(plant)

    def pack(points):
        return [(q.tolist(), float(t)) for q, t in points]

    entry = dict(model=env.model_id, dt=env.dt, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 prepare=pack([(poses[0], PREPARE_SECONDS)]),
                 roll=pack(roll_points(plant, np.array(stages["roll"]), poses[0])),
                 push=pack(push_points(np.array(stages["push"]), poses)))
    env.close()
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = decode(args.source)
    with args.output.open("x") as f:
        json.dump(plan, f, indent=2)
