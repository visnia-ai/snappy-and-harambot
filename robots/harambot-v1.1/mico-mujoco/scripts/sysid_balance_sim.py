"""Balance range in the simulator, for hardware/sysid_balance.py: the stand pose held by the servos (no policy),
both ankles tilted together in 0.5 deg steps (each held 2 s) until the robot goes over, backwards and forwards.

    PYTHONPATH=.:scripts ../../../.venv/bin/python scripts/sysid_balance_sim.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "hardware"))

import sysid_protocol as proto  # noqa: E402
from mico.env import MicoWalkEnv, TaskConfig  # noqa: E402
from sysid_stand_sim import FITTED, stand_pose  # noqa: E402

SIGNS = {"left_ankle": 1.0, "right_ankle": -1.0}


def tip(direction: float, config=FITTED, step_deg=0.5, hold_s=2.0, limit_deg=20.0):
    """(last ankle offset that stood, lean there, first offset that fell) going one way [deg]."""
    env = MicoWalkEnv(config=TaskConfig(randomize=False, obs_noise=0.0, push_velocity=0.0, **config))
    m, d = env.model, env.data
    env.reset(seed=0)
    pose = stand_pose()
    d.qpos[:] = env.keyframes["walk_ready"]
    d.qvel[:] = 0
    d.qpos[env.act_qpos] = pose
    idx = [proto.JOINTS.index(j) for j in SIGNS]
    sign = np.array(list(SIGNS.values()))
    last = (0.0, 0.0)
    for k in range(int(limit_deg / step_deg) + 1):
        off = direction * k * step_deg
        tg = pose.copy()
        tg[idx] += sign * np.radians(off)
        env.targets = tg
        env._set_ctrl()
        for _ in range(int(hold_s / m.opt.timestep)):
            env._physics_step()
        fwd, _ = proto.lean(-env._base_rotation()[2])
        if env._base_rotation()[2, 2] < 0.9 or abs(np.linalg.norm(d.qvel[3:6])) > 0.5:
            return last[0], last[1], off
        last = (off, float(fwd))
    return last[0], last[1], float("nan")


if __name__ == "__main__":
    out = {}
    for name, direction in (("back", -1.0), ("forward", 1.0)):
        stood, lean_deg, fell = tip(direction)
        out[name] = dict(last_standing_deg=stood, lean_deg=lean_deg, fell_at_deg=fell)
        print(f"tips {name:8}: stands to ankles {stood:+.1f} deg (lean {lean_deg:+.1f} deg), goes over at {fell:+.1f} deg")
    mid = (out["back"]["fell_at_deg"] + out["forward"]["fell_at_deg"]) / 2
    print(f"middle of the range: {mid:+.2f} deg")
    (ROOT / "runs" / "sysid_balance_sim.json").write_text(json.dumps(dict(out, middle_deg=mid), indent=1))
