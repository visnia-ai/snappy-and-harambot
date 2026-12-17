"""What sitting down and standing up look like in the simulator, before trying them on the robot: the skill
controller stands 2 s, sits, stays seated 3 s, stands up. Per seed: the states and when, how long each took, the
torso's lean and height, how fast the torso came down, and whether the controller ever went to getup (a fall).

    PYTHONPATH=. ../../../.venv/bin/python scripts/sit_preview_sim.py [--seeds 6]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hardware"))
import sysid_protocol as proto  # noqa: E402
from mico.skills import SkillController, load_policy, make_sim  # noqa: E402


def trial(policies, seed: int, randomize: bool) -> dict:
    env = make_sim(seed=seed, randomize=randomize)
    ctl = SkillController(env, policies, randomize=randomize)
    rows, asked_stand = [], None
    for k in range(round(25 / env.dt)):
        t = k * env.dt
        if abs(t - 2.0) < env.dt / 2:
            ctl.sit()
        if asked_stand is None and ctl.state == "sitting" and t - ctl.log[-1][0] >= 3.0:
            ctl.stand()
            asked_stand = t
        ctl.step()
        d = env.data
        rows.append((t, proto.lean(-env._base_rotation()[2])[0], d.qpos[2], d.qvel[2],
                     np.abs(d.actuator_force[env.act_ids] / env.force_max).max()))
        if asked_stand is not None and ctl.state == "stand" and t - ctl.log[-1][0] > 1.5:
            break
    return dict(seed=seed, log=list(ctl.log), rows=np.array(rows), asked_stand=asked_stand)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=6)
    a = p.parse_args()
    defaults = json.loads((ROOT / "runs" / "default_policies.json").read_text())
    policies = {t: load_policy(ROOT / "runs" / defaults[t]) for t in ("walk", "posture", "getup")}
    for seed in range(a.seeds):
        r = trial(policies, seed, randomize=seed > 0)
        t, lean, z, vz, load = r["rows"].T
        when = {s: tt for tt, s in r["log"]}
        sit_t = when.get("sitting", np.nan) - when.get("sitting_down", np.nan)
        up_t = (r["log"][-1][0] - when["standing_up"]) if "standing_up" in when and r["log"][-1][1] == "stand" else np.nan
        down = (t >= when.get("sitting_down", 0)) & (t <= when.get("sitting", t[-1]))
        print(f"seed {seed} ({'randomised' if seed else 'nominal'}): states {[(float(x), s) for x, s in r['log']]}")
        print(f"   sit down {sit_t:.1f} s: lean {lean[down].min():+.0f}..{lean[down].max():+.0f} deg, torso {1000 * z[down].max():.0f} -> "
              f"{1000 * z[down].min():.0f} mm, fastest drop {-1000 * vz[down].min():.0f} mm/s, peak servo load {100 * load[down].max():.0f} %; "
              f"stand up {up_t:.1f} s; getup {'YES' if 'getup' in when else 'no'}")


if __name__ == "__main__":
    main()
