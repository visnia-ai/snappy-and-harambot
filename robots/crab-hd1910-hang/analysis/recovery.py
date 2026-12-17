"""How well trained crab-hd1910-hang walks stay up after a shove or a knock (2026-10-21), in robogym's CPU sim: per run,
command and disturbance, 16 worlds (nominal robot, no sensor noise), each at its own point of the gait clock, started in
the task's own pose settled, the command held; at 2.0 s every world gets one disturbance of a set size, then 3.0 s more:
  push  <speed>: the base's horizontal velocity changed by <speed> standing heights per second, each world its own
        direction (robogym's sim.push, [disturb] push_speed's units);
  tumble <spin>: a spin of <spin> rad/s about the body's forward or left axis, pivoting on the foot it tips over
        (robogym's sim.tumble with the feet, as [disturb] tumble_spin; Studio's T is 8-11 rad/s).
Fell: the up axis more than 60 deg from vertical or the base under 0.4 standing heights (the walks' termination) at any
time after the disturbance. Also the peak tilt after it (mean over worlds), the time back within 10 deg of the tilt
before it (mean over the worlds that stayed up), and whether a claws-up task's arm touched the floor.

    .venv/bin/python robots/crab-hd1910-hang/analysis/recovery.py gym/runs/<run> [more runs] [--cases "push:1.5,..."]
        [--commands "stand:0,0,0;walk:1,0,0"] [--worlds 16] [--out result.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "gym"))
sys.path.insert(0, str(HERE / "analysis"))
from smoothness import MANIFEST, start_qpos  # noqa: E402

DEFAULT_CASES = "push:3,push:6,push:10,push:15,tumble:4,tumble:5,tumble:6,tumble:7,tumble:8"
DEFAULT_COMMANDS = "stand:0,0,0;walk:1,0,0"
AT_S, AFTER_S = 2.0, 3.0


def trial(robot, task, policy, cmd, kind, size, B, seed=100):
    from robogym.tasks import Env

    dt = robot.dt
    env = Env(robot, task, B, seed=seed, evaluate=True, auto_reset=False, nthread=min(8, B))
    env.sim.rng = np.random.default_rng(seed)
    obs = env.reset_to(start_qpos(robot, task, B))
    env.phase[:] = np.arange(B) * 2 * np.pi / B
    env.set_commands(cmd)
    obs = env.observe()
    every = np.ones(B, bool)
    tilt, hz, arms = [], [], []
    k_at = int(round(AT_S / dt))
    for k in range(int(round((AT_S + AFTER_S) / dt))):
        if k == k_at:
            if kind == "push":
                env.sim.push(every, size * robot.home_height)
            else:
                env.sim.tumble(every, size, 0.0, feet=np.asarray(env.foot_pos))
        obs, _, _, _ = env.step(policy(obs))
        env.set_commands(cmd)
        g = np.asarray(env.gravity)
        tilt.append(np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))))
        hz.append(np.asarray(env.base_z).copy())
        arms.append(np.asarray(env.sim.floor_contact("arms")) if "arms" in env.robot.contacts else np.zeros(B, bool))
    env.close()
    tilt, hz, arms = np.array(tilt), np.array(hz), np.array(arms)
    after = slice(k_at, None)
    fell = ((tilt[after] > 60) | (hz[after] < 0.4 * robot.home_height)).any(0)
    before = tilt[k_at - 1]
    back = np.full(B, np.nan)
    for b in np.flatnonzero(~fell):
        ok = np.flatnonzero(tilt[k_at:, b] <= before[b] + 10.0)
        late = [i for i in ok if (tilt[k_at + i:, b] <= before[b] + 10.0).all()]
        back[b] = (late[0] + 1) * dt if late else np.nan
    return dict(stayed_up=round(float(1 - fell.mean()), 3), peak_tilt_deg=round(float(tilt[after].max(0).mean()), 1),
                back_within_10deg_s=None if np.isnan(back).all() else round(float(np.nanmean(back)), 2),
                arm_on_floor=round(float(arms[after].any(0).mean()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--commands", default=DEFAULT_COMMANDS)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from robogym.evaluate import load_policy
    from robogym.robot import load_robot
    from robogym.tasks import load_task

    robot = load_robot(str(MANIFEST), n_variants=1)
    cases = [(c.split(":")[0], float(c.split(":")[1])) for c in a.cases.split(",")]
    commands = [(c.split(":")[0], [float(v) for v in c.split(":")[1].split(",")]) for c in a.commands.split(";")]
    res = {}
    for run in map(Path, a.runs):
        cfg = json.loads((run / "config.json").read_text())
        task = load_task(cfg["task"])
        policy = load_policy(run / "policy.onnx")
        rows = {}
        for label, cmd in commands:
            for kind, size in cases:
                key = f"{label}, {kind} {size:g}"
                rows[key] = trial(robot, task, policy, np.array(cmd, float), kind, size, a.worlds)
                print(run.name, key, rows[key], flush=True)
        res[run.name] = dict(task=cfg["task"], rows=rows,
                             stayed_up_mean=round(float(np.mean([r["stayed_up"] for r in rows.values()])), 3))
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
