"""Do the get-ups and the policies survive a supply that drops under load? In simulation (2026-12-15), on the model the
policies were trained on, with the rail at `--rest` volts behind `--ohm` of battery, protection board, plugs and leads:
    .venv/bin/python robots/crab-hd1910-hang/runtime/sag_check.py [--rest 8.2 7.6 7.1] [--ohm 0 0.1 0.2 0.3]
The rail is solved at every physics step (5 ms) from the current the servo model draws (power.py), so a drop lowers the
torque, as on the robot. Training held the rail fixed per world, 6.6-8.4 V, and never let it drop during an episode.
--limit 0.6: the same at 60%. Voltage changes the simulated physics only.
The diagnostic voltage bins do not predict a cutoff for Snappy's pack."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "gym"), str(HERE), str(HERE.parent / "analysis")]
from power import MAX_PWM, sagged  # noqa: E402

BUNDLE = REPO / "gym/bundles/crab-hd1910-hang-20261210/crab-hd1910-hang-7v4.toml"
RUNS = {"walk": "crab-hang3-walk-stride13-7v4-s0", "swing": "crab-hang3-arms-up-swing-late2-7v4-s0",
        "dance": "crab-hang3-crab-dance-late2-7v4-s0"}


def soften(robot, rest, ohm, limit=1.0, guard=False, *, roll=False):
    """The robot's servo model fed through a supply with resistance; returns the rail's history, per 5 ms: volts, amps
    and the torque cap (0.1 %), per world."""
    bam, hist = robot.bam, []
    bam.vin, bam.vin_range = rest, None

    def torque(xp, target, q, dq, vin, kp):
        n = len(q)
        # Keep the older keyword arguments and history shape for recorded experiments.
        # Neither the roll nor another task gets an extra software cap from voltage.
        caps = np.full(n,1000)
        top = np.broadcast_to(np.minimum(limit, MAX_PWM), (n,))[:, None]
        lead = (target - q) * np.asarray(kp) / bam.kp_fw
        v, amps = sagged(rest, ohm, lead, dq, top)
        hist.append((v, amps, np.array(caps)))
        duty = np.clip((target - q) * kp * bam.error_gain, -top, top)
        kt, R = bam.p["kt"], bam.p["R"]
        return kt * (v[:, None] * duty) / R - kt * kt * dq / R, duty
    bam.torque = torque
    return hist


def longest(below, dt):
    best = np.zeros(below.shape[1])
    run = np.zeros(below.shape[1])
    for row in below:
        run = np.where(row, run + 1, 0)
        best = np.maximum(best, run)
    return round(1000 * float(best.max() * dt))


def report(hist, dt):
    v, a = np.array([h[0] for h in hist]), np.array([h[1] for h in hist])
    return dict(amps_mean=round(float(a.mean()), 1), amps_p99=round(float(np.percentile(a, 99)), 1),
                amps_max=round(float(a.max()), 1), v_min=round(float(v.min()), 2),
                ms_below_6v6=longest(v < 6.6, dt), ms_below_5v8=longest(v < 5.8, dt),
                cap_min=int(np.min([h[2] for h in hist])))


def getup(robot, which, starts, rest, ohm, **kw):
    import zero_getup as zg
    from crouch_planner import NumpyKin, plan_getup, plan_sitdown
    from zero_planner import plan_zero_getup
    kin = NumpyKin(HERE.parent / "analysis/crouch_planner.npz")
    stood, reps = 0, []
    for s in starts:
        hist = soften(robot, rest, ohm, **kw)
        if which == "sit-down":
            plan, T = plan_sitdown(kin)
        else:
            plan, T = (plan_zero_getup if which == "flat get-up" else plan_getup)(kin, s[robot.qpos_adr])
        res = zg.run(robot, lambda t: plan(max(t - 0.6, 0.0)), T + 0.6, s[None], B=1, variants=False)
        stood += res["standing"] if which != "sit-down" else int(res["min_up"] > 0.82)
        reps.append(report(hist, robot.dt / robot.decimation))
    worst = {k: (min if k in ("v_min", "cap_min") else max)(r[k] for r in reps) for k in reps[0]}
    return dict(failed=len(starts) - stood, of=len(starts), **worst)


def policy(robot, run, worlds, seconds, rest, ohm, **kw):
    from robogym.evaluate import load_policy
    from robogym.tasks import Env, load_task
    folder = REPO / "gym/runs" / run
    task = load_task(json.loads((folder / "config.json").read_text())["task"])
    act = load_policy(folder / "policy.onnx")
    hist = soften(robot, rest, ohm, **kw)
    env = Env(robot, task, worlds, seed=7, evaluate=True, auto_reset=False, nthread=1)
    obs = env.reset()
    walk = not task.get("style")
    if walk:
        from robogym.evaluate import standard_commands
        cmds = [c for _, c in standard_commands(task)]
        cmd = np.array([cmds[i % len(cmds)] for i in range(worlds)], float)
        env.set_commands(cmd)
        obs = env.observe()
    hist.clear()
    fell = np.zeros(worlds, bool)
    for _ in range(int(seconds / robot.dt)):
        obs, _, term, _ = env.step(act(obs))
        fell |= np.asarray(term)
        if walk:
            env.set_commands(cmd)
    env.close()
    return dict(failed=int(fell.sum()), of=worlds, **report(hist, robot.dt / robot.decimation))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rest", type=float, nargs="+", default=[8.2, 7.6])
    ap.add_argument("--ohm", type=float, nargs="+", default=[0.08, 0.15])
    ap.add_argument("--moves", nargs="+", default=["crouch get-up", "flat get-up", "sit-down", *RUNS])
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--limit", type=float, default=1.0, help="the torque limit, as a share of full")
    ap.add_argument("--guard", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import tuck_getup
    import zero_getup as zg
    from crouch_planner import NumpyKin
    from robogym.robot import load_robot
    robot = load_robot(str(BUNDLE), n_variants=1)
    kin = NumpyKin(HERE.parent / "analysis/crouch_planner.npz")
    rest_h = float(tuck_getup.collapsed(robot)[robot.base_qpos + 2])
    crouch = tuck_getup.starts(robot, kin.placed, rest_h, 4)
    flat = zg.limp_starts(robot, 4, seed=0)
    from robogym.evaluate import start_poses
    stand = start_poses(robot, "home", 1)
    rows, kw = [], dict(limit=a.limit, guard=a.guard)
    print(f"torque limit {a.limit:.0%}, voltage logging only")
    print(f"{'move':14s} rest V  ohm  failed   A mean/p99/max     lowest V   longest ms under 6.6 / 5.8 V   lowest torque cap")
    for move in a.moves:
        for rest in a.rest:
            for ohm in a.ohm:
                if move in RUNS:
                    r = policy(robot, RUNS[move], a.worlds, a.seconds, rest, ohm, **kw)
                else:
                    r = getup(robot, move, {"crouch get-up": crouch, "flat get-up": flat, "sit-down": stand}[move], rest, ohm, **kw)
                rows.append(dict(move=move, rest_v=rest, ohm=ohm, **r))
                print(f"{move:14s} {rest:5.1f}  {ohm:4.2f}  {r['failed']:2d}/{r['of']:<2d}  {r['amps_mean']:5.1f} {r['amps_p99']:5.1f} "
                      f"{r['amps_max']:5.1f}   {r['v_min']:6.2f}     {r['ms_below_6v6']:5d} / {r['ms_below_5v8']:<5d}      "
                      f"{r['cap_min'] / 10:.0f} %", flush=True)
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
