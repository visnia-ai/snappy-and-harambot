"""A motion for the bench, checked in simulation on the current design at a chosen servo supply before it goes on
the robot: a trained reference policy (e.g. the salute) and the same reference played open-loop (zero actions: the
targets are the scripted motion itself, as act_on_reference tasks allow).
    .venv/bin/python robots/crab-hd1910-hang/runtime/sim_check.py gym/runs/<run> [--vin 7.4 --vin-range 6.6 8.4]
Reports per mode: falls, worst body tilt, base drift, RMS error from the reference (moving joints), and the servos'
peak torque against stall and RMS against their continuous rating."""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gym"))


def run(robot, task, policy, worlds, seconds):
    from robogym.evaluate import start_poses
    from robogym.tasks import Env
    env = Env(robot, task, worlds, seed=7, evaluate=True, auto_reset=False, nthread=min(8, worlds))
    env.reset_to(start_poses(robot, "home", worlds))
    obs = env.observe()
    n = len(robot.joints)
    tilt, err, tq, fallen, base = [], [], [], np.zeros(worlds, bool), []
    p0 = np.asarray(env.sim.base_pos)[:, :2].copy()
    for _ in range(int(seconds / robot.dt)):
        act = policy(obs) if policy is not None else np.zeros((worlds, n), np.float32)
        obs, _, term, _ = env.step(act)
        fallen |= np.asarray(term)
        g = np.asarray(env.gravity)
        tilt.append(np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))))
        err.append(np.asarray(env.sim.joint_pos) - np.asarray(env.ref_now("joints")))
        tq.append(np.asarray(env.torque).copy())
        base.append(np.linalg.norm(np.asarray(env.sim.base_pos)[:, :2] - p0, axis=1))
    env.close()
    tilt, err, tq, base = map(np.asarray, (tilt, err, tq, base))
    moving = np.abs(err).max((0, 1)) > 0      # (all joints; the reference holds the rest at home)
    stall = robot.stall_nm
    rated = np.where(np.isnan(robot.rated_nm), stall, robot.rated_nm)
    peak = np.abs(tq).max((0, 1)) / stall
    rms = np.sqrt((tq ** 2).mean((0, 1))) / rated
    return dict(falls=int(fallen.sum()), worlds=worlds, tilt_max_deg=round(float(tilt.max()), 1),
                drift_max_mm=round(1000 * float(base.max()), 1),
                ref_rms_err_rad=round(float(np.sqrt((err[..., moving] ** 2).mean())), 3),
                ref_max_err_rad=round(float(np.abs(err).max()), 3),
                peak_pct_stall=round(100 * float(peak.max()), 1), peak_joint=robot.joints[int(peak.argmax())],
                rms_pct_rated=round(100 * float(rms.max()), 1), rms_joint=robot.joints[int(rms.argmax())])


def brief(r):
    """The few numbers of evaluate_style's report worth comparing."""
    out = {}
    for k, v in r.items():
        if isinstance(v, (int, float, str)):
            out[k] = v
        elif isinstance(v, list) and v and isinstance(v[0], dict) and "label" in v[0]:
            out[k] = [{kk: vv for kk, vv in c.items() if not isinstance(vv, (list, dict))} for c in v]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--vin", type=float, nargs="+", default=[6.0, 7.4])
    ap.add_argument("--worlds", type=int, default=8)
    a = ap.parse_args()
    from robogym.evaluate import load_policy
    from robogym.robot import load_robot
    from robogym.tasks import load_task
    run_dir = Path(a.run)
    cfg = json.loads((run_dir / "config.json").read_text())
    task = load_task(cfg["task"])
    base = load_robot(str(REPO / "gym/robots/crab-hd1910-hang.toml"), n_variants=1)
    print(f"{run_dir.name}: trained on model {cfg.get('model_hash')}, the design is {base.model_hash}")
    policy = load_policy(run_dir / "policy.onnx")
    seconds = float(task.get("episode_s", 6.0))
    for vin in a.vin:
        rng = {6.0: (5.7, 6.2), 7.4: (6.6, 8.4), 8.4: (8.2, 8.4)}.get(vin, (vin, vin))
        robot = load_robot(str(REPO / "gym/robots/crab-hd1910-hang.toml"), n_variants=1)
        robot.bam.vin, robot.bam.vin_range = vin, rng
        for mode, pol in (("policy", policy), ("open-loop", None)):
            if task.get("style"):       # the dance, the swing: robogym's own per-move evaluation
                from robogym.evaluate import evaluate_style
                zero = lambda obs: np.zeros((obs.shape[0], len(robot.joints)), np.float32)   # noqa: E731
                r = evaluate_style(robot, task, pol or zero)
                print(f"  {vin} V ({rng[0]}-{rng[1]}) {mode:9s}", json.dumps(brief(r)), flush=True)
            else:
                print(f"  {vin} V ({rng[0]}-{rng[1]}) {mode:9s}", run(robot, task, pol, a.worlds, seconds), flush=True)


if __name__ == "__main__":
    main()
