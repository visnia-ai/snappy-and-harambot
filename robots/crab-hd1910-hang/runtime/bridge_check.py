"""The runtime's move from standing into a policy's posture, in simulation, as the robot does it: the targets the
controller writes (the bridge, or a plain blend), clipped to its limits and rate-limited, straight to the servos;
then the ONNX policy and a return to standing.
    .venv/bin/python robots/crab-hd1910-hang/runtime/bridge_check.py gym/runs/<run> [--vin 7.4] [--each 1.5]
Reports falls (past 35 deg or sunk), tilt, rate, drift, peak torque and worst-joint RMS.
Use --each 3 --blend to exercise only the runtime's staged bridge."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "gym"))
sys.path.insert(0, str(HERE))

from bridge import smoothstep, staged  # noqa: E402
from controller import Safety  # noqa: E402
from style import INSETS_MM, Style, inset_home  # noqa: E402

MAX_RATE, MARGIN, DT = Safety.max_rate, Safety.limit_margin, 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--vin", type=float, default=7.4)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--each", type=float, nargs="+", default=[1.5])
    ap.add_argument("--blend", type=float, nargs="*", default=[2.0, 5.0], help="plain blends to compare")
    ap.add_argument("--policy-s", type=float, default=6.0)
    ap.add_argument("--middle-inset-mm", type=int, choices=INSETS_MM, default=0)
    ap.add_argument("--model", default=str(REPO / "gym/robots/crab-hd1910-hang.toml"))
    a = ap.parse_args()
    from robogym.evaluate import load_policy, start_poses
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    run_dir = Path(a.run)
    cfg = json.loads((run_dir / "config.json").read_text())
    task = load_task(cfg["task"])
    robot = load_robot(a.model, n_variants=1)
    robot.bam.vin, robot.bam.vin_range = a.vin, {7.4: (6.6, 8.4), 6.0: (5.7, 6.2)}.get(a.vin, (a.vin, a.vin))
    rj = json.loads((HERE / "robot.json").read_text())
    assert rj["joints"] == list(robot.joints)
    meta = json.loads((run_dir / "policy.json").read_text())
    if a.middle_inset_mm:
        import crouch_planner
        kin = crouch_planner.NumpyKin(Path(crouch_planner.__file__).with_suffix(".npz"))
        if robot.model_hash != kin.model_hash:
            raise ValueError("use the model bundle matching the policy and the kinematics")
        adjusted = inset_home(kin, meta, rj, a.middle_inset_mm)
        task["home"] = dict(zip(robot.joints, adjusted.tolist()))
    lim = np.array(rj["limits"], float)
    lo, hi = lim[:, 0] + MARGIN, lim[:, 1] - MARGIN
    home = np.asarray(robot.home, float)
    policy = load_policy(run_dir / "policy.onnx")
    stall = robot.stall_nm

    def episode(kind, each):
        env = Env(robot, task, a.worlds, seed=7, evaluate=True, auto_reset=False, nthread=min(8, a.worlds))
        env.reset_to(start_poses(robot, "home", a.worlds))
        W = a.worlds
        p0 = np.asarray(env.sim.base_pos)[:, :2].copy()
        goal = env.home_np
        if meta.get("style"):
            style = Style(meta["style"], robot.joints, goal, robot.home_height)
            goal = style.reference(0.0, np.zeros(3))
        goal = np.clip(goal, lo, hi)
        tgt = np.tile(np.clip(home, lo, hi), (W, 1))
        rows, fallen = {}, np.zeros(W, bool)

        def drive(f, T, label):
            nonlocal tgt, fallen
            tilt, rate, tq = [], [], []
            for k in range(int(round(T / DT)) + 1):
                want = np.clip(f(k * DT), lo, hi)
                tgt = tgt + np.clip(want - tgt, -MAX_RATE * DT, MAX_RATE * DT)
                env.sim.step(tgt)
                env._read()
                # The bridge runs outside Env.step. Keep delayed observations and
                # encoder differences current for the first policy frame.
                if label == "in" and env.sensing:
                    env._sense_n += 1
                    env.observe()
                rec(tilt, rate, tq)
            rows[label] = summary(tilt, rate, tq)

        def rec(tilt, rate, tq):
            nonlocal fallen
            g = np.asarray(env.gravity)
            # fallen: past the runtime's 35 deg plan guard, or the body down below 60 % of its standing height (not
            # the task's own test: that counts the claws on the floor, where the standing pose rests them)
            fallen |= (-g[:, 2] < np.cos(np.radians(35))) | (np.asarray(env.base_z) < 0.6 * robot.home_height)
            tilt.append(np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))))
            rate.append(np.degrees(np.linalg.norm(np.asarray(env.gyro)[:, :2], axis=1)))
            tq.append(np.abs(np.asarray(env.torque)) / stall)

        def summary(tilt, rate, tq):
            samples = np.asarray(tq)
            rms = np.sqrt(np.mean((samples * stall) ** 2, axis=(0, 1)))
            tq = samples.max((0, 1))
            d = np.linalg.norm(np.asarray(env.sim.base_pos)[:, :2] - p0, axis=1)
            return dict(tilt=round(float(np.max(tilt)), 1), tilt_rate=round(float(np.max(rate)), 0),
                        drift_mm=round(1000 * float(d.max()), 0), peak_stall=round(100 * float(tq.max()), 0),
                        peak_joint=robot.joints[int(tq.argmax())][:-6],
                        rms_nm=round(float(rms.max()), 4), rms_joint=robot.joints[int(rms.argmax())][:-6],
                        middle_nm=[round(float(rms[robot.joints.index(j + "_J1_joint")]), 4) for j in ("LM", "RM")])

        if kind == "bridge":
            f, T, _ = staged(robot.joints, tgt[0], goal, home, each_s=each)
        else:
            s0 = tgt[0].copy()
            f, T = (lambda t: s0 + (goal - s0) * smoothstep(t / each)), each
        drive(f, T, "in")
        # the policy, as the controller hands over: action 0, phase 0, from the targets where the bridge left them
        env.action = env.action * 0
        env.phase = env.phase * 0
        step = env.sim.step

        def limited_step(want):
            nonlocal tgt
            tgt = tgt + np.clip(np.clip(want, lo, hi) - tgt, -MAX_RATE * DT, MAX_RATE * DT)
            step(tgt)

        obs = env.observe()
        tilt, rate, tq = [], [], []
        ended = np.zeros(W, bool)
        contact = []
        targets = []
        env.sim.step = limited_step
        try:
            for _ in range(int(a.policy_s / DT)):
                obs, _, term, _ = env.step(policy(obs))
                ended |= np.asarray(term)
                contact.append(env.contact.copy())
                targets.append(tgt.copy())
                rec(tilt, rate, tq)
        finally:
            env.sim.step = step
        rows["policy"] = summary(tilt, rate, tq)
        legs = [j[1] in "MR" for j in robot.joints]
        accel = np.diff(np.asarray(targets)[len(targets) // 4:, :, legs], n=2, axis=0) / DT ** 2
        rows["policy"].update(terminated=int(ended.sum()),
                              contact_pct=dict(zip(robot.feet, (100 * np.mean(contact, axis=(0, 1))).round(1).tolist())),
                              leg_accel_rms=round(float(np.sqrt(np.mean(accel ** 2))), 1) if accel.size else None)
        back = tgt.copy()
        if kind == "bridge":
            returns = [staged(robot.joints, q, np.clip(home, lo, hi), home, each_s=each) for q in back]
            T = max(duration for _, duration, _ in returns)

            def f(t):
                return np.stack([plan(t) for plan, _, _ in returns])
        else:
            f, T = (lambda t: back + (np.clip(home, lo, hi) - back) * smoothstep(t / each)), each
        drive(f, T, "out")
        env.close()
        return dict(falls=int(fallen.sum()), worlds=W, **rows)

    print(f"{run_dir.name} at {a.vin} V, {a.worlds} worlds, inset {a.middle_inset_mm} mm, "
          "tilt deg, tilt rate deg/s, drift mm, peak % of stall")
    for each in a.each:
        print(f"  staged bridge, {each:.1f} s a group:", episode("bridge", each), flush=True)
    for T in a.blend:
        print(f"  plain blend over {T:.1f} s:     ", episode("blend", T), flush=True)


if __name__ == "__main__":
    main()
