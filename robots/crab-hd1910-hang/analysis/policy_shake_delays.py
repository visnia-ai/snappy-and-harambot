"""A policy's shake under its task's [sensing], world by world (2026-12-11): the legs' target acceleration, the legs'
own acceleration, the body's rate and the servos' load, against each world's drawn delays.

    .venv/bin/python robots/crab-hd1910-hang/analysis/policy_shake_delays.py <task> gym/runs/<run> [more runs]
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gym"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy_shake import fast_share  # noqa: E402


def main():
    from robogym.evaluate import load_policy
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    r = load_robot(str(REPO / "gym/bundles/crab-hd1910-hang-20261210/crab-hd1910-hang-7v4.toml"), n_variants=1)
    legs = np.array([not j.startswith(("LF", "RF")) for j in r.joints])
    rated = np.where(np.isnan(r.rated_nm), r.stall_nm, r.rated_nm)
    t, W = load_task(sys.argv[1]), 16
    scale = float(t.get("action", {}).get("scale", r.action_scale))
    for run in sys.argv[2:]:
        pol = load_policy(Path(run) / "policy.onnx")
        e = Env(r, t, W, seed=3, evaluate=True, auto_reset=False, nthread=8)
        obs, A, Q, G, T, fell = e.reset(), [], [], [], [], np.zeros(W, bool)
        for _ in range(600):
            obs, _, term, _ = e.step(pol(np.asarray(obs)))
            fell |= np.asarray(term)
            A.append(np.asarray(e.action).copy() * scale); Q.append(np.asarray(e.sim.joint_pos).copy())
            G.append(np.asarray(e.gyro).copy()); T.append(np.asarray(e.torque).copy())
        A, Q, G, T = (np.array(x)[150:] for x in (A, Q, G, T))
        acc = np.array([fast_share(A[:, w])[1][legs].mean() for w in range(W)])
        qacc = np.array([fast_share(Q[:, w])[1][legs].mean() for w in range(W)])
        gy = np.sqrt((G ** 2).mean((0, 2)))
        load = (np.sqrt((T ** 2).mean(0)) / rated).max(1) * 100
        kj = np.asarray(e._sense_k)
        e.close()
        print(Path(run).name, "falls", int(fell.sum()))
        for d in (0, 1):
            m = kj == d
            print(f"   joints {d} step late ({m.sum()} worlds): leg target acc {acc[m].mean():6.1f} (max {acc[m].max():.0f}) rad/s^2,"
                  f" leg acc {qacc[m].mean():.1f}, gyro {gy[m].mean():.3f} rad/s, worst servo {load[m].mean():.0f}% of rating"
                  f" (max {load[m].max():.0f})", flush=True)


if __name__ == "__main__":
    main()
