"""zero_planner.py (numpy only, for the Pi) checked in simulation (2026-12-11): from `--worlds` ways of lying limp
roughly in the zero pose, at the manifest's supply, the plan from crouch_planner.npz's kinematics and the servos'
positions alone. Reports as zero_getup.py --limp does; --film writes out/pictures/zero_getup_pi.mp4.

    .venv/bin/python robots/crab-hd1910-hang/analysis/zero_planner_check.py [--worlds 16] [--film] [--manifest ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "gym"))
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(REPO / "gym/bundles/crab-hd1910-hang-20261210/crab-hd1910-hang-7v4.toml"))
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--film", action="store_true")
    a = ap.parse_args()
    import zero_getup as zg
    from crouch_planner import NumpyKin
    from robogym.robot import load_robot
    from zero_planner import ZERO_REST, plan_zero_getup
    r = load_robot(a.manifest, n_variants=16)
    kin = NumpyKin(HERE / "crouch_planner.npz")
    if kin.model_hash != r.model_hash or kin.joints != list(r.joints):
        raise SystemExit(f"crouch_planner.npz is for model {kin.model_hash}, the manifest's is {r.model_hash}")
    lying = float(zg.lying(r)[0, r.base_qpos + 2])
    print(f"lying in the zero pose the base is {1000 * lying:.1f} mm up; ZERO_REST {1000 * ZERO_REST:.1f}")
    starts = zg.limp_starts(r, a.worlds, seed=a.seed)
    print("limp starts' base height mm:", np.round(1000 * starts[:, r.base_qpos + 2], 1).tolist())
    agg, stood, rows_k = [], 0, None
    for k in range(a.worlds):
        plan, T = plan_zero_getup(kin, starts[k, r.qpos_adr])
        res, rows = zg.run(r, lambda t: plan(max(t - 0.6, 0.0)), T + 0.6, starts[k:k + 1], B=1, variants=False, keep=True)
        res["rub_mm"] = zg.rubbing(r, rows)
        stood += res["standing"]
        agg.append(res)
        print(k, json.dumps({x: res[x] for x in ("standing", "min_up", "peak_over_stall", "peak_servo", "peak_roll_pitch_rate_deg_s")}),
              "rub", max(res["rub_mm"].values(), default=0), "slide", max(v[0] for v in res["loaded_slide_mm"].values()), flush=True)
        if k == 3:
            rows_k = rows
    print("standing", stood, "of", a.worlds, "| seconds", round(T, 1), "| worst rub mm", max(max(x["rub_mm"].values(), default=0) for x in agg),
          "| worst foot slide mm", max(v[0] for x in agg for v in x["loaded_slide_mm"].values()),
          "| worst peak/stall", max(x["peak_over_stall"] for x in agg),
          "| worst tilt rate deg/s", max(x["peak_roll_pitch_rate_deg_s"] for x in agg), "| lowest up", min(x["min_up"] for x in agg))
    if a.film:
        zg.film(r, rows_k, REPO / "robots/crab-hd1910-hang/out/pictures/zero_getup_pi.mp4")


if __name__ == "__main__":
    main()
