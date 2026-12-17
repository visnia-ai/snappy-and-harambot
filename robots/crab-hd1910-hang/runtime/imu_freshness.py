"""Report ages in a runtime log. For older logs only, estimate age from repeated values.
    .venv/bin/python robots/crab-hd1910-hang/runtime/imu_freshness.py robots/crab-hd1910-hang/runtime/logs/run_*.npz
2026-12-10, adafruit_bno08x's default interval, during the swing: a new gyro value every 40/41/60 ms (p10/50/90);
gyro 0/1/2/3+ frames old 40/40/20/0 %, gravity 36/35/19/10 %. Reported to the training session, which trains for
0-3 frames late; re-measure after a change to hardware.REPORT_US and tell it."""
import sys

import numpy as np

MODES = ["off", "starting", "hold", "blend", "policy", "plan"]   # controller.LOG_MODES (newer logs carry it)


def main(paths):
    for path in paths:
        d = np.load(path, allow_pickle=True)
        cols = [str(c) for c in d["columns"]]
        F = d["frames"].astype(float)
        modes = [str(m) for m in d["modes"]] if "modes" in d else MODES
        moving = np.isin(F[:, 1], [modes.index(m) for m in ("blend", "plan", "policy")])
        if "age_gyro_s" in cols:
            out = [f"{path.split('/')[-1]}: {len(F)} frames"]
            for name in ("gyro", "gravity"):
                age = F[:, cols.index(f"age_{name}_s")] * 1000
                valid = age[np.isfinite(age)]
                pct = np.percentile(valid, [50, 95, 100]).round(1).tolist() if len(valid) else []
                out.append(f"{name} age p50/p95/max {pct} ms, {(age > 100).sum()} stale or missing")
            print("  ".join(out))
            continue
        if moving.sum() < 50:
            continue
        t = F[moving, 0]
        out = [f"{path.split('/')[-1]}: {moving.sum()} moving frames"]
        for name in ("gyro", "grav"):
            g = F[moving][:, [i for i, c in enumerate(cols) if c.startswith(name)]]
            new = np.r_[True, np.any(np.diff(g, axis=0) != 0, axis=1)]
            last = np.maximum.accumulate(np.where(new, np.arange(len(new)), 0))
            age = np.arange(len(new)) - last
            iv = np.diff(t[new]) * 1000
            out.append(f"{name}: new every {np.percentile(iv, [10, 50, 90]).round(0).tolist()} ms; frames old 0/1/2/3+: "
                       + "/".join(str(round(100 * x)) for x in ((age == 0).mean(), (age == 1).mean(),
                                                                (age == 2).mean(), (age >= 3).mean())) + " %")
        print("  ".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
