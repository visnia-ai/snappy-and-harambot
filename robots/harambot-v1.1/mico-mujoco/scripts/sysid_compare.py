"""Experiment A: lay the robot's log (hardware/sysid_supine.py) over the simulator's (scripts/sysid_supine_sim.py).

Per tested joint: step response (delay to 10 %, rise 10-90 %, overshoot), chirp gain and lag at low and high
frequency, and the slow sweep's mean load in each direction. The sim is run for the log's joints if no --sim is given.

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_compare.py ../out_bus_tests/2026-12-02/sysid_....npz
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

DT = proto.DT


def step_metrics(t, tg, q):
    """Of each target jump in a steps segment: (delay to 10 % [ms], rise 10-90 % [ms], overshoot [%]); medians."""
    out = []
    jumps = np.flatnonzero(np.abs(np.diff(tg)) > np.radians(3.0)) + 1
    for a, b in zip(jumps, list(jumps[1:]) + [len(tg)]):
        size = tg[a] - tg[a - 1]
        y = (q[a - 1:b] - q[a - 1]) / size
        tt = t[a - 1:b] - t[a]
        cross = lambda level: float(np.interp(level, np.maximum.accumulate(y), tt))  # noqa: E731
        out.append((1000 * cross(0.1), 1000 * (cross(0.9) - cross(0.1)), 100 * (y.max() - 1.0)))
    return np.median(np.array(out), axis=0) if out else np.full(3, np.nan)


def chirp_metrics(t, tg, q):
    """Gain and lag [ms] of q against the target in the first and the last third of the chirp."""
    out = []
    n = len(tg)
    for w in (slice(0, n // 3), slice(2 * n // 3, n)):
        a, b = tg[w] - tg[w].mean(), q[w] - q[w].mean()
        lags = np.arange(0, 8)
        cc = [a[: len(a) - l] @ b[l:] for l in lags]
        i = int(np.argmax(cc))
        frac = i
        if 0 < i < len(lags) - 1:
            y0, y1, y2 = cc[i - 1], cc[i], cc[i + 1]
            frac = i + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        out += [b.std() / a.std(), 1000 * DT * frac]
    return out


def load_of(raw):
    """Registers 60-61 of the tested joint (0.1 % of full duty, direction in bit 10), signed."""
    v = raw[:, 4].astype(int) | raw[:, 5].astype(int) << 8
    return np.where(v & 0x400, -(v & 0x3FF), v & 0x3FF) / 10.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--sim", type=Path, default=None)
    p.add_argument("--delay", type=float, default=0.014)
    a = p.parse_args()
    real = np.load(a.log)
    head = json.loads(str(real["header"]))
    test = real["phase"] == 3
    R = {k: real[k][test] for k in real.files if k != "header"}
    joints = [proto.JOINTS[j] for j in dict.fromkeys(R["joint"].tolist()) if j >= 0]
    if a.sim:
        S = dict(np.load(a.sim))
    else:
        from sysid_supine_sim import run
        S = run(joints, a.delay, report=False)
    n = min(len(R["joint"]), len(S["joint"]))
    assert np.array_equal(R["joint"][:n], S["joint"][:n]), "the two runs tested different joints"
    R = {k: v[:n] for k, v in R.items()}
    S = {k: (v[:n] if getattr(v, "ndim", 0) and len(v) >= n and k != "bam_joints" else v) for k, v in S.items()}
    g = R["gravity"]
    turn = np.degrees(np.arccos(np.clip(g @ g[0] / np.linalg.norm(g, axis=1) / np.linalg.norm(g[0]), -1, 1)))
    dt = 1000 * R["dt"]
    print(f"{a.log.name}: {len(joints)} joints, loop median {np.median(dt):.1f} ms, over 20 ms {int((dt > 20).sum())} of "
          f"{len(dt)}, marks {int(R['mark'].sum())}, registers unread {int((R['raw_ok'] == 0).sum())}")
    print(f"targets written {1000 * np.nanmedian(R['t_write'] - R['t']):.1f} ms into the step; positions read "
          f"{1000 * np.median(R['t_read0'] - R['t']):.1f}-{1000 * np.median(R['t_read1'] - R['t']):.1f} ms")
    print(f"sim: targets take effect {1000 * float(S['delay']):.0f} ms into the step")
    print(f"\n{'':22}{'step: delay ms':>16}{'rise ms':>14}{'overshoot %':>14} | {'chirp slow: gain':>18}{'lag ms':>12}"
          f"{'fast: gain':>14}{'lag ms':>12} | {'body moved':>11}")
    print(f"{'joint':22}" + f"{'robot':>8}{'sim':>8}" + f"{'robot':>7}{'sim':>7}" * 2 + " | "
          + f"{'robot':>9}{'sim':>9}" + f"{'robot':>6}{'sim':>6}" + f"{'robot':>7}{'sim':>7}" + f"{'robot':>6}{'sim':>6}" + " |    deg")
    sweeps = []
    for name in joints:
        j = proto.JOINTS.index(name)
        row = []
        for D in (R, S):
            w = (D["joint"][:n] == j)
            st, ch = w & (D["segment"][:n] == 1), w & (D["segment"][:n] == 2)
            t = np.arange(n) * DT
            pad = np.flatnonzero(st)
            pad = np.r_[pad, np.arange(pad[-1] + 1, pad[-1] + 15)]  # the settling after the last jump
            row.append((step_metrics(t[pad], D["targets"][pad, j], D["q"][pad, j]),
                        chirp_metrics(t[ch], D["targets"][ch, j], D["q"][ch, j])))
        (rs, rc), (ss, sc) = row
        w = R["joint"][:n] == j
        print(f"{name:22}{rs[0]:8.0f}{ss[0]:8.0f}{rs[1]:7.0f}{ss[1]:7.0f}{rs[2]:7.1f}{ss[2]:7.1f} | "
              f"{rc[0]:9.2f}{sc[0]:9.2f}{rc[1]:6.0f}{sc[1]:6.0f}{rc[2]:7.2f}{sc[2]:7.2f}{rc[3]:6.0f}{sc[3]:6.0f} | "
              f"{turn[:n][w].max() - turn[:n][w].min():7.1f}")
        sw = w & (R["segment"][:n] == 3) & (R["raw_ok"][:n] > 0) & (R["raw_id"][:n] == head["ids"][j])
        v = np.gradient(R["targets"][:n, j])
        load = -head["signs"][j] * load_of(R["raw"][:n])  # joint frame: the register opposes the drive, in the servo's sign
        bam = list(S["bam_joints"]).index(name)
        sim_tq = S["torque"][:n, bam]
        sweeps.append((name, load[sw & (v > 0)].mean(), load[sw & (v < 0)].mean(), sim_tq[sw & (v > 0)].mean(),
                       sim_tq[sw & (v < 0)].mean(),
                       np.corrcoef(load[sw], sim_tq[sw])[0, 1] if sw.sum() > 5 else np.nan,
                       np.degrees(np.abs(R["q"][:n, j] - S["q"][:n, j])[sw]).mean()))
    print(f"\nslow sweep (15 deg/s){'':2}{'robot load %, going +':>22}{'going -':>9}{'sim torque N m, going +':>25}{'going -':>9}"
          f"{'correlation':>13}{'|q robot - q sim| deg':>23}")
    for name, lp, lm, sp, sm, c, e in sweeps:
        print(f"{name:22}{lp:22.1f}{lm:9.1f}{sp:25.3f}{sm:9.3f}{c:13.2f}{e:23.2f}")
    print("(load: the servo's register 60 as a share of full duty, turned into the joint's frame with robot.json's sign; a "
          "positive correlation means the joint turns the way the model's does)")


if __name__ == "__main__":
    main()
