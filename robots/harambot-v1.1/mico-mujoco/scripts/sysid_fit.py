"""Fit the simulator's servo to experiment A's log: D term, P gain scale, friction scale and action delay.

The robot's own written targets are replayed through the simulator (on its back, as on the table) and the tested
joint's angle compared step by step over the step and chirp segments. The left limbs are fitted; the right limbs,
which the fit never sees, are the check. Two passes: D term x delay, then P gain x friction about the best.

    PYTHONPATH=.:scripts ../../../.venv/bin/python scripts/sysid_fit.py LOG.npz [--workers 4]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "hardware"))
import sysid_protocol as proto  # noqa: E402

LOG = {}


def load(path):
    real = np.load(path)
    t = real["phase"] == 3
    return {k: real[k][t] for k in real.files if k != "header"}


def errors(params):
    """Per tested joint: rms of (sim - robot) angle over its step and chirp segments [deg], and step overshoot [%]."""
    from sysid_compare import step_metrics
    from sysid_supine_sim import run

    kd, delay, kp, friction = params
    R = LOG["R"]
    S = run(None, delay, report=False, targets=R["targets"], start=R["q"][0], friction=friction,
            config=dict(servo_kd=kd, servo_kp=32 * kp))
    n = min(len(R["joint"]), len(S["joint"]))
    out = {}
    for j in [j for j in dict.fromkeys(R["joint"][:n].tolist()) if j >= 0]:
        w = (R["joint"][:n] == j) & np.isin(R["segment"][:n], (1, 2))
        st = np.flatnonzero((R["joint"][:n] == j) & (R["segment"][:n] == 1))
        st = np.r_[st, np.arange(st[-1] + 1, st[-1] + 15)]
        t = np.arange(n) * proto.DT
        out[proto.JOINTS[j]] = (float(np.degrees(np.sqrt(((S["q"][:n, j] - R["q"][:n, j])[w] ** 2).mean()))),
                                float(step_metrics(t[st], S["targets"][st, j], S["q"][st, j])[2]),
                                float(step_metrics(t[st], R["targets"][st, j], R["q"][st, j])[2]))
    return params, out


def init(path):
    LOG["R"] = load(path)


def score(out, side):
    return float(np.mean([v[0] for k, v in out.items() if k.startswith(side)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "sysid_fit.json")
    a = p.parse_args()
    results = []
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.log,)) as pool:
        def sweep(grid, title):
            got = list(pool.map(errors, grid))
            results.extend(got)
            print(f"\n{title}\n{'D term':>8}{'delay ms':>10}{'P scale':>9}{'friction':>10}{'left rms deg':>14}{'right rms deg':>15}"
                  f"{'overshoot % sim':>17}{'robot':>7}")
            for prm, out in sorted(got, key=lambda g: score(g[1], "left")):
                print(f"{prm[0]:8.3f}{1000 * prm[1]:10.0f}{prm[2]:9.2f}{prm[3]:10.2f}{score(out, 'left'):14.3f}"
                      f"{score(out, 'right'):15.3f}{np.mean([v[1] for v in out.values()]):17.1f}"
                      f"{np.mean([v[2] for v in out.values()]):7.1f}", flush=True)
            return min(got, key=lambda g: score(g[1], "left"))[0]

        best = sweep(list(itertools.product((0.0, 0.02, 0.04, 0.06, 0.09, 0.12), (0.012, 0.014, 0.016, 0.018), (1.0,), (1.0,))),
                     "pass 1: D term x delay")
        best = sweep([(kd, best[1], kp, fr) for kd in (best[0] * 0.75, best[0], best[0] * 1.25)
                      for kp in (0.85, 1.0, 1.15) for fr in (0.6, 1.0, 1.6)], "pass 2: P gain x friction about the best")
    base = next(out for prm, out in results if prm == (0.0, 0.014, 1.0, 1.0))
    fit = next(out for prm, out in results if prm == best)
    print(f"\nbest: D term {best[0]:.3f} duty per rad/s, delay {1000 * best[1]:.0f} ms, P scale {best[2]:.2f}, friction x{best[3]:.2f}")
    print(f"{'joint':22}{'rms deg: P only':>17}{'fitted':>9}{'overshoot %: P only':>21}{'fitted':>9}{'robot':>8}")
    for name in fit:
        print(f"{name:22}{base[name][0]:17.2f}{fit[name][0]:9.2f}{base[name][1]:21.1f}{fit[name][1]:9.1f}{fit[name][2]:8.1f}")
    a.output.write_text(json.dumps(dict(log=a.log.name, best=dict(servo_kd=best[0], delay=best[1], kp_scale=best[2], friction=best[3]),
                                        results=[dict(params=prm, joints=out) for prm, out in results]), indent=1))


if __name__ == "__main__":
    main()
