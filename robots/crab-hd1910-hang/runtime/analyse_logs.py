"""Summarise Snappy's run logs (runtime/logs/run_*.npz), on the Mac (2026-12-15).

    .venv/bin/python robots/crab-hd1910-hang/runtime/analyse_logs.py --fetch snappy.local           # copy, then all
    .venv/bin/python robots/crab-hd1910-hang/runtime/analyse_logs.py logs_pi/run_20261215_14*.npz  # some

Per log: how long, in which modes; frame times; gaps between frames; missed position reads (whole-bus or by joint);
IMU ages and time stale; the frame marks (read, write, effort ends; since 15 Dec); the events, the counters and the
watchdog's stall records (since 15 Dec), so each torque-off or hold can be put down to its cause.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return round(float(np.percentile(a, q)), 1) if len(a) else None


def summarise(path: Path) -> str:
    d = np.load(path, allow_pickle=False)
    F, cols = d["frames"], list(d["columns"])
    c = lambda name: F[:, cols.index(name)] if name in cols else None      # noqa: E731
    modes = list(d["modes"])
    t = c("t")
    out = [f"== {path.name}: {len(F)} frames, {t[-1] - t[0]:.1f} s" if len(F) else f"== {path.name}: empty"]
    if not len(F):
        return "\n".join(out)
    m = c("mode").astype(int)
    out.append("   modes: " + ", ".join(f"{modes[k]} {np.mean(m == k) * 100:.0f} %" for k in np.unique(m)))
    gaps = np.diff(t) * 1000
    big = np.flatnonzero(gaps > 40)
    out.append(f"   frame_ms p50 {pct(c('frame_ms'), 50)} p99 {pct(c('frame_ms'), 99)} max {pct(c('frame_ms'), 100)}; "
               f"gaps >40 ms: {len(big)}" + (f", largest {gaps.max():.0f} ms at +{t[big[gaps[big].argmax()]] - t[0]:.1f} s"
                                             if len(big) else ""))
    inv = c("invalid_positions")
    if inv is not None:
        n = F.shape[0]
        joints = [x[2:] for x in cols if x.startswith("q_")]
        whole = int((inv >= len(joints)).sum())
        out.append(f"   frames with missed positions: {int((inv > 0).sum())} of {n} (whole-bus {whole}); "
                   f"retries in {int((c('retries') > 0).sum())} frames")
        mm = c("missing_mask")
        if mm is not None and (mm > 0).any():
            from collections import Counter
            pats = Counter()
            for v in mm[mm > 0].astype(np.int64):
                gone = [joints[i].removesuffix("_joint") for i in range(len(joints)) if v >> i & 1]
                pats["all" if len(gone) == len(joints) else ",".join(gone)] += 1
            out.append(f"   missed together (read order: joints' order): {dict(pats.most_common(6))}")
    ag = np.maximum(c("age_gyro_s"), c("age_gravity_s"))
    out.append(f"   IMU age p99 {pct(ag, 99)} max {pct(ag, 100)} s; over 0.1 s in {np.mean(ag > 0.1) * 100:.1f} % of frames")
    if "read_ms" in cols:
        out.append(f"   marks: read end p50 {pct(c('read_ms'), 50)} p99 {pct(c('read_ms'), 99)}; last write p50 "
                   f"{pct(c('write_ms'), 50)} p99 {pct(c('write_ms'), 99)}; effort end p99 {pct(c('effort_ms'), 99)} ms")
        out.append(f"   bus errors +{int(np.nanmax(c('bus_errors')) - np.nanmin(c('bus_errors')))}, IMU bad reads "
                   f"+{int(np.nanmax(c('imu_bad_reads')) - np.nanmin(c('imu_bad_reads')))}, ridden misses "
                   f"+{int(np.nanmax(c('ridden_misses')) - np.nanmin(c('ridden_misses')))}; fault held in "
                   f"{int(c('fault').sum())} frames, IMU wait in {int(c('imu_stale').sum())}")
    tl = c("torque_limit")
    if tl is not None:
        out.append(f"   torque limits: {sorted(set(int(x) for x in tl))}")
    if "counts" in d.files:
        out.append(f"   counts: {d['counts']}")
    if "events" in d.files:
        out += [f"   event: {e}" for e in d["events"][-12:]]
    if "stalls" in d.files:
        for s in d["stalls"][-5:]:
            r = json.loads(str(s))
            ctl = r.get("stacks", {}).get("control", [])
            out.append(f"   stall {r['t']} {r['what']} {r['ms']} ms: control at {ctl[-1] if ctl else '-'}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", type=Path)
    ap.add_argument("--fetch", metavar="USER@HOST", help="copy the Pi's logs (and stalls.txt, diag_*.json) first")
    ap.add_argument("--last", type=int, default=10, help="with no files given: the newest N logs")
    a = ap.parse_args()
    dest = HERE / "logs_pi"
    if a.fetch:
        dest.mkdir(exist_ok=True)
        subprocess.run(["rsync", "-a", f"{a.fetch}:snappy-runtime/logs/", f"{dest}/"], check=True)
        subprocess.run(["rsync", "-a", f"{a.fetch}:snappy-server.log", f"{dest}/"], check=False)
    files = a.logs or sorted(dest.glob("run_*.npz"))[-a.last:]
    if not files:
        sys.exit("no logs (give files, or --fetch user@host)")
    for f in files:
        try:
            print(summarise(f))
        except Exception as e:  # noqa: BLE001
            print(f"== {f.name}: unreadable ({e})")
    stalls = dest / "stalls.txt"
    if not a.logs and stalls.exists():
        print(f"== stalls.txt: {len(stalls.read_text().splitlines())} records (newest last)")
        for line in stalls.read_text().splitlines()[-5:]:
            r = json.loads(line)
            print(f"   {r['t']} {r['what']} {r['ms']} ms, mode {r.get('mode')}: "
                  + "; ".join(f"{k}: {v[-1]}" for k, v in r.get("stacks", {}).items() if v))
    for j in sorted(dest.glob("diag_*.json"))[-1:] if not a.logs else []:
        print(f"== {j.name}: see runtime/diag.py's summary (json kept)")


if __name__ == "__main__":
    main()
