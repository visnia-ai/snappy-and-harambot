"""Summarise Snappy's run logs (runtime/logs/run_*.npz), on the Mac (2026-12-15).

    .venv/bin/python robots/crab-hd1910-hang/runtime/analyse_logs.py --fetch denis@snappy.local      # copy, then all
    .venv/bin/python robots/crab-hd1910-hang/runtime/analyse_logs.py logs_pi/run_20261215_14*.npz  # some

Per log: how long, in which modes; frame times; gaps between frames; missed position reads (whole-bus or by joint);
IMU ages and time stale; the supply (the lowest rail and where, the estimated current, what the rail guard cut, and the
supply's resistance fitted from both, with what it means for the next move); the frame marks (read, write, effort ends; since 15 Dec); the events, the counters and the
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


# peak supply current of each move at 7.4 V behind 0.15 ohm, at a 100 % and a 60 % torque limit, lasting 20 ms or more
# (sag_check.py, 2026-12-15: estimates). The policies' own peaks (12-18 A) last 5-15 ms and fell in no supply tried.
MOVE_AMPS = {"crouch get-up": (3.0, 2.2), "flat get-up": (10.5, 7.1), "sit-down": (2.2, 1.8)}


def supply(F, cols, modes):
    """What the log says of the supply: lines of text. The rail: each frame's fresh servo readings, their median."""
    vi = [i for i, x in enumerate(cols) if x.startswith("volt_")]
    if not vi or "amps_est" not in cols:
        return []
    V = np.full(len(F), np.nan)
    fresh = np.isfinite(F[:, vi]).any(1)
    V[fresh] = np.nanmedian(F[fresh][:, vi], axis=1)
    if not fresh.any():
        return []
    m, t = F[:, cols.index("mode")].astype(int), F[:, cols.index("t")]
    amps, cap = F[:, cols.index("amps_est")], F[:, cols.index("torque_cap")]
    k = int(np.nanargmin(V))
    low, best, since = V < 6.6, 0.0, None
    for i in np.flatnonzero(fresh):
        since = (t[i] if since is None else since) if low[i] else None
        best = max(best, 0.0 if since is None else t[i] - since)
    out = [f"   supply: median {np.nanmedian(V):.1f} V, lowest {V[k]:.1f} V at +{t[k] - t[0]:.1f} s in {modes[m[k]]}; under 6.6 V for "
           f"{best * 1000:.0f} ms at most; estimated current p50 {pct(amps, 50)} p99 {pct(amps, 99)} max {pct(amps, 100)} A; torque cap under full in "
           f"{int((cap < 1000).sum())} frames (lowest {cap.min() / 10:.0f} %)"]
    ok = fresh & np.isfinite(amps)
    if ok.sum() > 100 and np.ptp(np.percentile(amps[ok], [2, 98])) > 1.0:
        A = np.c_[np.ones(ok.sum()), -amps[ok]]
        (v0, ohm), *_ = np.linalg.lstsq(A, V[ok], rcond=None)
        res = V[ok] - A @ [v0, ohm]
        err = float(np.sqrt(res.var() / ((amps[ok] - amps[ok].mean()) ** 2).sum()))
        if not 2 * err < ohm < 1.5:
            return out + [f"   supply: no clear drop with the estimated current (fit {ohm:.2f} +-{2 * err:.2f} ohm)"]
        out.append(f"   supply: fits {v0:.2f} V behind {ohm:.2f} +-{2 * err:.2f} ohm (against the estimated current); lowest rail expected: "
                   + ", ".join(f"{k} {v0 - ohm * a:.1f} V ({v0 - ohm * b:.1f} at a 60 % limit)" for k, (a, b) in MOVE_AMPS.items()))
    elif ok.any():
        out.append("   supply: too little change in current to fit its resistance (a hold draws about the same throughout)")
    return out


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
    out += supply(F, cols, modes)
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
    black = dest / "power.txt"
    if not a.logs and black.exists():                    # written through every second: what a brownout leaves
        lines = black.read_text().splitlines()
        print(f"== power.txt: {len(lines)} s with torque on (last 3):", *lines[-3:], sep="\n   ")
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
