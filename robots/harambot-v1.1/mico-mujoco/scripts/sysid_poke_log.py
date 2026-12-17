"""A robot poke-test log (harambot_runtime's .npz, walk policy standing): per disturbance, how far the torso went,
where it was 1 and 3 s later, how much of the lean no encoder saw, and how far the policy moved the leg targets.

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_poke_log.py LOG.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sysid_foot_tilt import Feet, proto  # noqa: E402


def main(path):
    d = np.load(path, allow_pickle=True)
    t, q, tg, g, gy = d["t"] - d["t"][0], d["q"], d["targets"], d["gravity"], d["gyro"]
    feet = Feet()
    r = np.array([feet.pitch(q[i], g[i]) for i in range(len(t))])
    lean, unseen = r[:, 0], r[:, 1:].mean(1)
    pair = lambda a, n: np.degrees(a[:, proto.JOINTS.index("left_" + n)] - a[:, proto.JOINTS.index("right_" + n)]) / 2
    ank, hip, knee = pair(tg, "ankle"), pair(tg, "hip_pitch"), pair(tg, "knee")
    rate = np.degrees(np.linalg.norm(gy, axis=1))
    dt = float(np.median(np.diff(t)))
    w = round(1.0 / dt)
    quiet = np.convolve(rate < 4, np.ones(w), "full")[: len(t)] >= w  # still for the last second
    events, i = [], round(4 / dt)
    while i < len(t) - 5:
        if quiet[i - 1] and rate[i] > 12:
            events.append(i)
            i += round(2.5 / dt)
        else:
            i += 1
    print(f"{Path(path).name}: {t[-1]:.0f} s, {len(events)} disturbances from rest; whole run lean {lean.min():+.1f}..{lean.max():+.1f}")
    print("   t   | lean before | peak    | 1 s    | 3 s    | unseen at peak | ankle tgt | hip tgt | knee tgt  (target change at peak)")
    for i in events:
        b = slice(i - w, i)
        e = slice(i, min(i + round(1.5 / dt), len(t)))
        k = i + int(np.argmax(np.abs(lean[e] - lean[b].mean())))
        at = lambda s: lean[min(i + round(s / dt), len(t) - 1)]
        print(f" {t[i]:5.1f} |   {lean[b].mean():+5.1f}     | {lean[k]:+6.1f}  | {at(1):+5.1f}  | {at(3):+5.1f}  |     {unseen[k] - unseen[b].mean():+5.1f}      |"
              f"  {ank[k] - ank[b].mean():+5.1f}    | {hip[k] - hip[b].mean():+5.1f}   | {knee[k] - knee[b].mean():+5.1f}")
    s = slice(round(4 / dt), None)
    a = np.polyfit(lean[s], ank[s], 1)[0]
    h = np.polyfit(lean[s], hip[s], 1)[0]
    u = np.polyfit(lean[s], unseen[s], 1)[0]
    print(f"over the run: ankle target moves {a:+.2f} deg and hip target {h:+.2f} deg per deg of lean; unseen share of lean {100 * u:.0f} %")


if __name__ == "__main__":
    main(sys.argv[1])
