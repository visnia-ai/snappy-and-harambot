"""Experiment A, slow sweeps: where each joint's gravity load changes sign, robot against simulator.

Averaging the load going up and going down at the same angle cancels friction; the angle at which that average
crosses zero is where the limb's weight is balanced over the joint, whatever the motor's scale. A difference
between robot and simulator there is an error in the joint's zero (or in the model's mass distribution).
Only joints whose load crosses zero inside the sweep, in both, give a number.

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_zero_check.py LOG.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hardware"))
import sysid_protocol as proto  # noqa: E402
from sysid_compare import load_of  # noqa: E402
from sysid_supine_sim import run  # noqa: E402


def balance(angle, value, direction):
    """(zero-crossing angle [deg] or nan, slope per deg, mean) of the direction-averaged value against angle."""
    bins = np.arange(np.floor(angle.min()), np.ceil(angle.max()) + 1, 2.0)
    mid, avg = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        w = (angle >= a) & (angle < b)
        up, down = value[w & (direction > 0)], value[w & (direction < 0)]
        if len(up) >= 2 and len(down) >= 2:
            mid.append((a + b) / 2)
            avg.append((up.mean() + down.mean()) / 2)
    mid, avg = np.array(mid), np.array(avg)
    slope, offset = np.polyfit(mid, avg, 1)
    zero = -offset / slope
    return (zero if mid.min() - 5 <= zero <= mid.max() + 5 else np.nan), slope, avg.mean()


if __name__ == "__main__":
    real = np.load(sys.argv[1])
    head = json.loads(str(real["header"]))
    t = real["phase"] == 3
    R = {k: real[k][t] for k in real.files if k != "header"}
    joints = [proto.JOINTS[j] for j in dict.fromkeys(R["joint"].tolist()) if j >= 0]
    S = run(joints, 0.014, report=False)
    n = min(len(R["joint"]), len(S["joint"]))
    print(f"{'joint':22}{'sweep deg':>16}{'balance angle deg':>20}{'':>8}{'difference':>12}{'load slope':>14}")
    print(f"{'':22}{'':>16}{'robot':>12}{'sim':>8}{'':>8}{'deg':>12}{'robot / sim':>14}")
    for name in joints:
        j = proto.JOINTS.index(name)
        w = (R["joint"][:n] == j) & (R["segment"][:n] == 3) & (R["raw_ok"][:n] > 0)
        direction = np.sign(np.gradient(R["targets"][:n, j]))
        # the register's sign is the servo's and opposes the drive: joint frame = -sign * load
        load = -head["signs"][j] * load_of(R["raw"][:n])
        torque = S["torque"][:n, list(S["bam_joints"]).index(name)]
        qr, qs = np.degrees(R["q"][:n, j]), np.degrees(S["q"][:n, j])
        zr, sr, _ = balance(qr[w], load[w], direction[w])
        zs, ss, _ = balance(qs[w], torque[w], direction[w])
        print(f"{name:22}{qr[w].min():8.0f}..{qr[w].max():<6.0f}{zr:12.1f}{zs:8.1f}{'':>8}{zr - zs:12.1f}"
              f"{sr / ss if ss else np.nan:14.0f}")
