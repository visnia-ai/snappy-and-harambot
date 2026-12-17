"""The sole's rocking stiffness from the robot's balance log: standing still, the floor's force passes under the
centre of mass, so the model's kinematics give where along the sole the load sits (centre of pressure) for each foot
pitch. A rigid flat foot stays at 0 deg until the load reaches an edge; a soft or curved sole tilts in proportion.

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_foot_rock.py ../out_bus_tests/2026-12-02/sysid_balance_20261202_194146.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sysid_foot_tilt import Feet, proto  # noqa: E402


def samples(path: Path):
    """Per still sample of the test phase: ankle offset, torso lean, mean foot pitch [deg], centre of pressure [mm
    forward of the footprint centres' midpoint, along the floor]."""
    d = np.load(path, allow_pickle=True)
    q, tg, g = d["q"], d["targets"], d["gravity"]
    pose = np.array(json.loads(str(d["header"]))["pose"])
    la, ra = proto.JOINTS.index("left_ankle"), proto.JOINTS.index("right_ankle")
    off = np.round(np.degrees((tg[:, la] - pose[la]) - (tg[:, ra] - pose[ra])) / 2, 1)
    still = (d["phase"] == 3) & (np.degrees(np.linalg.norm(d["gyro"], axis=1)) < 2)
    # still for the 0.5 s before as well
    w = 25
    ok = np.convolve(still, np.ones(w), "full")[: len(still)] >= w
    feet = Feet()
    m, dd = feet.m, feet.d
    sites = [m.site(f"{s}_foot").id for s in ("left", "right")]
    rows = []
    for i in np.flatnonzero(ok)[::5]:
        lean, lf, rf = feet.pitch(q[i], g[i])
        mujoco.mj_comPos(m, dd)
        com = dd.subtree_com[feet.torso]
        mid = dd.site_xpos[sites].mean(0)
        rows.append((off[i], lean, (lf + rf) / 2, -(com[1] - mid[1]) * 1000, (com[2] - mid[2]) * 1000, lf - rf))
    return np.array(rows)


if __name__ == "__main__":
    r = samples(Path(sys.argv[1]))
    print(f"{len(r)} still samples; centre of mass {r[:, 4].mean():.0f} mm above the soles")
    print("ankle offset | n  | torso lean | foot pitch | load point, mm forward | left - right foot")
    for o in np.unique(r[:, 0]):
        s = r[r[:, 0] == o]
        print(f"   {o:+5.1f}     | {len(s):3d} |  {s[:,1].mean():+6.1f}    |  {s[:,2].mean():+6.1f}    |   {s[:,3].mean():+6.1f}  (sd {s[:,3].std():.1f})     |  {s[:,5].mean():+5.1f}")
    a, b = np.polyfit(r[:, 2], r[:, 3], 1)
    res = r[:, 3] - (a * r[:, 2] + b)
    print(f"\nload point = {b:+.1f} mm {a:+.2f} mm per deg of foot pitch (residual sd {res.std():.1f} mm, foot pitch {r[:,2].min():+.1f}..{r[:,2].max():+.1f} deg)")
    print(f"as a rocker: radius {abs(a) * 180 / np.pi:.0f} mm; flat at foot pitch {-b / a:+.1f} deg")
    np.savez(ROOT / "runs" / "sysid_foot_rock.npz", rows=r, slope_mm_per_deg=a, offset_mm=b)
