"""Where the robot's lean comes from: for a robot log (joint angles and the IMU's gravity) the model's kinematics
give each foot's pitch against the floor. A foot flat on the floor reads 0 whatever the joints do; what is left is
the foot rocking on its sole plus whatever the encoders do not see (horn play, flex, zero and IMU mounting errors,
which are constant).

    PYTHONPATH=. ../../../.venv/bin/python scripts/sysid_foot_tilt.py LOG.npz [--balance | --from S --to S --every S]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hardware"))
import sysid_protocol as proto  # noqa: E402


class Feet:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "mico" / "assets" / "scene.xml"))
        self.d = mujoco.MjData(self.m)
        self.adr = np.array([self.m.joint(j).qposadr[0] for j in proto.JOINTS])
        self.feet = [self.m.body(f"{s}_foot").id for s in ("left", "right")]
        self.torso = self.m.body("torso").id

    def pitch(self, q: np.ndarray, gravity: np.ndarray) -> tuple[float, float, float]:
        """(torso lean, left foot pitch, right foot pitch), deg, + is forward / toes down."""
        z = -gravity / np.linalg.norm(gravity)  # world up in the torso frame = row 2 of world-from-torso
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        rot = np.array([x, np.cross(z, x), z])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        self.d.qpos[:] = self.m.qpos0
        self.d.qpos[3:7] = quat
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        out = [proto.lean(-self.d.xmat[b].reshape(3, 3)[2])[0] for b in (self.torso, *self.feet)]
        return tuple(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--balance", action="store_true", help="a sysid_balance log: one row per ankle offset")
    p.add_argument("--from", dest="t0", type=float, default=0.0)
    p.add_argument("--to", dest="t1", type=float, default=1e9)
    p.add_argument("--every", type=float, default=0.5)
    a = p.parse_args()
    d = np.load(a.log, allow_pickle=True)
    t, q, tg, g = d["t"] - d["t"][0], d["q"], d["targets"], d["gravity"]
    feet = Feet()
    la, ra = proto.JOINTS.index("left_ankle"), proto.JOINTS.index("right_ankle")
    if a.balance:
        pose = np.array(json.loads(str(d["header"]))["pose"])
        off = np.round(np.degrees((tg[:, la] - pose[la]) - (tg[:, ra] - pose[ra])) / 2, 1)
        test = d["phase"] == 3
        gyro = np.degrees(np.linalg.norm(d["gyro"], axis=1))
        print("ankle offset | samples | torso lean | left foot | right foot   (still samples only, deg)")
        for o in np.unique(off[test]):
            m = test & (off == o) & (gyro < 3)
            idx = np.flatnonzero(m)
            idx = idx[idx >= np.flatnonzero(test & (off == o))[0] + 25]  # 0.5 s after the step
            if len(idx) < 10:
                continue
            r = np.array([feet.pitch(q[i], g[i]) for i in idx[:: max(1, len(idx) // 40)]])
            print(f"   {o:+5.1f}     | {len(idx):5d}   |  {r[:,0].mean():+6.1f}    |  {r[:,1].mean():+6.1f}   |  {r[:,2].mean():+6.1f}")
    else:
        step = max(1, round(a.every / np.median(np.diff(t))))
        print("    t   | torso lean | left foot | right foot | ankle read (pair)")
        for i in range(0, len(t), step):
            if a.t0 <= t[i] <= a.t1:
                r = feet.pitch(q[i], g[i])
                print(f" {t[i]:6.1f} |  {r[0]:+6.1f}    |  {r[1]:+6.1f}   |  {r[2]:+6.1f}    |  {np.degrees(q[i, la] - q[i, ra]) / 2:+6.1f}")


if __name__ == "__main__":
    main()
