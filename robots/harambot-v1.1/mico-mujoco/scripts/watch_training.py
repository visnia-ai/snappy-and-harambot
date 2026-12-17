"""Watch every training env live, side by side, while scripts/train.py runs.

    uv run mjpython scripts/watch_training.py runs/<run_name>      # macOS needs mjpython

Each training process writes its robot's pose into runs/<run_name>/stream.bin; this viewer
draws all of them in a grid (no physics here, it only mirrors the poses). Robots wrap around
inside their own cell so you can see them walk. The green arrow shows each robot's current
velocity command; a red ball flashes above a robot when it falls and its episode restarts.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from mico.env import heading_yaw
from mico.model_builder import ASSET_DIR

CROWD_SCENE = """<mujoco model="mico training crowd">
  <option integrator="implicitfast"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="10 10" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="grid"/>
  </worldbody>
</mujoco>
"""


def build_crowd(n: int, spacing: float):
    base = mujoco.MjSpec.from_string(CROWD_SCENE)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    centers = []
    for i in range(n):
        r, c = divmod(i, cols)
        centers.append(((c - (cols - 1) / 2) * spacing, ((rows - 1) / 2 - r) * spacing))
        robot = mujoco.MjSpec.from_file(str(ASSET_DIR / "mico.xml"))
        for key in list(robot.keys):
            robot.delete(key)
        base.attach(robot, frame=base.worldbody.add_frame(), prefix=f"r{i}_")
    model = base.compile()
    adrs = [model.joint(f"r{i}_root").qposadr[0] for i in range(n)]
    return model, np.array(centers), adrs, cols


def wrap(x: float, cell: float) -> float:
    return (x + cell / 2) % cell - cell / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--spacing", type=float, default=0.7, help="grid cell size in metres")
    p.add_argument("--fps", type=float, default=30.0)
    args = p.parse_args()

    meta_path = args.run_dir / "stream.json"
    while not meta_path.exists():
        print(f"waiting for {meta_path} (start scripts/train.py first)...", flush=True)
        time.sleep(2)
    meta = json.loads(meta_path.read_text())
    n, nq, row = meta["n_envs"], meta["nq"], meta["row_size"]
    stream = np.memmap(args.run_dir / "stream.bin", dtype=np.float64, mode="r", shape=(n, row))

    model, centers, adrs, cols = build_crowd(n, args.spacing)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    default_q = data.qpos[adrs[0] : adrs[0] + nq].copy()
    cell = args.spacing * 0.95

    seen_falls = np.zeros(n)
    fall_log: list[float] = []
    last_report = time.time()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.15]
        viewer.cam.distance = args.spacing * cols * 1.1
        viewer.cam.elevation, viewer.cam.azimuth = -35, 120
        while viewer.is_running():
            t0 = time.time()
            snap = np.array(stream)  # one consistent copy of all rows
            for i in range(n):
                q = snap[i, :nq]
                if not np.any(q) or not np.all(np.isfinite(q)):
                    q = default_q
                disp = q.copy()
                disp[0] = centers[i, 0] + wrap(q[0], cell)
                disp[1] = centers[i, 1] + wrap(q[1], cell)
                data.qpos[adrs[i] : adrs[i] + nq] = disp
            mujoco.mj_kinematics(model, data)

            now = time.time()
            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = 0
                for i in range(n):
                    cmd, fall_t = snap[i, nq : nq + 3], snap[i, nq + 4]
                    if fall_t > seen_falls[i]:
                        seen_falls[i] = fall_t
                        fall_log.append(fall_t)
                    torso = model.body(f"r{i}_torso").id
                    R = data.xmat[torso].reshape(3, 3)
                    yaw = heading_yaw(R)
                    fwd, left = np.array([math.cos(yaw), math.sin(yaw), 0]), np.array([-math.sin(yaw), math.cos(yaw), 0])
                    top = data.xpos[torso] + np.array([0, 0, 0.27])
                    vec = (cmd[0] * fwd + cmd[1] * left) * 1.2
                    if np.linalg.norm(vec) > 0.01 and scn.ngeom < scn.maxgeom:
                        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.006, top, top + vec)
                        scn.geoms[scn.ngeom].rgba[:] = [0.2, 0.9, 0.3, 0.9]
                        scn.ngeom += 1
                    if now - fall_t < 1.0 and scn.ngeom < scn.maxgeom:
                        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.02, 0, 0],
                                            top + np.array([0, 0, 0.05]), np.eye(3).flatten(), [1, 0.15, 0.1, 1])
                        scn.ngeom += 1
            viewer.sync()

            if now - last_report > 10:
                recent = [t for t in fall_log if now - t < 60]
                fall_log = recent
                ep_time = snap[:, nq + 3]
                print(f"falls in the last minute: {len(recent):3d}   mean episode time now: {ep_time.mean():5.1f} s",
                      flush=True)
                last_report = now
            time.sleep(max(0.0, 1.0 / args.fps - (time.time() - t0)))


if __name__ == "__main__":
    main()
