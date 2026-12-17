"""Torso height above the floor from the servo angles and the IMU's tilt: what the simulator reads as qpos[2].

robot.json "kinematics" holds, for each limb, the chain of bodies from the torso (their offsets, orientations and
joint axes from the MJCF) and the points that can touch the floor (corners of the feet's, hands', torso's collision
boxes and mesh vertices, sphere centres with their radius). The height is the torso origin's height over the lowest
of them, on flat ground."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np


HEIGHT_LIBRARY = Path(__file__).with_name(".cache") / "libheight.so"


def quat_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, angle) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class Kinematics:
    def __init__(self, spec: dict):
        self.chains = []
        for chain in spec["chains"]:
            bodies = [(np.array(b["pos"]), quat_mat(b["quat"]), b["joint"], np.array(b["axis"]) if b["joint"] is not None else None,
                       np.array(b["joint_pos"]) if b["joint"] is not None else None) for b in chain["bodies"]]
            self.chains.append((bodies, np.array(chain["points"]).reshape(-1, 3), np.array(chain["radii"])))
        self._joint_count = 1 + max(
            (joint for bodies, _, _ in self.chains for _, _, joint, _, _ in bodies if joint is not None),
            default=-1,
        )
        self._native_height = self._load_native_height() if self._joint_count and HEIGHT_LIBRARY.is_file() else None

    def _load_native_height(self):
        height = ctypes.CDLL(str(HEIGHT_LIBRARY)).torso_height
        height.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 7
        height.restype = ctypes.c_double

        body_start, point_start = [0], [0]
        body_joints, body_data, point_data = [], [], []
        for bodies, points, radii in self.chains:
            for offset, rotation, joint, axis, pivot in bodies:
                if offset.shape != (3,) or (joint is not None and
                        (type(joint) is not int or joint < 0 or axis.shape != (3,) or pivot.shape != (3,))):
                    raise ValueError("Invalid kinematics link")
                body_joints.append(-1 if joint is None else joint)
                if joint is None:
                    axis = pivot = np.zeros(3)
                else:
                    axis = axis / np.linalg.norm(axis)
                body_data.append(np.concatenate((offset, rotation.T.ravel(), axis, pivot)))
            body_start.append(len(body_joints))
            if radii.shape != (len(points),):
                raise ValueError("Expected one radius per kinematics contact point")
            point_start.append(point_start[-1] + len(points))
            point_data.append(np.column_stack((points, radii)))
        buffers = (
            np.array(body_start, dtype=np.intc),
            np.array(point_start, dtype=np.intc),
            np.array(body_joints, dtype=np.intc),
            np.ascontiguousarray(body_data, dtype=np.float64),
            np.ascontiguousarray(np.concatenate(point_data), dtype=np.float64),
        )
        # data_as keeps each array alive for as long as its pointer is in use.
        pointers = tuple(buffer.ctypes.data_as(ctypes.c_void_p) for buffer in buffers)
        chain_count = len(self.chains)

        def native_height(q, gravity):
            # height() validates the arrays. Passing their addresses avoids ctypes casts
            # on every cycle, and these arguments keep both buffers alive until C returns.
            return height(chain_count, q.ctypes.data, gravity.ctypes.data, *pointers)

        return native_height

    def points(self, q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each chain's contact points in the torso frame, with their radii."""
        out = []
        for bodies, pts, radii in self.chains:
            R, p = np.eye(3), np.zeros(3)
            for pos, Rb, j, axis, jpos in bodies:
                p, R = p + R @ pos, R @ Rb
                if j is not None:
                    Rj = axis_angle(axis, q[j])
                    p, R = p + R @ (jpos - Rj @ jpos), R @ Rj
            out.append((p + pts @ R.T, radii))
        return out

    def height(self, q: np.ndarray, gravity: np.ndarray) -> float:
        """Torso origin over the lowest contact point; gravity is the unit vector down, in the torso frame."""
        if (self._native_height is not None
                and isinstance(q, np.ndarray) and q.ndim == 1 and q.size >= self._joint_count
                and q.dtype == np.float64 and q.flags.c_contiguous and q.flags.aligned
                and isinstance(gravity, np.ndarray) and gravity.shape == (3,)
                and gravity.dtype == np.float64 and gravity.flags.c_contiguous and gravity.flags.aligned):
            return self._native_height(q, gravity)
        down = np.asarray(gravity) / np.linalg.norm(gravity)
        depth = max(float(np.max(pts @ down + radii)) for pts, radii in self.points(q))
        return depth
