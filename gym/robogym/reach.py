"""A claw's reach to a point it is shown, as a table: joint angles over a grid of points in the base's frame, solved
once by inverse kinematics on the robot's own model and cached (starts.pose_bank), then interpolated (trilinear) for
any point inside the grid, on the environment's arrays. grasp-seek's take stage follows it to where the camera sees the
item ([stages.reach], robogym/tasks.py); on the robot the same table, or the same solve, runs on the Pi.

The solve: the chosen joints (an arm's J0-J3) moved from a reference pose so that a site (the claw's grip point) lands
on the point, keeping the site's body turned as in the reference pose (its x and the jaws' axis, priced at
`turn_weight` m per unit of direction error, as a position error would be), and staying near the reference pose
(`rest_weight`); Gauss-Newton with a finite-difference Jacobian, the joints held in their ranges."""

from __future__ import annotations

import numpy as np

from .robot import Robot


def solve_reach(robot: Robot, joints: list[str], site: str, ref: np.ndarray, points: np.ndarray, axis: np.ndarray,
                turn_weight: float = 0.02, rest_weight: float = 0.002, iterations: int = 60,
                bounds: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """(len(points), len(joints) + 1): each point's joint angles and the position error left (m). `ref` is the whole
    pose (robot.joints order) the others hold; `axis` the jaws' direction in the site body's frame."""
    import mujoco

    m = robot.model
    d = mujoco.MjData(m)
    k = [robot.joints.index(j) for j in joints]
    lo, hi = (robot.limits[k, 0], robot.limits[k, 1]) if bounds is None else (bounds[0][k], bounds[1][k])
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    body = m.site_bodyid[sid]
    b = robot.base_qpos

    def put(q):
        d.qpos[:] = robot.settled_qpos
        d.qpos[b:b + 7] = [0, 0, 0, 1, 0, 0, 0]                # the base at the origin, level: its frame is the world's
        full = ref.copy()
        full[k] = q
        d.qpos[robot.qpos_adr] = full
        mujoco.mj_kinematics(m, d)
        R = d.xmat[body].reshape(3, 3)
        return d.site_xpos[sid].copy(), R[:, 0].copy(), R @ axis

    q0 = ref[k].copy()
    _, x0, a0 = put(q0)

    def residual(q, t):
        p, x, a = put(q)
        return np.concatenate([p - t, turn_weight * (x - x0), turn_weight * (a - a0), rest_weight * (q - q0)])

    centre, _, _ = put(q0)
    order = np.argsort(np.linalg.norm(points - centre, axis=1))   # out from the reference pose's own point
    out = np.zeros((len(points), len(k) + 1))
    done = np.zeros(len(points), bool)
    def descend(q, t):
        for _ in range(iterations):
            r = residual(q, t)
            J = np.zeros((len(r), len(k)))
            for c in range(len(k)):
                dq = np.zeros(len(k))
                dq[c] = 1e-4
                J[:, c] = (residual(q + dq, t) - r) / 1e-4
            step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(len(k)), -J.T @ r)
            q = np.clip(q + np.clip(step, -0.2, 0.2), lo, hi)
            if np.abs(step).max() < 1e-6:
                break
        return q, float((residual(q, t) ** 2).sum())

    for i in order:
        seeds = [q0.copy()]                                      # from the reference pose, and from the nearest
        if done.any():                                           # point already solved (a smooth table)
            j = np.flatnonzero(done)[np.argmin(np.linalg.norm(points[done] - points[i], axis=1))]
            seeds.insert(0, out[j, :-1].copy())
        q = min((descend(s0, points[i]) for s0 in seeds), key=lambda qc: qc[1])[0]
        out[i, :-1] = q
        out[i, -1] = np.linalg.norm(put(q)[0] - points[i])
        done[i] = True
    return out


class ReachTable:
    """Joint angles (B, k) for points (B, 3) in the base's frame, trilinear over the grid (lo, hi, shape), points
    outside it clamped to it; `table` (prod(shape), k) in C order over (x, y, z)."""

    def __init__(self, X, table: np.ndarray, lo, hi, shape):
        self.X, self.shape = X, tuple(int(n) for n in shape)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.grid = X.asarray(np.asarray(table, float).reshape(*self.shape, -1))
        self.lo_t, self.step_t = X.asarray(self.lo), X.asarray((self.hi - self.lo) / (np.array(self.shape) - 1))

    def __call__(self, p):
        X, (nx, ny, nz) = self.X, self.shape
        f = (p - self.lo_t) / self.step_t
        fx = X.clip(f[:, 0], 0.0, nx - 1.0)
        fy = X.clip(f[:, 1], 0.0, ny - 1.0)
        fz = X.clip(f[:, 2], 0.0, nz - 1.0)
        # the cell's lower corner, the last cell's for a point on the far face (its fraction then 1)
        ix, iy, iz = X.to_int(X.clip(fx, 0.0, nx - 2.0)), X.to_int(X.clip(fy, 0.0, ny - 2.0)), X.to_int(X.clip(fz, 0.0, nz - 2.0))
        ax, ay, az = (fx - X.float_(ix))[:, None], (fy - X.float_(iy))[:, None], (fz - X.float_(iz))[:, None]
        G = self.grid
        out = 0.0
        for dx, wx in ((0, 1 - ax), (1, ax)):
            for dy, wy in ((0, 1 - ay), (1, ay)):
                for dz, wz in ((0, 1 - az), (1, az)):
                    out = out + wx * wy * wz * G[ix + dx, iy + dy, iz + dz]
        return out


def make_reach_table(robot: Robot, joints: list[str], site: str, ref: list[float], axis: list[float], lo: list[float],
                     hi: list[float], shape: list[int], turn_weight: float, bounds_lo: list[float],
                     bounds_hi: list[float]) -> np.ndarray:
    """solve_reach over the grid lo..hi (shape points a side, C order over x, y, z), for starts.pose_bank (cached by
    the robot's physics and these arguments): (prod(shape), len(joints) + 1)."""
    axes = [np.linspace(a, b, int(n)) for a, b, n in zip(lo, hi, shape)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return solve_reach(robot, joints, site, np.asarray(ref, float), points, np.asarray(axis, float),
                       turn_weight=turn_weight, rest_weight=turn_weight / 10,
                       bounds=(np.asarray(bounds_lo, float), np.asarray(bounds_hi, float)))
