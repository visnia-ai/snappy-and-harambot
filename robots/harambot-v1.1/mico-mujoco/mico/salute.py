"""Salute: a deterministic right-arm motion played over the standing policy (no policy of its own).

The skill controller's "salute" state keeps the walk policy (zero command) in charge of balance, legs, left arm and
neck, and blends the right arm's three servo targets towards the salute pose: the right hand (its collision box) at the
right temple, just clear of the head. (A bent-elbow salute at the brow is out of reach: the right shoulder is 128 mm
below the head's centre and the arm, shoulder to hand, about 134 mm long, so the highest the hand gets beside the head
is about 14 mm over its centre, with the arm raised forward and nearly straight; measured on the 2026-11-04 model.)
After the hold the salute is "thrown": over THROW_S the hand moves THROW_OFFSET out from the temple (to the robot's
right and a little forward), and the arm lowers from there. The blend weight rises over RAISE_S, holds through HOLD_S
and THROW_S and falls over LOWER_S (smoothstep), so the arm leaves and rejoins the walk policy's own targets without a
jump. Both poses are solved once per model from walk_ready by least squares, inside the joint limits, with the hand
kept HEAD_CLEARANCE off the head.
"""
from __future__ import annotations

import math
from functools import lru_cache

import mujoco
import numpy as np

ARM = ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow")
RAISE_S, HOLD_S, THROW_S, LOWER_S = 0.5, 1.0, 0.3, 0.55  # was 0.8, 1.5, 0.35, 0.8 (3.45 s) until 2026-11-06
DURATION = RAISE_S + HOLD_S + THROW_S + LOWER_S
# The temple target, from the head's centre in walk_ready (world axes: +x the robot's left, -y forward, z up): beside
# the right of the head, a little forward of its centre and a little above it.
TEMPLE_OFFSET = np.array([-0.085, -0.02, 0.010])
# The throw: from the temple target, out to the robot's right and a little forward, at the same height.
THROW_OFFSET = np.array([-0.06, -0.03, 0.0])
HEAD_CLEARANCE = 0.006  # m between the hand box and the head sphere


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def weight(t: float) -> float:
    """Blend weight of the salute pose at t seconds into the salute (0 before and after)."""
    if t < RAISE_S:
        return smooth(t / RAISE_S)
    if t < RAISE_S + HOLD_S + THROW_S:
        return 1.0
    return 1.0 - smooth((t - RAISE_S - HOLD_S - THROW_S) / LOWER_S)


def throw(t: float) -> float:
    """How far the hand has gone from the temple pose to the thrown pose (0 to 1) at t seconds into the salute."""
    return smooth((t - RAISE_S - HOLD_S) / THROW_S)


def pose_at(t: float, temple: np.ndarray, thrown: np.ndarray) -> np.ndarray:
    """The arm's salute pose at t seconds (blended over the walk policy's targets with weight(t))."""
    return temple + throw(t) * (thrown - temple)


def _hand_head(m, d, hand, head):
    """(hand centre, its half-extent towards the head, head centre, head radius) at the current kinematics."""
    c, r = d.geom_xpos[head].copy(), float(m.geom_size[head][0])
    p = d.geom_xpos[hand].copy()
    R = d.geom_xmat[hand].reshape(3, 3)
    u = (c - p) / max(np.linalg.norm(c - p), 1e-9)
    reach = float(np.abs(R.T @ u) @ m.geom_size[hand])
    return p, reach, c, r


def _least_squares(residual, x0, lo, hi, iterations=200):
    """Damped Gauss-Newton within box bounds, with a forward-difference Jacobian (3 unknowns: no scipy needed)."""
    x, lam = np.clip(np.asarray(x0, dtype=float), lo, hi), 1e-2
    r = residual(x)
    for _ in range(iterations):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            dx = np.zeros_like(x)
            dx[k] = 1e-5
            J[:, k] = (residual(x + dx) - r) / 1e-5
        step = np.linalg.solve(J.T @ J + lam * np.eye(len(x)), -J.T @ r)
        trial = np.clip(x + step, lo, hi)
        rt = residual(trial)
        if rt @ rt < r @ r:
            x, r, lam = trial, rt, max(lam / 3, 1e-7)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam *= 4
            if lam > 1e6:
                break
    return x, float(r @ r)


@lru_cache(maxsize=4)
def _solve(xml_key: int, m: mujoco.MjModel, home: tuple, offset: tuple = tuple(TEMPLE_OFFSET),
           seeds: tuple = ((2.9, 0.1, 0.2), (2.7, 0.0, 0.5), (3.0, 0.3, -0.2), (2.5, -0.2, 0.8))) -> tuple:
    d = mujoco.MjData(m)
    home = np.array(home)
    joints = [m.joint(n) for n in ARM]
    adr = np.array([j.qposadr[0] for j in joints])
    lo, hi = np.array([j.range for j in joints]).T
    hand, head = m.geom("right_hand_collision").id, m.geom("head_collision").id
    d.qpos[:] = home
    mujoco.mj_kinematics(m, d)
    c0 = d.geom_xpos[head].copy()
    target = c0 + np.array(offset)

    def residual(x):
        d.qpos[:] = home
        d.qpos[adr] = x
        mujoco.mj_kinematics(m, d)
        p, reach, c, r = _hand_head(m, d, hand, head)
        gap = np.linalg.norm(p - c) - reach - r
        return np.r_[(p - target) * 100, 30 * max(0.0, HEAD_CLEARANCE - gap) * 100]

    best = None
    for seed in seeds:
        x, cost = _least_squares(residual, np.clip(seed, lo + 1e-3, hi - 1e-3), lo, hi)
        if best is None or cost < best[1]:
            best = (x, cost)
    d.qpos[:] = home
    d.qpos[adr] = best[0]
    mujoco.mj_kinematics(m, d)
    p, reach, c, r = _hand_head(m, d, hand, head)
    return tuple(best[0]), float(np.linalg.norm(p - target)), float(np.linalg.norm(p - c) - reach - r)


def salute_pose(model: mujoco.MjModel, home: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(right-arm servo angles of the salute, hand distance to the temple target in m, hand-head gap in m)."""
    pose, miss, gap = _solve(id(model), model, tuple(np.asarray(home, dtype=float)))
    return np.array(pose), miss, gap


def thrown_pose(model: mujoco.MjModel, home: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(right-arm servo angles at the end of the throw, hand distance to its target in m, hand-head gap in m), solved
    from the temple pose so the arm takes the nearest way out."""
    temple = salute_pose(model, home)[0]
    seeds = (tuple(temple), tuple(temple + [0, -0.4, 0]), tuple(temple + [0, 0.4, 0]), tuple(temple + [-0.3, 0, 0.3]))
    pose, miss, gap = _solve(id(model), model, tuple(np.asarray(home, dtype=float)), tuple(TEMPLE_OFFSET + THROW_OFFSET), seeds)
    return np.array(pose), miss, gap


def act_indices(act_joints) -> np.ndarray:
    """Indices of the salute's arm joints in the env's servo target vector."""
    return np.array([list(act_joints).index(n) for n in ARM])
