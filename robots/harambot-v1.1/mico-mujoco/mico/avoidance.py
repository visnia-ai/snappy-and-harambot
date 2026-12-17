"""Short-range steering for combined walking and running on the Studio obstacle course.

A level, torso-mounted virtual depth scan sees only the course's collision layer.
There is no course map, segmentation model, or connection to a physical camera.
"""
import mujoco
import numpy as np

from mico.terrain import BLOCK_GROUP


ANGLES = np.deg2rad(np.arange(-70, 71, 2))
COS, SIN = np.cos(ANGLES), np.sin(ANGLES)
MASK = np.array([i == BLOCK_GROUP for i in range(6)], dtype=np.uint8)


def depth_scan(env):
    """Ranges in metres from right to left in mathematical angle order. A miss returns -1."""
    forward = -env._base_rotation()[:2, 1]
    forward = forward / max(np.linalg.norm(forward), 1e-8)
    x, y = forward
    rays = np.column_stack((x*COS - y*SIN, y*COS + x*SIN, np.zeros_like(SIN)))
    ids = np.empty(len(ANGLES), dtype=np.int32)
    ranges = np.empty(len(ANGLES))
    mujoco.mj_multiRay(env.model, env.data, env.data.qpos[:3], rays.ravel(), MASK, True,
                       -1, ids, ranges, None, len(ANGLES), 3.6)
    return ranges


def open_side(ranges, radius):
    """Prefer the widest visible gap after expanding hits by the robot's half-width."""
    hit = (ranges > 0) & (ranges < 3.6)
    if not hit.any():
        return 0
    delta = ANGLES[:, None] - ANGLES[hit]
    blocked = ((np.abs(np.sin(delta))*ranges[hit] < radius) & (np.cos(delta) > 0)).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, ~blocked, False]))
    if not len(edges):
        return 0
    gaps = edges.reshape(-1, 2)
    start, end = max(gaps, key=lambda pair: pair[1]-pair[0])
    return int(np.sign(ANGLES[start]+ANGLES[end-1]))


class ObstacleSteering:
    """Steer towards the nearer free side. Keep the chosen side until the path clears."""

    def __init__(self):
        self.interventions = 0
        self.reset()

    def reset(self):
        self.side = 0
        self.turn = 0.
        self.clear = 0.
        self.braking = 0.
        self.resume_speed = np.inf

    def command(self, env, requested, can_walk=True):
        speed, lateral, yaw = requested
        if speed <= .01:
            self.reset()
            return requested
        ranges = depth_scan(env)
        forward, left = ranges*COS, ranges*SIN
        # The footprint includes swinging arms and a clearance margin. Ignore blocks
        # outside the intended path, including those on the outside of a tight turn.
        # Leave extra room before resuming Run so torso sway does not immediately
        # put the same block back into the path.
        radius = .25 if speed <= .3 else (.54 if self.side else .32)
        horizon = .52+2.5*speed if speed <= .3 else 3.6
        curvature = yaw / speed
        distance = (2*left - curvature*ranges**2) / (1 + np.hypot(1.-curvature*left, curvature*forward))
        blocked = (forward > 0) & (ranges < horizon) & (np.abs(distance) < radius)
        near = np.inf
        goal = 0.
        if blocked.any():
            self.clear = 0.
            near = ranges[blocked].min()
            cluster = (np.abs(ranges-near) < .18) & (np.abs(distance) < radius+.2)
            if not self.side:
                gap = open_side(ranges, radius) if speed > .3 else 0
                self.side = gap or (-1 if np.mean(distance[cluster]) > 0 else 1)
            goal = self.side
        else:
            self.clear += env.dt
            if self.clear > (.6 if speed > .3 else .2):
                self.side = 0
        # Ramp in and out rather than toggling at the edge of a depth pixel.
        self.turn += float(np.clip(goal - self.turn, -env.dt/.16, env.dt/.16))
        # A run cannot reliably turn tightly enough. Walk the bend, then
        # resume only after the scan stays clear to avoid rapid handovers.
        walking_bend = can_walk and speed > .3 and bool(self.side or self.turn)
        if not self.turn and not walking_bend:
            self.braking = 0.
            if self.resume_speed < speed:
                # Restart at the walking stride boundary and build speed over the next stride.
                if env.cfg.task == "walk" and .06 < env.phase < .94:
                    return np.array([.24, 0., 0.])
                self.resume_speed = min(speed, self.resume_speed + .50*env.dt)
                return np.array([self.resume_speed, lateral, yaw])
            return requested
        self.interventions += 1
        if can_walk and near < .48:
            return np.array([0., 0., self.turn*.5])
        if walking_bend:
            self.resume_speed = .31
            if env.cfg.task == "run" and np.linalg.norm(env.data.qvel[:2]) > .28 and self.braking < .20:
                self.braking += env.dt
                return np.array([.31, 0., 0.])
            return np.array([.24, .04*self.turn, .54*self.turn])
        limit = env.cfg.wz_range[1]
        steer = (1-abs(self.turn))*yaw + self.turn*limit
        side = (1-abs(self.turn))*lateral + self.turn*env.cfg.vy_range[1]
        speed -= max(0., speed-.39)*abs(self.turn)
        return np.array([speed, side, steer])
