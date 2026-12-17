"""Opt-in Stand experiment. Keep policy smoothing and vary only the IMU correction path."""
from __future__ import annotations

import numpy as np

from mico.hardware_control import robot, studio_control


class SplitStandPose(studio_control.StandPose):
    """Use apply(), then limit_targets() in place of robot.limit_targets(), then wrote().

    A fraction of 0 keeps normal smoothing. A fraction of 1 passes the
    correction immediately, still subject to the same slew and joint limits.
    Pitch affects hips and ankles. Roll affects the hips only.
    """

    balance_law = studio_control.StandPose._balance

    def __init__(self, joints, active, *, pitch, roll):
        super().__init__(joints, active)
        if not (0. <= pitch <= 1. and 0. <= roll <= 1.):
            raise ValueError("Stand balance fractions must be in [0, 1]")
        axes = [(i, share) for _, limb in self.limbs
                for i, share in ((limb[0], roll), (limb[1], pitch), (limb[3], pitch)) if share]
        self.indices = np.array([i for i, _ in axes], dtype=int)
        self.direct = np.array([share for _, share in axes])
        self.low = np.array([self.bounds[i][0] for i in self.indices])
        self.high = np.array([self.bounds[i][1] for i in self.indices])
        self.last_balance = np.zeros(len(self.indices))
        self.balance = None

    def enable(self, enabled):
        super().enable(enabled)
        self.last_balance.fill(0.)
        self.balance = None

    def apply(self, state, previous, desired, *, gyro=None, gravity=None):
        self.balance = None
        return super().apply(state, previous, desired, gyro=gyro, gravity=gravity)

    def _balance(self, target, gravity, projected):
        # Capture only the bounded correction. Crouch and manual pose are
        # already present here. A catch must use the original filter throughout.
        before = target[self.indices]
        self.balance_law(target, gravity, projected)
        if self.recovery is None:
            self.balance = target[self.indices] - before

    def limit_targets(self, previous, desired, *, walk_command, policy_state, reversals=None,
                      upper_step=robot.MAX_STEP, body_step=robot.MAX_STEP):
        result = robot.limit_targets(previous, desired, walk_command=walk_command,
                                     policy_state=policy_state, reversals=reversals,
                                     upper_step=upper_step, body_step=body_step)
        correction, self.balance = self.balance, None
        if (not len(self.indices) or policy_state != "stand" or self.session is None or
                walk_command is None or np.any(walk_command) or correction is None):
            self.last_balance.fill(0.)
            return result
        # Filter the underlying pose from the previous output minus its
        # direct component. Adding the entire correction each tick would
        # double count a held lean. Apply both limits after recombination.
        idx = self.indices
        alpha = robot.WALK_LEG_BLEND
        step = alpha * (desired[idx] - previous[idx])
        step += self.direct * (1. - alpha) * (correction - self.last_balance)
        limit = min(robot.WALK_LEG_MAX_STEP, body_step)
        result[idx] = np.clip(previous[idx] + np.clip(step, -limit, limit), self.low, self.high)
        self.last_balance = correction
        return result
