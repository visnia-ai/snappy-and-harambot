"""Learned push response for the fitted Walk controller, local simulation only.

The normal symmetric gait remains in charge until a short IMU and encoder
history indicates a large impact. The recovery head ranks motions using the
estimated direction, gait clock, stance and velocity command at impact.
"""
from collections import deque
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from mico.env import ACT_JOINTS
from mico.stand_catch import recovery_stance

LIMBS = [tuple(ACT_JOINTS.index(f"{side}_{joint}") for joint in
               ("hip_pitch", "ankle", "shoulder_pitch")) for side in ("left", "right")]


@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_suffix(".npz"), allow_pickle=False) as archive:
        weights = dict(archive)
    if list(weights["joints"]) != list(ACT_JOINTS):
        raise ValueError("Walk recovery joint order does not match the model")
    return weights


def _predict(name, features):
    """Two SiLU layers and a linear readout. Use the normalization fitted for each head."""
    data = _weights()
    cap = 5. if name == "sense" else 4.
    x = np.clip((features - data[name + "_mean"]) / data[name + "_std"], -cap, cap)
    for layer in ("0", "2", "4"):
        key = f"{name}_{layer}."
        x = data[key + "weight"] @ x + data[key + "bias"]
        if layer != "4":
            x = x / (1. + np.exp(-x.clip(-80., 80.)))
    return x


class WalkRecovery:
    """A four-sample impact detector and a rate-limited catch followed by a fresh walking ramp."""

    def __init__(self):
        self.history = deque(maxlen=4)
        self.reset()

    def reset(self):
        self.history.clear()
        self.motion = None
        self.tick = 0
        self.strength = 0.
        self.forward = self.left = self.previous_strength = 0.
        self.brace_ticks = 0
        self.heading_error = 0.
        self.realign_ticks = 0

    @property
    def active(self):
        return self.motion is not None

    def observe(self, gyro, gravity, q, dq, previous, command, phase):
        sample = np.concatenate((gyro, gravity[:2], q, dq, previous - q, command,
                                 [math.sin(math.tau * phase), math.cos(math.tau * phase)])).astype(np.float32)
        self.history.append(sample)
        if len(self.history) < self.history.maxlen:
            return
        frames = np.asarray(self.history)
        sensors = frames[:, :-5]
        features = np.concatenate((sensors[1], np.diff(sensors, axis=0).ravel(), sample[-5:]))
        forward, left = _predict("sense", features)
        last, self.strength = self.strength, math.hypot(forward, left)
        # Two consistent forward estimates avoid reflexes from a single
        # heel strike. The brace itself also requires a developing lean.
        if .155 <= self.strength < .72 and forward > .10 and self.forward > .04:
            self.brace_ticks = 14
        # Full impulses need the earliest response. Between the walking brace
        # and a full shove, confirm the direction over one more control cycle.
        strong = self.strength >= 1.06 and last <= .65
        # These motions were fitted from starts within 12 degrees of upright.
        # Outside that envelope a rebound can be mistaken for a second impact.
        intermediate = (gravity[2] <= -math.cos(math.radians(12))
                        and .59 <= self.strength < 1.17 and .32 <= last <= 1.05
                        and self.previous_strength < .24
                        and forward * self.forward + left * self.left > .87 * self.strength * last)
        self.previous_strength, self.forward, self.left = last, forward, left
        if not (strong or intermediate):
            return
        # Encoder transients alone must never initiate a hand catch. Confirm
        # an abrupt change in pitch or roll rate within the observation window.
        if np.max(np.linalg.norm(np.diff(sensors[:, :2], axis=0), axis=1)) < .25:
            return
        # Rank the support motions from the stance at onset and gait clock.
        start = frames[1]
        yaw = math.atan2(left, forward)
        gait = math.atan2(*start[-2:])
        angles = [yaw, 2 * yaw, 4 * yaw, 8 * yaw, gait, 2 * gait]
        inputs = np.concatenate((np.column_stack((np.cos(angles), np.sin(angles))).ravel(),
                                 start[:5], start[-5:-2])).astype(np.float32)
        if strong:
            scores = _predict("policy", inputs)
        else:
            scores = _predict("intermediate", np.append(inputs, np.float32(self.strength)))
        index = int(np.argmax(scores))
        data = _weights()
        self.motion = np.repeat(data["targets"][index], data["ticks"][index], axis=0).astype(float)
        self.tick = 0
        self.brace_ticks = 0
        self.heading_error = 0.
        self.realign_ticks = 0

    def brace(self, target, phase, gyro, gravity):
        """Lengthen the swing step and counterbalance with the arms during a forward tip."""
        if not self.brace_ticks:
            return target
        self.brace_ticks -= 1
        lean = -gravity[1] + .08 * gyro[0]
        weight = min(1., max(0., (lean - .118) * 11.)) * min(1., self.brace_ticks / 5.)
        if not weight:
            return target
        target = target.copy()
        for side, (hip, ankle, shoulder) in enumerate(LIMBS):
            sign = 1 if side == 0 else -1
            stride = -.03 if (side == 0) == (phase < .5) else .06
            target[hip] += sign * weight * (.03 - stride)
            target[ankle] += sign * weight * (-.03 - stride)
            target[shoulder] += sign * weight * .35
        return target

    def track_heading(self, gyro, gravity, dt):
        """Integrate the yaw of body -Y, accounting for torso tilt during hand support."""
        if self.active or self.realign_ticks:
            rate = (-gravity[2] * gyro[2] - gravity[0] * gyro[0]) / max(.3, 1. - gravity[1]**2)
            self.heading_error = math.remainder(self.heading_error + dt * rate, math.tau)

    def steer(self, command):
        if not self.realign_ticks:
            return command
        if command[2] or abs(self.heading_error) < .055:
            self.realign_ticks = 0
            return command
        self.realign_ticks -= 1
        result = command.copy()
        result[2] = -max(-.55, min(.55, 1.6 * self.heading_error))
        return result

    def advance(self, gyro, gravity, dq):
        """Settle on both feet before starting the gait clock again."""
        self.tick += 1
        if self.tick <= len(self.motion):
            return self.motion[self.tick - 1].copy()
        steady = gravity[2] < -.982 and np.linalg.norm(gyro) < .9 and np.mean(abs(dq)) < 1.2
        if (self.tick >= 37 and steady) or self.tick >= 58:
            self.motion = None
            self.history.clear()
            self.strength = 0.
            self.forward = self.left = self.previous_strength = 0.
            self.realign_ticks = 175
        return recovery_stance()
