"""Lean trim (experiment, 2026-12-02): while the robot stands, a slow integrator on the torso's forward lean moves
both ankles (Servos.ankle_bias, unseen by the policy) until the torso is back at its upright angle.

Why: on the robot a poke leaves the torso wherever it was pushed, over about 6 deg (friction and give in the feet
and legs), and the walk policy does not correct a standing lean (its ankle targets stayed within 0.1 deg while the
torso went from +2 to -4.4 deg, harambot_logs/20261202_224855.npz); pokes add up until it falls. In the simulator a
rigid robot always comes back to one angle, so the policy never learned to.

Rates: the torso leans 2 to 4 deg per degree of ankle (measured standing), so GAIN 0.15 deg/s of ankle per degree of
lean error closes the error with a time constant of about 2 s, slow against the policy's own motion."""
from __future__ import annotations

import numpy as np

GAIN = 0.15  # deg/s of ankle per deg of lean error
RATE_MAX = 0.5  # deg/s of ankle
DEAD_BAND = 0.5  # deg of lean: no correction inside it, so it does not hunt across the sticking range
LIMIT = 3.0  # deg of ankle either way
FALLING = 15.0  # deg of lean error: past this the robot is going over or being handled; hold the trim


def forward_lean(gravity: np.ndarray) -> float:
    """Forward lean [deg] from gravity in the torso frame (+x left, -y forward, +z up); sysid_protocol.lean's."""
    return float(np.degrees(np.arctan2(-gravity[1], -gravity[2])))


class LeanTrim:
    def __init__(self, target_deg: float, dt: float, *, gain=GAIN, rate_max=RATE_MAX, dead_band=DEAD_BAND, limit=LIMIT):
        self.target, self.dt = float(target_deg), float(dt)
        self.gain, self.rate_max, self.dead_band, self.limit = gain, rate_max, dead_band, limit
        self.bias = 0.0  # deg, + leans the robot forward

    def step(self, gravity: np.ndarray, standing: bool) -> float:
        """The ankle bias [deg] for this step. Not standing (walking, a skill): the bias is held."""
        error = self.target - forward_lean(gravity)
        if standing and self.dead_band < abs(error) < FALLING:
            rate = float(np.clip(self.gain * error, -self.rate_max, self.rate_max))
            self.bias = float(np.clip(self.bias + rate * self.dt, -self.limit, self.limit))
        return self.bias
