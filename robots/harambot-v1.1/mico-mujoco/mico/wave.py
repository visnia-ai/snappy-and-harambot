"""Wave: a deterministic right-arm wave played over the standing policy (no policy of its own), like the salute.

The skill controller's "wave" state keeps the walk policy (zero command; posture without one) in charge of balance,
legs, left arm and neck, and blends the right arm's three servo targets (mico.env.MicoWalkEnv.target_override):
- raise, RAISE_S: from the walk policy's own targets to the OUT pose (weight 0 -> 1, smoothstep): the arm raised
  forward and up past vertical (shoulder pitch WAVE_PITCH), turned out to the robot's right (shoulder roll), the elbow a
  little bent, so the hand is up beside the head and well clear of it;
- wave, WAVES x PERIOD_S: the shoulder roll swings between OUT and IN, a raised arm waving side to side in the
  frontal plane, as roll = mid - amp * cos(2 pi t / PERIOD_S): it starts and ends at OUT with no velocity jump;
- lower, LOWER_S: back to the walk policy's targets (weight 1 -> 0).
Both ends of the swing keep the hand box over HEAD_CLEARANCE off the head sphere (tests/test_wave.py checks the
swept range on the model). Only shoulder roll moves during the wave, so the arm's mass swings sideways little: the
roll's 0.5 rad at the arm's raised centre of mass moves the robot's centre of mass about 3 mm (estimate).
"""
from __future__ import annotations

import math

import numpy as np

ARM = ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow")
RAISE_S, PERIOD_S, WAVES, LOWER_S = 0.6, 0.6, 3, 0.6
WAVE_S = PERIOD_S * WAVES
DURATION = RAISE_S + WAVE_S + LOWER_S
WAVE_PITCH = 2.8  # rad: arm raised forward and up past vertical (the salute's 2.80 holds the hand at the temple)
ROLL_OUT, ROLL_IN = -0.75, -0.25  # rad: the swing's ends (negative roll turns the raised arm out to the robot's right)
ELBOW = 0.3  # rad: a slight bend, hand a little back over the shoulder
OUT = np.array([WAVE_PITCH, ROLL_OUT, ELBOW])
IN = np.array([WAVE_PITCH, ROLL_IN, ELBOW])
HEAD_CLEARANCE = 0.02  # m: the hand box stays at least this far off the head sphere over the whole swing


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def weight(t: float) -> float:
    """Blend weight of the wave pose at t seconds into the wave (0 before and after)."""
    if t < RAISE_S:
        return smooth(t / RAISE_S)
    if t < RAISE_S + WAVE_S:
        return 1.0
    return 1.0 - smooth((t - RAISE_S - WAVE_S) / LOWER_S)


def swing(t: float) -> float:
    """Where the hand is between OUT (0) and IN (1) at t seconds into the wave."""
    if t <= RAISE_S or t >= RAISE_S + WAVE_S:
        return 0.0
    return 0.5 - 0.5 * math.cos(2 * math.pi * (t - RAISE_S) / PERIOD_S)


def pose_at(t: float) -> np.ndarray:
    """The arm's wave pose at t seconds (blended over the walk policy's targets with weight(t))."""
    return OUT + swing(t) * (IN - OUT)


def act_indices(act_joints) -> np.ndarray:
    """Indices of the wave's arm joints in the env's servo target vector."""
    return np.array([list(act_joints).index(n) for n in ARM])
