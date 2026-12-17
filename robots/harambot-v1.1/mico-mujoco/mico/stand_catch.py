"""Hand-assisted recovery from a sudden, large tip in the fitted Stand simulation.

The motion library was fitted in MuJoCo with the 50 Hz command filter and BAM
actuators. Inputs are torso IMU samples only. Keep the experimental motion out
of the physical runtime and nominal training environments.
"""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from mico.env import ACT_JOINTS
from mico.mirror import mirror_action


@lru_cache(maxsize=1)
def _motions():
    data = json.loads(Path(__file__).with_suffix(".json").read_text())
    if data["joints"] != list(ACT_JOINTS):
        raise ValueError("Stand catch joint order does not match the model")
    motions = {}
    for angle, motion in data["motions"].items():
        # Targets go through the ordinary smoothing and step limits. The last
        # interval lets the feet take the load before returning to the policy.
        targets = np.repeat(motion["targets"], motion["ticks"], axis=0)
        sequence = np.tile(data["stand"], (data["duration_ticks"], 1))
        sequence[:len(targets)] = targets
        motions[int(angle)] = sequence
        if int(angle) not in (0, 180):
            motions[-int(angle)] = mirror_action(sequence)
    return motions


# Roll responds less than pitch to the same horizontal load. This ratio
# comes from the first IMU sample across the simulated bearing sweep.
ROLL_SCALE = 2.2


@lru_cache(maxsize=1)
def _graded():
    """Motions for weaker shoves, by strength and bearing, and the IMU samples that tell the strengths apart.

    stand_catch_graded.json: `motions[level]` has one motion per entry of `bearings` (leftward; rightward ones are
    mirrored; one without targets leaves that shove to the ordinary Stand reflex), and `templates` the first three
    disturbed pitch and roll rates of shoves of known strength and bearing that start at several points of a 20 ms
    control step.
    """
    data = json.loads(Path(__file__).with_name("stand_catch_graded.json").read_text())
    if data["joints"] != list(ACT_JOINTS):
        raise ValueError("Graded stand catch joint order does not match the model")
    motions = {}
    for level, row in data["motions"].items():
        for bearing, motion in zip(data["bearings"], row):
            sequence = None
            if motion["ticks"]:
                sequence = np.tile(data["stand"], (data["duration_ticks"], 1))
                targets = np.repeat(motion["targets"], motion["ticks"], axis=0)
                sequence[:len(targets)] = targets
            motions[float(level), bearing] = sequence
            if bearing not in (0, 180):
                motions[float(level), -bearing] = None if sequence is None else mirror_action(sequence)
    templates = data["templates"]
    rates = np.array(templates["rates"], dtype=float)
    rates[:, 1::2] *= ROLL_SCALE
    return dict(levels=sorted({level for level, _ in motions}), motions=motions, rates=rates,
                strength=np.array(templates["strength"]), bearing=np.array(templates["bearing"]))


def recovery_stance():
    """Neutral joint targets shared by the final interval of both hand catches."""
    return _motions()[0][-1].copy()


class StandCatch:
    """Detect the initial angular acceleration, then reach, catch and rise."""

    READY_TICKS = 10
    ROLL_SCALE = ROLL_SCALE

    # TaskConfig.catch_graded: shoves the fitted motions are too strong for get one fitted to their strength.
    WEAKEST = .38  # m/s: a weaker shove is left to the ordinary Stand reflex
    WEAKEST_BACK = 0.  # m/s: the same for a shove from the front (TaskConfig.catch_weakest); 0: WEAKEST
    FULL = 1.31  # m/s: from here the motions fitted at 1.5 m/s

    def __init__(self, graded=False):
        self.motions = _motions()
        self.graded = _graded() if graded else None
        self.reads = 0  # shoves the graded detector has read, and the last one's (strength m/s, bearing degrees)
        self.read = None
        self.reset()

    def reset(self):
        self.quiet = 0
        self.rest = (0., 0.)
        self.onset = None
        self.samples = None
        self.bearing = None
        self.sequence = None  # a graded motion; None: the fitted motion of self.bearing
        self.strength = None  # m/s, the graded detector's estimate
        self.tick = 0

    def _match(self):
        """Strength (m/s) and bearing (degrees, leftward positive) of the nearest recorded shove."""
        graded = self.graded
        seen = np.ravel(self.samples)
        side = -1. if seen[1::2].sum() < 0 else 1.
        seen[1::2] *= side
        nearest = int(np.argmin(((graded["rates"][:, :len(seen)] - seen)**2).sum(axis=1)))
        bearing = float(graded["bearing"][nearest])
        return float(graded["strength"][nearest]), bearing if bearing in (0., 180.) else side * bearing

    def level(self, strength):
        """The library's strength for a shove read as this strong; halfway between two, the stronger."""
        return min(self.graded["levels"], key=lambda k: (round(abs(k - strength), 6), -k))

    def _fitted(self, heading, late):
        self.bearing = min(self.motions, key=lambda k: abs(math.remainder(heading - k, 360)))
        self.tick = late  # a shove confirmed a sample late starts a sample into its motion

    def _grade(self, pitch, roll, gravity):
        """The graded detector. A full shove is confirmed on its second sample, as fitted; any other on its third,
        when the samples tell its strength."""
        if self.samples is None:
            if math.hypot(pitch, roll) < .15 and gravity[2] < -.97:
                self.quiet = min(self.quiet + 1, self.READY_TICKS)
                self.rest = pitch, roll
                return
            ready, self.quiet = self.quiet == self.READY_TICKS, 0
            if not ready:
                return
            self.samples = []
        self.samples.append((pitch - self.rest[0], (roll - self.rest[1]) * self.ROLL_SCALE))
        if len(self.samples) == 2:
            (x, y), (u, v) = self.samples
            initial, now = math.hypot(x, y), math.hypot(u, v)
            if initial >= .44 and now >= max(1.5, 2 * initial) and x * u + y * v >= .9 * initial * now:
                self.strength = self._match()[0]
                if self.strength >= self.FULL:
                    self._fitted(math.degrees(math.atan2(y, x)), 0)
        elif len(self.samples) == 3:
            self.strength, bearing = self._match()
            self.samples = None
            self.reads, self.read = self.reads + 1, (self.strength, bearing)
            if self.strength >= self.FULL:
                self._fitted(bearing, 1)
            elif self.strength >= (self.WEAKEST_BACK or self.WEAKEST if abs(bearing) > 135 else self.WEAKEST):
                self.sequence = self.graded["motions"][self.level(self.strength), int(bearing)]
                if self.sequence is not None:
                    self.bearing = bearing

    def update(self, gyro, gravity, enabled):
        if not enabled or gravity[2] >= -.5:
            self.reset()
            return None
        if self.bearing is None and self.graded is not None:
            self._grade(gyro[0], gyro[1], gravity)
            if self.bearing is None:
                return None
        if self.bearing is None:
            pitch, roll = gyro[:2]
            if self.onset is None:
                if math.hypot(pitch, roll) < .15 and gravity[2] < -.97:
                    self.quiet = min(self.quiet + 1, self.READY_TICKS)
                    self.rest = pitch, roll
                else:
                    first = pitch - self.rest[0], (roll - self.rest[1]) * self.ROLL_SCALE
                    if self.quiet == self.READY_TICKS and math.hypot(*first) >= .44:
                        self.onset = first
                    self.quiet = 0
                return None
            # Confirm a sharp rise in the same direction on the next sample.
            # A slower tilt or a rebound stays with the ordinary Stand reflex.
            x, y = self.onset
            self.onset = None
            u, v = pitch - self.rest[0], (roll - self.rest[1]) * self.ROLL_SCALE
            initial, now = math.hypot(x, y), math.hypot(u, v)
            if now < max(1.5, 2 * initial) or x * u + y * v < .9 * initial * now:
                return None
            # The first sample is less affected by foot slip than the second.
            heading = math.degrees(math.atan2(y, x))
            self.bearing = min(self.motions, key=lambda a: abs(math.remainder(heading - a, 360)))
        sequence = self.motions[self.bearing] if self.sequence is None else self.sequence
        target = sequence[self.tick]
        self.tick += 1
        if self.tick == len(sequence):
            self.reset()
        return target.copy()
