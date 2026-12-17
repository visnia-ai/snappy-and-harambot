"""Stand's answer to a push, and the rise's reversal hold, as the fitted simulator runs them.

The simulator's code is mico-mujoco/mico/skills.py (_push_walk), mico/stand_catch.py (the graded detector) and
mico/hardware_control.py (the hold); tests/test_runtime_shove.py there holds the two together. The numbers were
chosen on simulated pushes (mico-mujoco/runs/stress_20261213/RESULTS.md, section 10). The strength templates are
simulated IMU samples: on the robot the reading is unverified until pushes are logged.
The simulator's hand catch is not here, so a shove of any strength at or over PUSH_WALK's first entry is walked off.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

BRACE_RATE = .6  # rad/s: StandPose swings the arms from this tip rate while this module answers pushes
STAND_CROUCH = .3  # rad of extra knee flexion in Stand (StandPose.CROUCH): the centre of mass 5 mm lower (simulated)
# (m/s, gain, s, rest s, sideways gain, max s, calm rad/s, m/s, m/s, s): mico.env.TaskConfig.stand_push_walk
PUSH_WALK = (.325, .6, .6, .6, 1., 2., .3, .1, .26, 1.5)
RUN_PUSH_SPEED = .45  # m/s: the fastest run that answers a shove from behind
RISE_HOLD = (("fours_up", ("ankle", "knee", "hip_pitch"), .035),)  # mico.env.TaskConfig.state_hold
ROLL_SCALE = 2.2  # roll answers a load less than pitch does (mico/stand_catch.py)


class ShoveReader:
    """Strength (m/s) and bearing (degrees, leftward positive, 0: pushed forward) of a shove in a settled Stand,
    from its first three disturbed IMU samples against recorded ones."""

    READY_TICKS = 10

    def __init__(self, templates=None):
        data = templates or json.loads(Path(__file__).with_name("shove_templates.json").read_text())
        self.rates = np.array(data["rates"], dtype=float)
        self.rates[:, 1::2] *= ROLL_SCALE
        self.strength, self.bearing = np.array(data["strength"], dtype=float), np.array(data["bearing"], dtype=float)
        self.reset()

    def reset(self):
        self.quiet = 0
        self.rest = (0., 0.)
        self.samples = None

    def update(self, gyro, gravity, enabled):
        """One 50 Hz sample; (strength, bearing) on the third sample of a shove, else None."""
        if not enabled or gravity[2] >= -.5:
            self.reset()
            return None
        pitch, roll = float(gyro[0]), float(gyro[1])
        if self.samples is None:
            if math.hypot(pitch, roll) < .15 and gravity[2] < -.97:
                self.quiet = min(self.quiet + 1, self.READY_TICKS)
                self.rest = pitch, roll
                return None
            ready, self.quiet = self.quiet == self.READY_TICKS, 0
            if not ready:
                return None
            self.samples = []
        self.samples.append((pitch - self.rest[0], (roll - self.rest[1]) * ROLL_SCALE))
        if len(self.samples) < 3:
            return None
        seen = np.ravel(self.samples)
        self.samples = None
        side = -1. if seen[1::2].sum() < 0 else 1.
        seen[1::2] *= side
        nearest = int(np.argmin(((self.rates[:, :len(seen)] - seen)**2).sum(axis=1)))
        bearing = float(self.bearing[nearest])
        return float(self.strength[nearest]), bearing if bearing in (0., 180.) else side * bearing


class PushWalk:
    """Answer a single shove in a neutral Stand by walking (or, from behind, running) the way it sends the torso."""

    def __init__(self, dt, options=PUSH_WALK, reader=None):
        self.dt, self.options = dt, options
        self.reader = reader or ShoveReader()
        self.stepping = None  # [control steps done, the command given]
        self.rest = 0
        self.time, self.read_at = 0., -math.inf
        self.last = None  # (time, strength, bearing, command or None) of the last shove read, for the log

    def step(self, ctl, gyro, gravity, neutral) -> bool:
        """Call once per control step, before the controller's. `neutral`: a settled Stand with no command, gesture,
        wave or timing hold. True on the step the walk ends: the caller releases the arms as after any walk."""
        weakest, gain, seconds, rest, side, longest, calm, side_forward, run_from, alone = self.options
        self.time += self.dt
        if self.stepping is not None:
            self.reader.reset()
            done, command = self.stepping
            if not np.array_equal(ctl.command, command) or ctl.state not in ("stand", "walk", "run"):
                self.stepping = None  # another request took over
                return False
            self.stepping[0] = done = done + 1
            going = ctl.state != "run" and (math.hypot(gyro[0], gyro[1]) >= calm or gravity[2] > -.97)
            if done >= round(longest / self.dt) or (done >= round(seconds / self.dt) and not going):
                self.stepping = None
                self.rest = round(rest / self.dt)
                walked = ctl.state == "walk"
                ctl.set_command(np.zeros(3))
                return walked and ctl.state == "stand"
            return False
        self.rest = max(0, self.rest - 1)
        read = self.reader.update(gyro, gravity, neutral and ctl.state == "stand" and not np.any(ctl.command))
        if read is None:
            return False
        since, self.read_at = self.time - self.read_at, self.time
        strength, bearing = read
        self.last = (round(self.time, 2), strength, bearing, None)
        if (self.rest or getattr(ctl, "run_stopping", False) or gravity[2] > -.85 or "walk" not in ctl.tasks
                or strength < weakest or since < alone):
            return False  # too weak, or one of a series of pushes: the standing reflex's
        walk = ctl.tasks["walk"]
        speed, angle = gain * strength, math.radians(bearing)
        command = np.array([np.clip(speed * math.cos(angle), *walk.vx_range),
                            np.clip(side * speed * math.sin(angle), *walk.vy_range), 0.])
        if run_from and speed * math.cos(angle) > run_from and "run" in ctl.tasks:
            command[0] = min(RUN_PUSH_SPEED, speed * math.cos(angle) + .1)
        elif abs(command[0]) < .05:
            command[0] = side_forward
        ctl.set_command(command)
        if ctl.state in ("walk", "run"):
            # The falling side's foot swings first: the gait clock has the right foot in the air in its first half.
            ctl.current.phase = .5 if bearing > 0 else 0.
            self.stepping = [0, ctl.command.copy()]
            self.last = (*self.last[:3], tuple(float(v) for v in ctl.command))
        return False


class ReversalHold:
    """In the named states a reversal of a written target waits until it is larger than its band; a move the way the
    last one went is written at once and in full."""

    def __init__(self, joints, holds=RISE_HOLD):
        names = [j.get("name", "") for j in joints]  # a bench robot.json without names holds nothing
        self.bands = {}
        for state, parts, band in holds:
            wait = self.bands.setdefault(state, np.zeros(len(names)))
            wait[[i for i, name in enumerate(names) if name.endswith(parts)]] = band
        self.heading = np.zeros(len(names))

    def apply(self, state, previous, target):
        if state not in self.bands:
            return target
        step = target - previous
        held = (step * self.heading < 0.) & (np.abs(step) <= self.bands[state])
        self.heading = np.where(held | (step == 0.), self.heading, np.sign(step))
        return np.where(held, previous, target)
