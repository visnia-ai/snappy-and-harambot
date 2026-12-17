"""The 50 Hz loop on the robot, its start-up and its safety stops.

Each step: read the IMU and the active servo angles, let the controller pick and run the policy, limit how far each
target moves in one step, write the targets in one SYNC WRITE. Torque goes off (and stays off) on Ctrl-C or x, on
any exception, on a severe or sustained supply dip, on a hot servo (servo 31's sensor is ignored by default:
it reads 48-150 C at rest), and when a joint lags its target by more than LAG_MAX for LAG_FOR. A streak of
small overruns cancels motion and runs the standing policy if the robot can balance. Larger delays still
stop the run. Every run is logged to ~/harambot_logs/<time>.npz.

Start-up: the active servos are read (each must answer, within one turn), the voltage and each servo's fault status
checked (2026-12-03: servo 24 ran 84 deg past its target and was left with status 0x08 and its current register at
2045; after a later power-up it showed the same state with torque never enabled), the current pose written
as the target, torque on, then the targets ramp to the start pose (walk_ready, or the sitting pose) over RAMP_S
before the first policy step."""
from __future__ import annotations

import json
import math
import os
import select
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from . import shove, stock_wave
from .current_limit import CurrentLimit
from .motion_profile import POSITION_MAX_SPEED, minimum_jerk, position_seconds
from .servos import REG_TORQUE
from .task import N_ARM, N_LEG, ROLL_TASKS

# The phone installer keeps its worker and state machine separate from Studio.
if __name__.endswith(".phone_robot"):
    from .phone_controller import STILL_GYRO, Controller
else:
    from .controller import STILL_GYRO, Controller

PERIOD = 0.02
PARALLEL_SENSOR_BAUD = 500_000
IMU_READ_OFFSET = 0.0032  # s from the start of the 50 Hz cycle
IMU_READ_TIMEOUT = 0.050  # s to join the IMU read after the servo positions arrive
MAX_STEP = 0.3  # rad per step (15 rad/s): above what an HD-1910 turns (~7.6 rad/s), so it only catches jumps
WALK_LEG_BLEND = -np.expm1(-PERIOD / 0.024)
WALK_ARM_BLEND = -np.expm1(-PERIOD / 0.040)
WALK_NECK_BLEND = -np.expm1(-PERIOD / 0.020)
SIDE_STEP_LEG_BLEND = -np.expm1(-PERIOD / 0.012)
SIDE_STEP_ARM_BLEND = -np.expm1(-PERIOD / 0.015)
WALK_LEG_MAX_STEP = 4.0 * PERIOD  # rad per step
RAMP_S = 3.0
# Dance and chest beat have sustained leg jitter in the real traces. Other sensitive paths use extra
# damping when rapid reversals appear in both the policy targets and the measured joint motion.
REVERSAL_LEG_BLEND = -np.expm1(-PERIOD / 0.014)
DANCE_LEG_BLEND = -np.expm1(-PERIOD / 0.030)
CHEST_BEAT_LEG_BLEND = -np.expm1(-PERIOD / 0.060)
CHEST_BEAT_MAX_STEP = 2.0 * PERIOD  # rad per step
SMOOTH_UPPER_BLEND = -np.expm1(-PERIOD / 0.030)
REVERSAL_WINDOW = 3  # ticks between reversals: 60 ms at 50 Hz
REVERSALS_TO_DAMP = 4
LEG_REVERSAL_STEP = np.radians(0.65)
UPPER_REVERSAL_STEP = np.radians(0.35)
DYNAMIC_REVERSAL_WINDOW = 2
DYNAMIC_REVERSALS_TO_DAMP = 6
DYNAMIC_LEG_REVERSAL_STEP = np.radians(1.5)
DYNAMIC_UPPER_REVERSAL_STEP = np.radians(0.8)
DYNAMIC_STANDING_UP = 0.93
DYNAMIC_SETTLE_S = 1.2
POSE_HANDOFF_S = 1.2
POSE_ENTRY_SECONDS = {"chest_beat": 0.28, "dance": 0.24, "kick": 0.18}
STAND_HANDOFF_S = 0.36
POSE_HANDOFF_UPPER_STEP = math.radians(2.0)
POSE_APPROACH_INITIAL_STEP = math.radians(5.0)
POSE_APPROACH_STEP_INCREASE = math.radians(2.5)
WALK_RELEASE_STEPS = round(0.30 / PERIOD)
V_MIN = 6.6  # V at the servos: 3.3 V per cell under load
V_HARD_MIN = 5.8  # V at the servos during policy execution
V_DIP_GRACE = 0.080  # s from the first low status reply
T_MAX = 70  # C
# Battery supply budget for the whole servo bus. Use --sit-current-limit 10 on the 10 A bench supply.
SIT_CURRENT_LIMIT = 20.0
# The cap works on an estimate made once per 50 Hz step, and the servos move on before the next one: in the
# simulated hardware loop (scripts/eval_hardware_policies.py, 2026-12-11) the draw peaked at 1.4 to 1.7 times
# the cap's set point (set point 6 A: 8.8 A; 8 A: 11.7 A; 10 A: 15.8 A). So the set point is this share of the limit.
CURRENT_SET_POINT = 0.6
CURRENT_LIMITED_STATES = ("sitting_down", "sitting", "standing_up")
CURRENT_LIMIT_SETTLE_STEPS = round(1.0 / PERIOD)  # the cap stays on this long after those states
IGNORE_TEMP = (31,)
LAG_MAX, LAG_FOR = 0.8, 1.0  # rad, s
OVERRUN_MAX = 10
TIMING_HOLD_MAX_CYCLE = 0.024  # s, 4 ms beyond the normal 50 Hz budget
TIMING_HOLD_MAX_GAP = 2 * PERIOD  # stop if scheduling skips a full update
CPU_GOVERNOR = Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor")
KEYS = """keys: w/s forward/back  a/d turn  q/e sideways  r run  space stop  1 sit  2 stand  3 all fours  4 push-ups
      5 dance  6 kick  7 chest beat  8 somersault  9 backward somersault  0 backward somersault monkey
      y wave from supported stand
      x (or Ctrl-C) torque off and quit"""


def load(root: Path) -> tuple[dict, dict]:
    robot = json.loads((root / "robot.json").read_text())
    files = {t: dict(np.load(root / f)) for t, f in robot["policies"].items()}
    return robot, files


def blend_targets(start: np.ndarray, desired: np.ndarray, progress: float) -> np.ndarray:
    gain = 0.5 - 0.5 * np.cos(np.pi * progress)
    return start + gain * (desired - start)


def walk_release_targets(start: np.ndarray, desired: np.ndarray, age: int) -> np.ndarray:
    """Ease the arms and neck out of the last stride. Let Stand place the feet from the first tick."""
    target = desired.copy()
    target[N_LEG:] = blend_targets(start[N_LEG:], desired[N_LEG:], age / WALK_RELEASE_STEPS)
    return target


def _ankle_limits(joints, names):
    if "left_ankle" in names and "right_ankle" in names:
        left, right = names["left_ankle"], names["right_ankle"]
        return left, right, joints[left]["hi"], joints[right]["lo"]
    return None


class RiseBrake:
    """Damp backward rotation late in a seated rise, upstream of step and current limits.

    The torso can cross vertical at 100 deg/s backward before Stand takes over. A positive left
    ankle correction and its mirror on the right lean the body forward. No servo zeros change.
    """

    FILTER = .35          # fraction of the latest gyro reading per 20 ms step
    DEADBAND = .25        # rad/s backward
    GAIN = .065           # s
    MIN_LEAD = .045       # s to upright required to start a correction
    MAX = .065            # rad per ankle
    ATTACK = .028         # rad per step
    RELEASE = .014
    STAND_STEPS = round(.4 / PERIOD)
    FADE_STEPS = math.ceil(MAX / RELEASE)

    def __init__(self, joints, active=None):
        names = {j.get("name"): i for i, j in enumerate(joints) if active is None or i in active}
        self.ankles = _ankle_limits(joints, names)
        self.reset()

    def reset(self):
        self.remaining = 0
        self.rate = self.offset = 0.

    def active(self, state):
        return self.ankles is not None and (state == "standing_up" or self.remaining > 0)

    def apply(self, state, target, gyro, gravity, height):
        if not self.active(state) or state not in ("standing_up", "stand"):
            self.reset()
            return target
        if state == "standing_up":
            self.remaining = self.STAND_STEPS
        else:
            self.remaining -= 1
        self.rate += self.FILTER * (float(gyro[0]) - self.rate)
        pitch = math.atan2(-gravity[1], -gravity[2])
        demand = 0.
        # A late first correction can rock the feet onto the heels. Once braking,
        # let the filtered rate determine the release across the vertical.
        early = pitch + self.MIN_LEAD * self.rate > 0.
        if (early or self.offset > 0.) and height > .15 and -.60 < pitch < .42 and self.remaining >= self.FADE_STEPS:
            demand = min(self.MAX, max(0., (-self.rate - self.DEADBAND) * self.GAIN))
        # Fade out before the deadline, even if the body keeps rotating. Limit both sides
        # together so one ankle at its stop cannot turn the correction into a sideways tip.
        left, right, hi, lo = self.ankles
        step = min(self.ATTACK, max(-self.RELEASE, demand - self.offset))
        self.offset = max(0., min(self.offset + step, hi - target[left], target[right] - lo))
        if not self.remaining:
            self.reset()
        if not self.offset:
            return target
        corrected = target.copy()
        corrected[left] += self.offset
        corrected[right] -= self.offset
        return corrected


class FootPlacement:
    """Clear the swinging foot and transfer weight when the feet stick during recovery.

    All offsets precede the usual rate limits and current budget. The actor keeps
    its own action history and continues to observe the measured motion.
    """

    MAX_LIFT = .18  # rad of extra knee flexion at full swing
    LIFT_STEP = MAX_LIFT / 5
    TRANSFER_S = 1.20

    def __init__(self, joints, active=None):
        names = {j.get("name"): i for i, j in enumerate(joints) if active is None or i in active}
        self.legs = []
        for side in ("left", "right"):
            keys = [f"{side}_{joint}" for joint in ("hip_pitch", "knee", "ankle", "shoulder_pitch")]
            if all(key in names for key in keys):
                self.legs.append(tuple(names[key] for key in keys))
        self.enabled = len(self.legs) == 2
        self.bounds = {i: (joints[i]["lo"], joints[i]["hi"]) for leg in self.legs for i in leg[:3]}
        self.yaw = tuple(names[n] for n in ("left_hip_yaw", "right_hip_yaw") if n in names)
        self.roll = tuple(names[n] for n in ("left_hip_roll", "right_hip_roll") if n in names)
        self.bounds.update({i: (joints[i]["lo"], joints[i]["hi"]) for i in self.roll})
        self.planted = False
        self.stuck = [0] * len(self.roll)
        self.reset_walk()
        self.transfer = None

    def _add(self, target, i, offset):
        lo, hi = self.bounds[i]
        target[i] = max(lo, min(hi, target[i] + offset))

    def reset_walk(self):
        self.last_yaw = None
        self.lag_ticks = self.lean_ticks = self.walk_ticks = 0
        self.lift = self.swing = 0.

    def walk(self, target, phase, command, previous, q, gravity, gyro):
        """Flex the swing knee and share the rotation between hip and ankle."""
        forward, side, turn = command
        if not self.enabled or forward <= 0. or abs(side) > forward:
            self.reset_walk()
            return target
        # Compare with the write two samples ago. The encoders normally trail
        # by about 40 ms, even on an unobstructed stride. Look for resistance
        # to foot rotation or persistent lateral loading as walking starts.
        self.walk_ticks += 1
        if not self.lift:
            lag = self.last_yaw is not None and any(
                abs(q[i] - angle) > math.radians(2.5) for i, angle in zip(self.yaw, self.last_yaw))
            self.last_yaw = tuple(previous[i] for i in self.yaw)
            self.lag_ticks = self.lag_ticks + 1 if lag and gyro @ gyro < 4. else 0
            leaning = abs(gravity[0]) > .08 and self.walk_ticks <= 5
            self.lean_ticks = self.lean_ticks + 1 if leaning else 0
            if self.lag_ticks >= 2 or self.lean_ticks >= 3:
                self.lift = self.LIFT_STEP
        else:
            self.lift = min(self.MAX_LIFT, self.lift + self.LIFT_STEP)
        # A curved stride also has to rotate the sole. Scale that component
        # with steering so centering the joystick removes it smoothly.
        lift = max(self.lift, self.MAX_LIFT * min(1., abs(turn) / .25))
        self.swing = 0.
        if not lift or forward <= .03:
            return target
        lift *= min(1., (forward - .03) / .14)
        out = target.copy()
        for (hip, knee, ankle, _), sign, peak in zip(self.legs, (1., -1.), (.80, .30)):
            distance = abs(math.remainder(phase - peak, 1.))
            if distance < .30:
                bend = sign * lift * .5 * (1. + math.cos(math.pi * distance / .30))
                self.swing = max(self.swing, abs(bend))
                self._add(out, hip, .30 * bend)
                self._add(out, knee, bend)
                self._add(out, ankle, -.70 * bend)
        return out

    def recover(self, target, ref_t, q, gravity):
        """One alternating tuck if both arms are still far forward late in the pull-in."""
        if not self.enabled:
            return target
        if self.transfer is None:
            # At 2.12 s in the recovery reference, the torso should have risen
            # to 64 degrees. Both stalled phone rises were still at 84 degrees.
            if not 2.12 <= ref_t < 2.29:
                return target
            pitch = math.atan2(-gravity[1], -gravity[2])
            left, right = self.legs[0][3], self.legs[1][3]
            if pitch < math.radians(80) or min(-q[left], q[right]) < math.radians(110):
                return target
            self.transfer = ref_t
        elapsed = ref_t - self.transfer
        if 0. < elapsed < self.TRANSFER_S:
            # Mirrored joint axes: the same signed offsets load one leg and
            # unload the other, then reverse once and go back to zero.
            weight = math.sin(math.tau * elapsed / self.TRANSFER_S)
            out = target.copy()
            for _, knee, ankle, _ in self.legs:
                self._add(out, knee, -.23 * weight)
                self._add(out, ankle, .32 * weight)
            return out
        if 4.76 < ref_t < 6.48:
            # Keep the freed feet from rocking back onto the heels in the squat.
            lean = .10 * math.sin(math.pi * (ref_t - 4.76) / 1.72) ** 2
            out = target.copy()
            for (_, _, ankle, _), sign in zip(self.legs, (1., -1.)):
                self._add(out, ankle, sign * lean)
            return out
        return target

    def handover(self, applied, state):
        if applied == state == "fours_up":
            return
        if applied == "fours_up" and state == "stand":
            self.planted = self.transfer is not None
            self.stuck = [0] * len(self.roll)
        elif state != "stand":
            self.planted = False
        self.transfer = None

    def settle(self, target, q, dq, gyro, *, busy):
        """Relieve a blocked hip only in the Stand immediately following an assisted tuck."""
        if not self.planted:
            return target
        if busy or gyro @ gyro > .25:
            self.stuck = [0] * len(self.roll)
            return target
        out = target
        for side, i in enumerate(self.roll):
            # With a loaded sole that cannot pivot, a stationary hip can keep
            # drawing current against a 6–7 degree error. Preserve the direction
            # of the correction, and release the limit as soon as motion resumes.
            lead = target[i] - q[i]
            count = self.stuck[side]
            if abs(lead) > math.radians(5) and abs(dq[i]) < .25:
                count = max(0, count) + 1 if lead > 0 else min(0, count) - 1
            else:
                count = 0
            self.stuck[side] = count
            if abs(count) >= 4:
                if out is target:
                    out = target.copy()
                self._add(out, i, math.copysign(.068, lead) - lead)
        return out


class RecoveryFinish:
    """Settle the legs once the arms have unloaded in the rise from all fours."""

    def __init__(self, joints, active=None):
        names = {j.get("name"): i for i, j in enumerate(joints) if active is None or i in active}
        self.shoulders = [names[n] for n in ("left_shoulder_pitch", "right_shoulder_pitch") if n in names]
        self.ankles = _ankle_limits(joints, names)
        self.enabled = self.ankles is not None and len(self.shoulders) == 2
        self.reset()

    def reset(self):
        self.previous = None
        self.offset = 0.

    def apply(self, target, q, gravity, height):
        pitch = math.atan2(-gravity[1], -gravity[2])
        if not self.enabled:
            return target
        if self.previous is None:
            # Start while still leaning forward with the arms at the sides.
            # Starting a new filter halfway through the extension can tip the heels.
            if not .35 < pitch < .84 or any(abs(q[i]) > .45 for i in self.shoulders):
                return target

        # A reversal hold alone passes the 5-8 degree ankle swings in the phone
        # recording. Smooth small corrections, but trail a fast extension by at
        # most .04 rad. Allow less lag just after the weight transfer.
        # Keep the ankle offset out of the filter's history.
        out = target.copy()
        legs = out[:N_LEG]
        if self.previous is not None:
            lag = .02 if pitch > .78 else .04
            legs += np.clip(.75 * (self.previous - legs), -lag, lag)
        self.previous = legs.copy()

        # Shift forward in the last part of the squat. Fade as the legs extend.
        near_vertical = min(1., max(0., (.22 - pitch) / .09))
        low = min(1., max(0., (.18 - height) / .03))
        demand = .04 * near_vertical * low
        left, right, hi, lo = self.ankles
        step = min(.014, max(-.012, demand - self.offset))
        self.offset = max(0., min(self.offset + step, hi - out[left], out[right] - lo))
        out[left] += self.offset
        out[right] -= self.offset
        return out


class PoseHandoff:
    """Smooth gesture handoffs and briefly limit the first steps of whole-body pose changes."""

    DESCENT_V = 7.5
    ARM_LEAD = round(.18 / PERIOD)
    LEG_START = math.radians(1.)
    LEG_RAMP = math.radians(.5)

    def __init__(self):
        self.state = None
        self.start = None
        self.step = self.steps = 0
        self.body_step = MAX_STEP
        self.descent_tick = -1

    def descent(self, previous, target, volts, *, gravity=None):
        """Use the push-up entry for both biped descents. Choose the voltage schedule once."""
        if self.descent_tick is None:
            # A single-policy simulation can start with the hands already down.
            already_down = self.state == "fours" and gravity is not None and gravity[2] > -.8
            self.descent_tick = 0 if not already_down and 0. < volts < self.DESCENT_V else -1
        if self.descent_tick < 0:
            return target
        step = self.descent_tick - self.ARM_LEAD
        self.descent_tick += 1
        limit = 0. if step < 0 else self.LEG_START + step * self.LEG_RAMP
        if limit >= MAX_STEP:
            return target
        result = target.copy()
        delta = target[:N_LEG] - previous[:N_LEG]
        result[:N_LEG] = previous[:N_LEG] + np.clip(delta, -limit, limit)
        return result

    def apply(self, state: str, previous: np.ndarray, desired: np.ndarray) -> tuple[np.ndarray, float]:
        if state != self.state:
            # Both use the same zero-command knuckle policy. Only pushup_down advances
            # to repetitions. Returning from a push-up, roll or failed rise skips entry.
            descent = state == "pushup_down" or (state == "fours" and self.state in (None, "stand", "walk", "run"))
            self.descent_tick = None if descent else -1
            seconds = POSE_ENTRY_SECONDS.get(state, 0.0)
            if state == "stand" and (self.state is None or self.state in POSE_ENTRY_SECONDS):
                seconds = STAND_HANDOFF_S
            approach = descent or state in ("sitting_down", "standing_up")
            self.body_step = POSE_APPROACH_INITIAL_STEP if approach else MAX_STEP
            self.state = state
            self.start = previous[N_LEG:].copy()
            self.step, self.steps = 0, round(seconds / PERIOD)
        else:
            self.body_step = min(MAX_STEP, self.body_step + POSE_APPROACH_STEP_INCREASE)
        if self.step >= self.steps:
            return desired, MAX_STEP
        progress = self.step / self.steps
        self.step += 1
        # Open the step limit gradually; a moving policy can be ahead of the blended target.
        release = minimum_jerk(max(0.0, 2.0 * progress - 1.0))
        upper_step = POSE_HANDOFF_UPPER_STEP + release * (MAX_STEP - POSE_HANDOFF_UPPER_STEP)
        target = desired.copy()
        target[N_LEG:] = self.start + minimum_jerk(progress) * (desired[N_LEG:] - self.start)
        return target, upper_step


class RapidReversals:
    """Detect sustained, per-joint direction reversals in an angle stream."""

    def __init__(self, angles: np.ndarray, *, dynamic: bool = False):
        self.previous = angles.copy()
        self.direction = np.zeros_like(angles)
        self.window = DYNAMIC_REVERSAL_WINDOW if dynamic else REVERSAL_WINDOW
        self.count = DYNAMIC_REVERSALS_TO_DAMP if dynamic else REVERSALS_TO_DAMP
        self.since_turn = np.full(len(angles), self.window + 1, dtype=int)
        self.turns = np.zeros(len(angles), dtype=int)
        self.minimum = np.full(len(angles), DYNAMIC_UPPER_REVERSAL_STEP if dynamic else UPPER_REVERSAL_STEP)
        self.minimum[:N_LEG] = DYNAMIC_LEG_REVERSAL_STEP if dynamic else LEG_REVERSAL_STEP

    def update(self, angles: np.ndarray) -> np.ndarray:
        delta = angles - self.previous
        self.previous = angles.copy()
        sign = np.where(np.abs(delta) >= self.minimum, np.sign(delta), 0.)
        switched = sign * self.direction < 0
        self.direction = np.where(sign != 0, sign, self.direction)
        self.since_turn += 1
        recent = self.since_turn <= self.window
        self.turns[switched] = np.where(recent[switched], self.turns[switched] + 1, 1)
        self.since_turn[switched] = 0
        return (self.turns >= self.count) & (self.since_turn <= self.window)


class TargetSmoothing:
    """Use a shorter, stricter reversal window in fast moves and their handoff to Stand."""

    def __init__(self, target: np.ndarray, actual: np.ndarray):
        self.commanded = RapidReversals(target)
        self.measured = RapidReversals(actual)
        self.dynamic_commanded = RapidReversals(target, dynamic=True)
        self.dynamic_measured = RapidReversals(actual, dynamic=True)
        self.dynamic_until = 0.

    def update(self, desired: np.ndarray, actual: np.ndarray, gyro: np.ndarray, gravity: np.ndarray, *,
               state: str, run_stopping: bool, elapsed: float) -> np.ndarray | None:
        repeated = self.commanded.update(desired) & self.measured.update(actual)
        fast = self.dynamic_commanded.update(desired) & self.dynamic_measured.update(actual)
        if state in ("run", "reverse_somersault_monkey", *ROLL_TASKS) or run_stopping:
            self.dynamic_until = elapsed + DYNAMIC_SETTLE_S
        steady = gyro @ gyro < STILL_GYRO ** 2 and -gravity[2] >= DYNAMIC_STANDING_UP
        if elapsed < self.dynamic_until:
            return fast if steady else None
        if state == "walk":
            neck = slice(N_LEG + N_ARM, None)
            repeated[neck] = fast[neck] if steady else False
        return repeated


def limit_targets(previous: np.ndarray, desired: np.ndarray, *, walk_command: np.ndarray | None = None,
                  policy_state: str | None = None, reversals: np.ndarray | None = None,
                  upper_step: float = MAX_STEP, body_step: float = MAX_STEP) -> np.ndarray:
    """Apply the step limit and gait shaping, plus whole-body smoothing when given a policy state."""
    delta = desired - previous
    legs = delta[:N_LEG]
    if walk_command is not None:
        if abs(walk_command[1]) > abs(walk_command[0]):
            if reversals is not None:
                legs[reversals[:N_LEG]] *= SIDE_STEP_LEG_BLEND
            delta[N_LEG:N_LEG + N_ARM] *= SIDE_STEP_ARM_BLEND
        else:
            legs[:] = np.clip(legs * WALK_LEG_BLEND, -WALK_LEG_MAX_STEP, WALK_LEG_MAX_STEP)
            delta[N_LEG:N_LEG + N_ARM] *= WALK_ARM_BLEND
        if reversals is not None:
            neck = delta[N_LEG + N_ARM:]
            neck[reversals[N_LEG + N_ARM:]] *= WALK_NECK_BLEND
    elif policy_state is not None:
        delta[N_LEG:] *= SMOOTH_UPPER_BLEND
        if policy_state == "chest_beat":
            legs[:] = np.clip(legs * CHEST_BEAT_LEG_BLEND, -CHEST_BEAT_MAX_STEP, CHEST_BEAT_MAX_STEP)
        elif policy_state == "dance":
            legs *= DANCE_LEG_BLEND
        elif reversals is not None:
            legs[reversals[:N_LEG]] *= REVERSAL_LEG_BLEND
    if upper_step < body_step:
        delta[N_LEG:] = np.clip(delta[N_LEG:], -upper_step, upper_step)
    return previous + np.clip(delta, -body_step, body_step)


def _set_governor(path: Path, governor: str) -> None:
    value = governor + "\n"
    try:
        path.write_text(value)
    except PermissionError:
        subprocess.run(["sudo", "-n", "tee", str(path)], input=value, text=True,
                       stdout=subprocess.DEVNULL, check=True, timeout=2)
    if path.read_text().strip() != governor:
        raise RuntimeError(f"Could not select CPU governor {governor}")


@contextmanager
def _performance_governor():
    if not CPU_GOVERNOR.is_file():
        yield
        return
    previous = CPU_GOVERNOR.read_text().strip()
    if previous == "performance":
        yield
        return
    try:
        _set_governor(CPU_GOVERNOR, "performance")
        yield
    finally:
        if CPU_GOVERNOR.read_text().strip() == "performance":
            _set_governor(CPU_GOVERNOR, previous)


@contextmanager
def _stop_on_termination():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, signal.default_int_handler)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


class Keyboard:
    """Single keys from the terminal (SSH included) without waiting for Return."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd) if os.isatty(self.fd) else None
        if self.saved:
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.saved:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)

    def key(self) -> str | None:
        if self.saved and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None


def sit_current_limiter(limit: float = SIT_CURRENT_LIMIT) -> CurrentLimit | None:
    """The cap that keeps the bus under `limit` amps; None for 0 (no cap, no estimate)."""
    return CurrentLimit(limit * CURRENT_SET_POINT) if limit else None


class RecoveryLimit:
    """Budget the estimated servo current while pulling the feet under the body.

    The opening of Recovery is lightly loaded. Use its highest voltage reading to
    anticipate the hip/shoulder load, then tighten the budget on a dip. Releasing
    the cap as the torso comes up preserves the fast final extension.
    """

    SAMPLE_STEPS = round(.28 / PERIOD)
    FULL_V = 7.6      # opening reading in the successful 7.7 V session
    LOW_V = 7.2
    LOW_A = 2.2       # opening budget at LOW_V, enough to lift the torso in the fitted model
    SAG_A = 1.9       # tighter budget when voltage falls to V_MIN under load
    A_PER_V = 5.
    SAG_V = 6.7
    RELEASE_PITCH = math.radians(25.)

    def __init__(self):
        self.limiter = CurrentLimit(self.LOW_A)
        self.reset()

    def reset(self):
        self.steps = 0
        self.initial_v = self.budget_a = 0.
        self.sag_limit = math.inf
        self.settle_steps = 0

    def returning_to_fours(self):
        self.reset()
        self.settle_steps = round(3. / PERIOD)

    def select(self, state, gravity, volts, limiter, limited):
        """Return the limiter and enable flag for a single write. Keep any stricter existing cap."""
        if self.settle_steps:
            if state == "fours":
                # The knuckle-walk actor can initially be far from the stuck pose.
                # Ease into its support targets before releasing the temporary cap.
                elapsed = 3. - self.settle_steps * PERIOD
                self.settle_steps -= 1
                budget = self.SAG_A + 1.4 * max(0., elapsed - .8)
                if limited and limiter is not None:
                    budget = min(budget, limiter.amps)
                self.budget_a = self.limiter.amps = budget
                return self.limiter, True
            self.reset()
        if state != "fours_up":
            if self.steps or self.budget_a:
                self.reset()
            return limiter, limited
        if self.steps < self.SAMPLE_STEPS and math.isfinite(volts):
            self.initial_v = max(self.initial_v, volts)
        if 0. < volts <= self.SAG_V:
            # Latch for this recovery. The voltage rebounds when we ease off.
            self.sag_limit = min(self.sag_limit, self.SAG_A + 2.5 * max(0., volts - V_MIN))
        self.steps += 1
        self.budget_a = 0.
        if math.atan2(-gravity[1], -gravity[2]) <= self.RELEASE_PITCH:
            return limiter, limited
        budget = self.sag_limit
        if self.initial_v < self.FULL_V:
            budget = min(budget, self.LOW_A + self.A_PER_V * max(0., self.initial_v - self.LOW_V))
        if math.isinf(budget):
            return limiter, limited
        if limited and limiter is not None:
            budget = min(budget, limiter.amps)
        self.budget_a = self.limiter.amps = budget
        return self.limiter, True


class VoltageGuard:
    """Recheck a low servo on every policy step until its voltage recovers or the grace period expires."""

    def __init__(self) -> None:
        self.servo_id: int | None = None
        self.deadline = 0.0

    def check(self, sid: int, voltage: float | None) -> str | None:
        if voltage is not None:
            if voltage >= V_MIN:
                self.servo_id = None
                return None
            if voltage < V_HARD_MIN:
                return f"servo {sid} supply {voltage:.1f} V < {V_HARD_MIN:.1f} V (immediate cutoff)"
        if self.servo_id is None:
            if voltage is not None:
                self.servo_id = sid
                self.deadline = time.monotonic() + V_DIP_GRACE
            return None
        if time.monotonic() < self.deadline:
            return None
        if voltage is None:
            return f"servo {sid} supply recovery could not be verified within {V_DIP_GRACE * 1000:.0f} ms"
        return (f"servo {sid} supply stayed below {V_MIN:.1f} V for at least {V_DIP_GRACE * 1000:.0f} ms "
                f"(last {voltage:.1f} V)")


class Robot:
    def __init__(self, root: Path, port: str, allow_unconfirmed: bool = False, *, devices=None):
        self.root = root
        self.robot, files = load(root)
        unconfirmed = [k for k, c in (("active joint IDs and directions", self.robot["servo"]["sign_confirmed"]),
                                      ("IMU axes (robot.json imu.to_torso)", self.robot["imu"]["confirmed"])) if not c]
        if unconfirmed and not allow_unconfirmed:
            raise SystemExit("not confirmed yet: " + ", ".join(unconfirmed) + ". Check them with `python -m "
                             "harambot_runtime check` (torque off), set them in robot.json, then run.")
        self.ctl = Controller(self.robot, files)
        if devices is None:
            from .imu import IMU
            from .servos import Servos

            self.servos = Servos(self.robot, port)
            self.imu = IMU(self.robot, quiet=self.servos.quiet)
        else:
            self.servos, self.imu = devices
        self.log = {k: [] for k in ("t", "q", "dq", "gyro", "gravity", "targets", "state", "dt", "ankle_bias",
                                   "command", "status", "timing_hold", "current", "rise_brake_rad", "recovery_budget_a")}
        if getattr(self.imu, "threaded", False):
            for name in ("policy_imu", "balance_imu", "balance_gyro", "balance_gravity", "write_s"):
                self.log[name] = []
        # "current" logs estimated amps before and after limiting. The seated cap can be
        # disabled independently of Recovery, which logs its own budget (0 when inactive).
        self.current_limit = sit_current_limiter()
        self.lean_trim = None  # a lean_trim.LeanTrim (experiment): moves the ankle bias while standing
        self.ankle_bias = 0.0  # deg, fixed part (--ankle-bias)
        self.fault_seen = set()  # servos whose fault status (register 65) was printed during this run
        self.last_status = (0, 0.0, 0, 0)  # the newest (servo, V, C, fault) reading, logged every step
        self.end_reason = ""  # why the run ended, saved in the log
        self.no_getup = False  # --no-getup: a fall ends the run with torque off instead of starting the getup policy

    # ---------------------------------------------------------------- safety
    def stop(self, why: str) -> None:
        try:
            self.servos.torque(False)
            time.sleep(0.01)
            self.servos.torque_off_each()
        finally:
            print(f"\ntorque off: {why}", flush=True)

    def check_status(self, sid: int, required: bool = False, *, voltage_guard: VoltageGuard | None = None) -> str | None:
        """Supply voltage, temperature and the servo's own fault flags (register 65), in one READ of 62..65.
        required (start-up): a servo that does not answer or reports a fault refuses the run. In the loop a fault is
        printed once per servo and the run goes on: which flags come and go in normal use is not known yet.
        The voltage grace period applies only inside the policy loop."""
        b = self.servos.read_reg(sid, 62, 4)
        if b is None:  # every try corrupted or unanswered
            if required:
                return f"servo {sid} did not answer"
            return voltage_guard.check(sid, None) if voltage_guard is not None else None
        volt, temp, fault = b[0] / 10.0, b[1], b[3]
        self.last_status = (sid, volt, temp, fault)
        if required or voltage_guard is None:
            if volt < V_MIN:
                return f"servo {sid} supply {volt:.1f} V < {V_MIN} V"
        elif why := voltage_guard.check(sid, volt):
            return why
        if temp > T_MAX and sid not in IGNORE_TEMP:
            return f"servo {sid} at {temp} C > {T_MAX} C"
        if fault:
            if required:
                return (f"servo {sid} reports fault status 0x{fault:02x} with torque off (register 65). Power the "
                        "robot off and on (or unplug that servo's cable) and try again")
            if sid not in self.fault_seen:
                self.fault_seen.add(sid)
                print(f"\n  warning: servo {sid} reports fault status 0x{fault:02x}", flush=True)
        return None

    def _can_balance_after_overrun(self) -> bool:
        ctl = self.ctl
        return (ctl.state in ("stand", "walk", "run")
                and ctl.last_measure["up"] > ctl.th["standing_up"]
                and ctl.last_measure["height"] > ctl.th["standing_height"]
                and not any(self.servos._stale.values()))

    def _check_timing_hold_balance(self) -> None:
        ctl = self.ctl
        balancing = ctl.state == "stand" or (ctl.state == "walk" and ctl.run_stopping)
        if not balancing or ctl.down_for >= ctl.th["fallen_for"]:
            raise RuntimeError("the robot lost balance during the timing hold")
        if ctl.run_stopping:
            walk_for = max(ctl.th["run_stop_walk_for"], ctl.tasks["walk"].gait_period)
            if ctl.run_stop_elapsed > walk_for + ctl.th["settle_for"]:
                raise RuntimeError("the robot did not settle to stand during the timing hold")

    # ---------------------------------------------------------------- start-up
    def start_pose(self, state: str) -> np.ndarray:
        posture = self.ctl.tasks.get("posture")
        if state == "sitting" and posture is not None:
            return posture.goal_act[1].copy()
        return np.array([j["default"] for j in self.robot["joints"]])

    def ramp_to(self, pose: np.ndarray, controls=None) -> None:
        q0 = self.servos.angles()
        distance = float(np.max(np.abs((pose - q0)[self.servos.active_joint_indices])))
        duration = max(RAMP_S, position_seconds(distance, POSITION_MAX_SPEED))
        n = math.ceil(duration / PERIOD)
        print(f"ramping from the current pose to the start pose ({n * PERIOD:.1f} s); "
              f"max error {np.degrees(distance):.0f} deg", flush=True)
        reading = self.imu.read()  # Require fresh orientation before enabling torque.
        if controls is not None:
            controls.arm(self, q0, pose, reading[1])
        self.servos.write(q0)
        self.servos.torque(True)
        if controls is not None:
            controls.verify_armed(self)
        next_write = time.monotonic()
        for k in range(1, n + 1):
            reading = self.imu.read()
            if controls is not None:
                controls.check_ramp(reading[1])
            s = minimum_jerk(k / n)
            time.sleep(max(0.0, next_write - time.monotonic()))
            self.servos.write(q0 + s * (pose - q0))
            next_write = time.monotonic() + PERIOD
        time.sleep(max(0.0, next_write - time.monotonic()))

    # ---------------------------------------------------------------- loop
    def _read_imu_at(self, due: float) -> tuple[np.ndarray, np.ndarray]:
        wait = due - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        return self.imu.read()

    def _read_parallel_sensors(
        self, worker: ThreadPoolExecutor, started: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        imu = worker.submit(self._read_imu_at, started + IMU_READ_OFFSET)
        q, dq = self.servos.read()
        try:
            gyro, gravity = imu.result(timeout=IMU_READ_TIMEOUT)
        except TimeoutError as error:
            raise RuntimeError(f"IMU read did not finish within {1000 * IMU_READ_TIMEOUT:.0f} ms") from error
        return gyro, gravity, q, dq

    def run(self, state: str = "stand", *, controls=None, position=None) -> None:
        # Hold the Pi's stock maximum clock for the 20 ms loop, including the ramp and stop.
        with _stop_on_termination(), _performance_governor():
            self._run(state, controls, position)

    def _run(self, state: str, controls=None, position=None) -> None:
        ids = self.servos.ids
        active = self.servos.active_joint_indices
        q = self.servos.angles()  # raises if a servo does not answer
        for sid in ids:
            why = self.check_status(sid, required=True)
            if why:
                raise SystemExit("not starting: " + why)
        pose = self.start_pose(state)
        wave = wave_pose = None
        stand_pose = getattr(controls, "stand_pose", None)
        if (controls is None or stand_pose is not None) and position is None and getattr(self, "root", None) is not None:
            wave_pose = self.start_pose("stand")
            if len(active) == len(wave_pose):
                try:
                    wave, _ = stock_wave.prepare(self.root, self.robot, wave_pose, self.servos)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    print(f"Wave unavailable: {error}", flush=True)
            if controls is not None:
                controls.wave_available = wave is not None
        if controls is None:
            print(KEYS, flush=True)
        started = time.monotonic()
        sensor_worker = None
        imu_quiet = None
        try:
            if position is None:
                self.ramp_to(pose, controls)
            self.ctl.start("sitting" if state == "sitting" else "stand", pose)
            if position is not None:
                ids = position(self, pose)
            lag_for, k, last_state = 0.0, 0, None
            voltage_guard, status_index = VoltageGuard(), 0
            timing_hold = False
            overruns, longest_overrun, on_time = 0, 0.0, 0
            targets = pose.copy()
            smoothing = TargetSmoothing(targets, q)
            handoff = PoseHandoff()
            rise_hold = shove.ReversalHold(self.robot["joints"])
            rise_brake = RiseBrake(self.robot["joints"], active)
            finish = RecoveryFinish(self.robot["joints"], active)
            feet = FootPlacement(self.robot["joints"], active)
            push_walk = getattr(controls, "push_walk", None)  # shove.PushWalk in phone sessions
            self.pushes = []  # (s, m/s, bearing deg, command or None) of every shove read in Stand
            release_pose, release_step, walk_release = None, 0, False
            wave_playback = torque_checks = None
            limiter, capped_until = getattr(self, "current_limit", None), 0
            recovery_limit = RecoveryLimit()
            with (Keyboard() if controls is None else nullcontext()) as kb:
                # Drain reports queued during startup before starting the 50 Hz clock.
                self.imu.read()
                if controls is not None and position is None:
                    controls.ready(self)
                # Lean trim needs this cycle's gravity before it sets the servo feedback bias.
                streaming = getattr(self.imu, "threaded", False) and self.lean_trim is None
                if not streaming and getattr(self.servos, "baud", None) == PARALLEL_SENSOR_BAUD and self.lean_trim is None:
                    # The serial ramp shares this lock. Use separate locks while the two reads can overlap.
                    imu_quiet = self.imu.quiet
                    self.imu.quiet = threading.RLock()
                    sensor_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imu")
                    sensor_worker.submit(lambda: None).result(timeout=IMU_READ_TIMEOUT)
                previous_step = next_t = time.monotonic()
                while True:
                    t0 = time.monotonic()
                    if timing_hold and t0 - previous_step > TIMING_HOLD_MAX_GAP:
                        raise RuntimeError(f"the timing hold missed an update ({1000 * (t0 - previous_step):.1f} ms gap)")
                    previous_step = t0
                    bias = self.ankle_bias
                    if streaming:
                        # The reader is already running. Take its newest pair after the slower encoder reads.
                        q, dq = self.servos.read()
                        gyro, gravity, policy_stamps = self.imu.read_stamped()
                        balance_stamps = policy_stamps
                    elif sensor_worker is not None:
                        gyro, gravity, q, dq = self._read_parallel_sensors(sensor_worker, t0)
                    else:
                        gyro, gravity = self.imu.read()
                        if self.lean_trim is not None:
                            standing = self.ctl.state == "stand" and not np.any(self.ctl.command)
                            bias += self.lean_trim.step(gravity, standing)
                            self.servos.ankle_bias(bias)
                        q, dq = self.servos.read()
                    balance_gyro, balance_gravity = gyro, gravity
                    request_wave = False
                    if controls is None:
                        key = kb.key()
                        if key in ("x", "\x1b"):
                            raise KeyboardInterrupt
                        if key and not timing_hold and wave_playback is None:
                            if key in ("y", "Y"):
                                request_wave = True
                            else:
                                self.on_key(key, q, gravity)
                    else:
                        if controls.update(self.ctl, q, gravity):
                            release_pose, release_step, walk_release = targets.copy(), k, True
                        request_wave = stand_pose is not None and controls.wave_requested
                        if push_walk is not None and wave_playback is None:
                            neutral = (stand_pose is not None and stand_pose.session is not None
                                       and not any(stand_pose.levels) and not stand_pose.limited
                                       and release_pose is None and not timing_hold and not request_wave
                                       and controls.applied_direction is None)
                            seen = push_walk.last
                            if push_walk.step(self.ctl, gyro, gravity, neutral):
                                release_pose, release_step, walk_release = targets.copy(), k, True
                            if push_walk.last is not seen:
                                self.pushes.append(push_walk.last)
                    if request_wave:
                        reason = None
                        if wave is None:
                            reason = "Wave unavailable for this hardware bundle."
                        elif (self.ctl.state != "stand" or np.any(self.ctl.command)
                              or voltage_guard.servo_id is not None or timing_hold
                              or not stock_wave.KeyboardWave.ready(q, targets, wave_pose, gyro, gravity)):
                            reason = "Lower both arms and support Harambot in a steady, upright Stand before waving."
                        else:
                            wave_playback = stock_wave.KeyboardWave(
                                wave, wave_pose, targets, t0, self.ctl.th["standing_up"])
                            torque_checks = iter(ids)
                        if controls is not None:
                            controls.wave_started(self.ctl, reason)
                        elif reason:
                            print(reason, flush=True)
                    if wave_playback is not None:
                        rise_brake.reset()
                        if any(self.servos._stale.values()):
                            raise RuntimeError("The wave requires fresh positions from every servo.")
                        wave_target = wave_playback.step(t0, q, gravity, targets)
                        if wave_target is None:
                            wave_playback = None
                            self.ctl.start("stand", targets)
                            smoothing = TargetSmoothing(targets, q)
                            release_pose, release_step, walk_release = targets.copy(), k, False
                            if controls is not None:
                                controls.wave_finished(self.ctl)
                        else:
                            targets = wave_target
                    if wave_playback is None:
                        applied_state = self.ctl.state
                        walking = (feet.enabled and applied_state == "walk" and self.ctl.task == "walk"
                                   and not self.ctl.run_stopping and controls is not None
                                   and (controls.applied_direction is not None or getattr(controls, "walk_stopping", False)))
                        recovering = feet.enabled and applied_state == "fours_up" and self.ctl.task == "recovery"
                        if walking:
                            phase = self.ctl.current.phase
                        if recovering:
                            ref_t = self.ctl.current.ref_t
                        # The policy sees joints the phone holds as if its own targets were written there.
                        new = self.ctl.step(gyro, gravity, *((q, dq) if stand_pose is None
                                                             else stand_pose.observed(q, dq)))
                        policy_targets = new.copy()
                        if walking and self.ctl.state == "walk":
                            new = feet.walk(new, phase, self.ctl.command, targets, q, gravity, gyro)
                        else:
                            feet.reset_walk()
                        if recovering and self.ctl.state == "fours_up":
                            new = feet.recover(new, ref_t, q, gravity)
                        feet.handover(applied_state, self.ctl.state)
                        if timing_hold:
                            self._check_timing_hold_balance()
                        if self.no_getup and self.ctl.state == "getup":
                            raise RuntimeError("the robot is down and --no-getup is set")
                        if position is not None and k * PERIOD < POSE_HANDOFF_S:
                            new = blend_targets(pose, new, k * PERIOD / POSE_HANDOFF_S)
                        new, upper_step = handoff.apply(applied_state, targets, new)
                        if release_pose is not None:
                            release_age = k - release_step + 1
                            if self.ctl.state != "stand" or release_age > WALK_RELEASE_STEPS:
                                release_pose = None
                            elif walk_release:
                                new = walk_release_targets(release_pose, new, release_age)
                            else:
                                new = blend_targets(release_pose, new, release_age / WALK_RELEASE_STEPS)
                        if stand_pose is not None:
                            if streaming and self.ctl.state == "stand":
                                # Refresh the feedback after inference, without waiting for another report.
                                balance_gyro, balance_gravity, balance_stamps = self.imu.read_stamped()
                            new = stand_pose.apply(self.ctl.state, targets, new, gyro=balance_gyro, gravity=balance_gravity)
                        if feet.planted:
                            busy = timing_hold or (stand_pose is not None and (stand_pose.recovery or any(stand_pose.levels)))
                            new = feet.settle(new, q, dq, gyro, busy=busy)
                        new = rise_hold.apply(self.ctl.state if applied_state == self.ctl.state else None, targets, new)
                        if finish.enabled and applied_state == self.ctl.state == "fours_up" and self.ctl.task == "recovery":
                            new = finish.apply(new, q, gravity, self.ctl.last_measure["height"])
                        else:
                            finish.reset()
                        if rise_brake.active(self.ctl.state):
                            if timing_hold or (stand_pose is not None and (stand_pose.recovery or any(stand_pose.levels))):
                                rise_brake.reset()
                            else:
                                new = rise_brake.apply(self.ctl.state, new, gyro, gravity, self.ctl.last_measure["height"])
                        # The normal gait filter bounds leg corrections throughout a walk release.
                        gait = self.ctl.task == "walk" and (release_pose is None or walk_release)
                        command = self.ctl.command if gait else None
                        rapid = smoothing.update(new, q, gyro, gravity, state=self.ctl.state,
                                                 run_stopping=getattr(self.ctl, "run_stopping", False),
                                                 elapsed=(k + 1) * PERIOD)
                        filtered = limit_targets(targets, new, walk_command=command, policy_state=self.ctl.state,
                                                 reversals=rapid if release_pose is None else None, upper_step=upper_step,
                                                 body_step=handoff.body_step)
                        targets = handoff.descent(targets, filtered, self.last_status[1], gravity=gravity)
                        if stand_pose is not None:
                            stand_pose.wrote(targets, policy_targets, PERIOD)
                    amps = (0.0, 0.0)
                    if wave_playback is None and self.ctl.state in CURRENT_LIMITED_STATES:
                        capped_until = k + 1 + CURRENT_LIMIT_SETTLE_STEPS
                    # The last push-up step can already report fours_up. Leave that target alone.
                    motion = self.ctl.state if wave_playback is None and applied_state == self.ctl.state else None
                    step_limiter, limited = recovery_limit.select(
                        motion, gravity, self.last_status[1], limiter, wave_playback is None and k < capped_until)
                    if motion == "somersault":
                        step_limiter, limited = self.ctl.forward_roll.limit(step_limiter, limited, self.last_status[1])
                    if wave_playback is None and applied_state == "fours_up" and self.ctl.state == "fours":
                        recovery_limit.returning_to_fours()
                    if step_limiter is not None:
                        # The capped targets are also the next step's starting point, so the move slows down.
                        targets, *amps = step_limiter.apply(targets, q, dq, active, self.last_status[1], limit=limited)
                    if torque_checks is not None:
                        sid = next(torque_checks, None)
                        if sid is None:
                            torque_checks = None
                        elif self.servos.read_reg(sid, REG_TORQUE, 1, tries=1) != b"\x01":
                            raise RuntimeError(f"Torque could not be verified for the wave on servo {sid}.")
                    # Keep one status read per step. A voltage recheck can stop before sending another target.
                    retry_id = voltage_guard.servo_id
                    if retry_id is None:
                        if streaming:
                            write_at = time.monotonic()
                        self.servos.write(targets)
                        status_id = ids[status_index]
                        status_index = (status_index + 1) % len(ids)
                    else:
                        status_id = retry_id
                    why = self.check_status(status_id, voltage_guard=voltage_guard)
                    self.log["status"].append(self.last_status)
                    if why:
                        raise RuntimeError(why)
                    if wave_playback is not None and voltage_guard.servo_id is not None:
                        raise RuntimeError("Servo supply dropped below the wave's voltage limit.")
                    if retry_id is not None:
                        if streaming:
                            write_at = time.monotonic()
                        self.servos.write(targets)
                    errors = np.abs(q[active] - targets[active])
                    lag = float(errors.max())
                    lag_for = lag_for + PERIOD if lag > LAG_MAX else 0.0
                    if lag_for >= LAG_FOR:
                        j = active[int(np.argmax(errors))]
                        raise RuntimeError(f"{self.robot['joints'][j]['name']} lags its target by "
                                           f"{np.degrees(lag):.0f} deg for {LAG_FOR} s")
                    elapsed = time.monotonic() - t0
                    if timing_hold and elapsed > TIMING_HOLD_MAX_CYCLE:
                        raise RuntimeError(f"the timing hold exceeded its {TIMING_HOLD_MAX_CYCLE * 1000:.0f} ms limit "
                                           f"(last {elapsed * 1000:.1f} ms)")
                    if elapsed > PERIOD:
                        overruns += 1
                        longest_overrun = max(longest_overrun, elapsed)
                    else:
                        overruns, longest_overrun = 0, 0.0
                    if wave_playback is not None and overruns >= 5:
                        raise RuntimeError("The wave repeatedly missed its control deadline.")
                    enter_hold = not timing_hold and overruns >= OVERRUN_MAX
                    if enter_hold and (longest_overrun > TIMING_HOLD_MAX_CYCLE or not self._can_balance_after_overrun()):
                        raise RuntimeError(f"the loop overran {PERIOD * 1000:.0f} ms {OVERRUN_MAX} times in a row "
                                           f"(last {elapsed * 1000:.1f} ms, longest {longest_overrun * 1000:.1f} ms)")
                    reported_state = "wave" if wave_playback is not None else self.ctl.state
                    if streaming:
                        # Each stamp row holds gyro then orientation, with receipt time relative to run start.
                        for name, stamps in (("policy_imu", policy_stamps), ("balance_imu", balance_stamps)):
                            pair = tuple((stamp.received - started, *stamp[1:]) for stamp in stamps) if stamps else ()
                            self.log[name].append(pair)
                        self.log["write_s"].append(write_at - started)
                        self.log["balance_gyro"].append(balance_gyro)
                        self.log["balance_gravity"].append(balance_gravity)
                    if k == 0:
                        # Log the requested knee lift and the tuck decision from
                        # the first completed write. No slip sensor is available.
                        self.log["swing_lift_rad"], self.log["tuck_assist"] = [], []
                    for name, v in (("t", t0 - started), ("q", q), ("dq", dq), ("gyro", gyro), ("gravity", gravity),
                                    ("targets", targets), ("state", reported_state), ("dt", elapsed), ("ankle_bias", bias),
                                    ("command", self.ctl.command.copy()), ("timing_hold", timing_hold),
                                    ("current", amps), ("rise_brake_rad", rise_brake.offset + finish.offset),
                                    ("swing_lift_rad", feet.swing), ("tuck_assist", feet.transfer is not None),
                                    ("recovery_budget_a", recovery_limit.budget_a)):
                        self.log[name].append(v)
                    if reported_state != last_state:
                        if limiter is not None and (note := limiter.report()):
                            print(f"\r  {note}", flush=True)
                        print(f"\r{t0 - started:7.2f} s  {reported_state} ({self.ctl.task})", flush=True)
                        last_state = reported_state
                    if enter_hold:
                        was_walking = self.ctl.state == "walk"
                        self.ctl.set_command((0.0, 0.0, 0.0))
                        if was_walking and self.ctl.state == "stand":
                            release_pose, release_step, walk_release = targets.copy(), k + 1, False
                        timing_hold = True
                        next_t = t0
                        if controls is not None:
                            controls.set_timing_hold(self.ctl, active=True)
                        print("\nTiming hold. Movement cancelled. Torque stays on for balance.", flush=True)
                    elif timing_hold:
                        ready = elapsed <= PERIOD and self.ctl.state == "stand" and self._can_balance_after_overrun()
                        on_time = on_time + 1 if ready else 0
                        # Rebase the clock while behind so recovery cannot replay overdue policy steps in a burst.
                        next_t = t0
                        if on_time >= OVERRUN_MAX:
                            timing_hold = False
                            on_time = 0
                            if controls is not None:
                                controls.set_timing_hold(self.ctl, active=False)
                            print("\nTiming recovered. Motion controls ready.", flush=True)
                    k += 1
                    if wave_playback is not None or min(upper_step, handoff.body_step) < MAX_STEP:
                        next_t = max(next_t, t0)
                    next_t += PERIOD
                    time.sleep(max(0.0, next_t - time.monotonic()))
        except KeyboardInterrupt:
            self.end_reason = (getattr(controls, "stop_reason", None) or "stopped by the user")
            if controls is None:
                self.stop("stopped by the user")
            else:
                controls.release(self, "Control stopped.")
        except BaseException as e:
            self.end_reason = f"{type(e).__name__}: {e}"
            if controls is None:
                self.stop(f"{type(e).__name__}: {e}")
            else:
                controls.release(self, str(e))
            raise
        finally:
            # Run the existing torque release in the exception handlers before joining a pending IMU read.
            try:
                if sensor_worker is not None:
                    sensor_worker.shutdown(wait=True, cancel_futures=True)
            finally:
                if imu_quiet is not None:
                    self.imu.quiet = imu_quiet
                limiter = getattr(self, "current_limit", None)
                if limiter is not None and (note := limiter.report()):
                    print(f"  {note}", flush=True)
                self.save_log()

    def on_key(self, key: str, q: np.ndarray, gravity: np.ndarray) -> None:
        c, ctl = self.ctl.command.copy(), self.ctl
        steps = {"w": (0, 0.05), "s": (0, -0.05), "q": (1, 0.04), "e": (1, -0.04), "a": (2, 0.2), "d": (2, -0.2)}
        if key in steps:
            i, d = steps[key]
            c[i] = round(c[i] + d, 3)
            ctl.set_command(c)
        elif key == "r":
            ctl.set_command([0.5, 0.0, 0.0])
        elif key == " ":
            ctl.set_command([0.0, 0.0, 0.0])
        elif key == "1":
            ctl.sit()
        elif key == "2":
            ctl.stand(q, gravity)
        elif key == "3":
            ctl.fours()
        elif key == "4":
            ctl.pushup()
        elif key in "567890":
            ctl.trick({"5": "dance", "6": "kick", "7": "chest_beat", "8": "somersault",
                       "9": "reverse_somersault", "0": "reverse_somersault_monkey"}[key])
        print(f"\rcommand {np.round(ctl.command, 2).tolist()}  state {ctl.state}        ", end="", flush=True)

    def save_log(self) -> None:
        if not self.log["t"]:
            return
        folder = Path.home() / "harambot_logs"
        folder.mkdir(exist_ok=True)
        path = folder / time.strftime("%Y%m%d_%H%M%S.npz")
        np.savez(path, **{k: np.array(v) for k, v in self.log.items()}, transitions=np.array(self.ctl.log, dtype=object),
                 reason=np.array(self.end_reason), pushes=np.array(json.dumps(getattr(self, "pushes", []))))
        print(f"log: {path}", flush=True)


def check(root: Path, port: str, seconds: float) -> None:
    """Torque stays off: print the joint angles, the IMU's gravity and gyro in the torso frame, the torso height and
    the read times, so the servo direction and the IMU axes can be confirmed by moving the robot by hand."""
    from .imu import IMU
    from .kinematics import Kinematics
    from .servos import Servos

    robot, _ = load(root)
    servos, kin = Servos(robot, port), Kinematics(robot["kinematics"])
    imu = IMU(robot, quiet=servos.quiet)
    active = servos.active_joint_indices
    names = [robot["joints"][i]["name"] for i in active]
    print("Torque stays off. Torso frame: +x the robot's left, -y forward, +z up. Standing upright, gravity reads "
          "about (0, 0, -1); tipped nose down its y goes negative, tipped onto its left side its x goes positive. "
          "Each joint reads 0 in the CAD pose and moves the way the simulation's joint does (Studio shows them).")
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        t0 = time.monotonic()
        q = servos.angles()
        t1 = time.monotonic()
        gyro, gravity = imu.read()
        t2 = time.monotonic()
        lines = [f"servos {1000 * (t1 - t0):.1f} ms ({'sync read' if servos.sync_read else 'one read each'}), "
                 f"IMU {1000 * (t2 - t1):.2f} ms (sample {1000 * imu.age():.0f} ms old, {imu.stats['errors']} errors); "
                 f"replies read again {servos.stats['reread']}, positions reused "
                 f"{servos.stats['stale']} in {servos.stats['steps']} steps",
                 f"gravity {np.round(gravity, 3).tolist()}  gyro {np.round(gyro, 2).tolist()}  "
                 f"height {1000 * kin.height(q, gravity):.0f} mm"]
        lines += [f"  {n:22s} {np.degrees(a):7.1f} deg" for n, a in zip(names, q[active])]
        print("\n".join(lines) + "\n", flush=True)
        time.sleep(max(0.0, 0.5 - (time.monotonic() - t0)))
