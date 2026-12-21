"""Pi-side Studio motion session. Read one JSON command per line over SSH."""

from __future__ import annotations

import errno
import json
import math
import os
import select
import sys
import time
from collections import deque
from contextlib import ExitStack, redirect_stdout
from functools import partial
from itertools import islice
from statistics import median

CONTACT_TIMEOUT = 1.2
WALK_TIMEOUT = 0.45
WALK_ACCEL_STEPS = 12  # 240 ms at 50 Hz
WALK_BRAKE_STEPS = 10  # shortest forward release, including the final zero
WALK_BRAKE_MAX = 22  # at most 420 ms from the release tick to Stand
SIDE_STEP_ACCEL_STEPS = 2  # Side steps need to transfer weight sooner.
START_ERROR_DEG = 15.0
START_TILT_DEG = 12.0
HOLD_RAMP_SECONDS = 5.0
HOLD_FAST_RAMP_SECONDS = 1.45
PENDING_LIMIT = 8192
ZERO = (0.0, 0.0, 0.0)
# Below these commands the walk policy can cycle its gait with little translation.
DIRECTIONS = {
    "forward": (0.12, 0.0, 0.0),
    "backward": (-0.075, 0.0, 0.0),
    "left": (0.0, 0.08, 0.0),
    "right": (0.0, -0.08, 0.0),
}
SPEED_RANGE = (0.02, 0.25)  # m/s, Studio's speed slider; the walk policy's own ranges clip it per direction
TRICKS = ("dance", "kick", "chest_beat", "somersault", "reverse_somersault")
BIPED = ("stand", "walk", "run")
# Only these states accept steering. The push-up approach also uses knuckle_walk.
WALK_POLICY = {"stand": "walk", "walk": "walk", "fours": "knuckle_walk"}


def pose_input(pose):
    """Arm lifts, head yaw/pitch and signed forward swings, all expressed as fractions."""
    if not isinstance(pose, dict) or type(pose.get("stand_id")) is not int:
        raise ValueError("Missing Stand identifier.")
    levels = tuple(pose.get(key) for key in ("left", "right", "yaw", "pitch"))
    # Older phones only send shoulder roll. Missing pitch must release any previous swing.
    levels += (pose.get("left_forward", 0), pose.get("right_forward", 0))
    if any(type(v) not in (float, int) or not low <= v <= 1 for v, low in zip(levels, (0, 0, -1, -1, -1, -1))):
        raise ValueError("Invalid arm or head position.")
    return levels


def look_input(look):
    """The phone's obstacle view: a fraction of the neck pitch axis, negative up. Absent or zero is the policy's own head."""
    if look is None:
        return 0.
    if type(look) not in (float, int) or not -1 <= look <= 1:
        raise ValueError("Invalid head position.")
    return float(look)


class FilmSalute:
    """Right-arm gesture over the normal 50 Hz Stand loop. Never initiates a roll."""

    ARM = ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow")
    # Solved on the v1.1 model with mico.salute.salute_pose and thrown_pose.
    TEMPLE = (2.81056, .11627, .26484)
    THROW = (2.75308, -.28391, 0.)
    RAISE, HOLD, THROW_END, LOWER = 34, 64, 77, 114

    def __init__(self, indices):
        self.indices = indices
        self.tick = self.quiet = 0
        self.reached = False
        self.failed = False
        self.home = None

    @staticmethod
    def ease(x):
        x = max(0., min(1., x))
        return x*x*(3-2*x)

    def apply(self, previous, target, gyro, gravity):
        if self.home is None:
            self.home = tuple(previous[i] for i in self.indices)
        t = self.tick
        self.tick += 1
        if t >= self.LOWER:
            return
        rise = self.ease(t / self.RAISE)
        out = self.ease((t - self.HOLD) / (self.THROW_END - self.HOLD))
        down = self.ease((t - self.THROW_END) / (self.LOWER - self.THROW_END))
        for i, home, a, b in zip(self.indices, self.home, self.TEMPLE, self.THROW):
            goal = home + rise * (a + out * (b-a) - home)
            target[i] = goal + down * (target[i] - goal)

    def settled(self, q, gravity, gyro):
        if self.home is None:
            return False
        def close(pose, tolerance):
            return all(abs(q[i]-a) < tolerance for i, a in zip(self.indices, pose))
        if self.RAISE <= self.tick <= self.HOLD and close(self.TEMPLE, .15):
            self.reached = True
        steady = (self.tick >= self.LOWER and close(self.home, .14) and -gravity[2] > .99
                  and gyro is not None and sum(float(v)**2 for v in gyro) < .5**2)
        self.quiet = self.quiet + 1 if steady else 0
        return self.quiet >= 12


class StandPose:
    """Blend phone input over Stand without editing the policy's own target history."""

    # Both shoulder axes are mirrored. Forward is negative pitch on the left.
    # Positive yaw looks left and negative neck pitch looks up.
    # Each entry gives the target at full input and the maximum step in degrees before
    # the 50 Hz filter. Stand applies extra smoothing to arm targets.
    AXES = (("left_shoulder_roll", 135, 4), ("right_shoulder_roll", -135, 4),
            ("neck_yaw", 60, 2), ("neck_pitch", 30, 2),
            ("left_shoulder_pitch", -60, 4), ("right_shoulder_pitch", 60, 4))
    NEUTRAL = (0.,) * len(AXES)
    HANDOFF_STEP = math.radians(7)
    BALANCE_FADE_STEPS = 25  # Half a second at 50 Hz.
    LEAN_DEADBAND = .06  # Horizontal component of unit gravity, about 3.4 degrees per axis.
    BALANCE_LEAD_S = .07
    GESTURE_RAMP = 5  # ticks from rest to the manual rate limit at 50 Hz
    RECENTER = .04  # fraction of the initial tilt reference removed per tick while posing
    READY_TICKS = 10  # Require 200 ms of steady Stand before responding to a new tip.
    BRACE_RATE = .34  # torso angular speed, rad/s
    # Extra knee flexion in Stand, rad (0: the policy's own stance). Hip pitch and ankle take half each, so the
    # torso stays upright over the feet and only comes down. It fades in and out at CROUCH_STEP per 50 Hz step, and
    # the policy sees the legs without it (as HIDE_POSED), so it does not answer the lower stance.
    CROUCH = 0.
    CROUCH_STEP = .01
    STEP_PITCH_RATE = .95
    STEP_ROLL_RATE = 1.35
    # During a head movement the initial pitch spike can precede any real lean.
    PITCH_CONFIRM = .065  # about 3.7 degrees toward the tip
    PITCH_FOLLOW = .70  # rad/s on the following tick, with at least 2 degrees of lean
    PITCH_EMERGENCY = 1.65  # retain immediate response to a fast one-way tip
    ROCK_ANKLE_LEAD_S = .035
    ROCK_TICKS = 12  # 240 ms covers a full cycle of the measured 6 Hz rocking
    NET_TICKS = 8  # net rotation across one 6.25 Hz cycle at 50 Hz
    ROCK_RATE = .20  # ignore small gyro sign changes, rad/s
    ROCK_LEAN = .08  # resume the usual fast catch beyond about 4.6 degrees
    # The obstacle view (2026-12-14): the phone asks for the head a little higher, in Stand and through Walk, so the
    # nose camera sees further than the floor at the feet. It is an offset on the policy's own neck pitch target,
    # hidden from the policy like the crouch, and is no phone pose: arms, braces and the wave treat Stand as before.
    LOOK_STATES = ("stand", "walk")
    LOOK_STEP = math.radians(.5)  # per 50 Hz step: 8 degrees take a third of a second
    CAMERA_DOWN = math.radians(33.4)  # the lens below level with the neck at zero (NOSE_DIR, mico_robot.py)

    def __init__(self, joints, active):
        names = [j["name"] for j in joints]
        from .dj_motion import DJ
        self.dj = DJ(joints) if all(n in names and names.index(n) in active for n in DJ.names) else None
        self.salute = None
        self.salute_indices = []
        self.last_gyro = None
        if all(n in names and names.index(n) in active for n in FilmSalute.ARM):
            indices = [names.index(n) for n in FilmSalute.ARM]
            if all(joints[i]["lo"] <= angle <= joints[i]["hi"]
                   for pose in (FilmSalute.TEMPLE, FilmSalute.THROW) for i, angle in zip(indices, pose)):
                self.salute_indices = indices
        self.axes = []
        for name, degrees, step in self.AXES:
            i = names.index(name)
            if i not in active:
                raise ValueError(f"Inactive joint: {name}")
            self.axes.append((i, math.radians(degrees), math.radians(step), joints[i]["lo"], joints[i]["hi"]))
        self.roll_for_pitch = {names.index(f"{side}_shoulder_pitch"): names.index(f"{side}_shoulder_roll")
                               for side in ("left", "right")}
        by_name = {name: i for i, name in enumerate(names) if i in active}
        self.limbs = []
        for side, sign in (("left", 1), ("right", -1)):
            keys = [f"{side}_{joint}" for joint in
                    ("hip_roll", "hip_pitch", "knee", "ankle", "shoulder_pitch", "shoulder_roll")]
            if all(key in by_name for key in keys):
                self.limbs.append((sign, tuple(by_name[key] for key in keys)))
        self.bounds = {i: (joints[i]["lo"], joints[i]["hi"]) for _, limb in self.limbs for i in limb}
        self.limited = set()
        self.pose_steps = {}  # last manual increment per axis, before the arm filter
        self.offsets = {}  # joint: (written target - the policy's target, its rate) on the joints the phone holds
        self.crouch = 0.  # the knee flexion added now, rad
        self.crouched = {}  # joint: the offset the crouch put on its target at the last apply
        self.look_axis = self.axes[[name for name, *_ in self.AXES].index("neck_pitch")]
        self.look = 0.  # asked by the phone: a fraction of the neck pitch axis, negative up
        self.look_offset = self.look_seen = 0.  # rad on the policy's neck pitch target now, and at the last write
        self.session = None
        self.levels = self.NEUTRAL
        self.reference = None
        self.balance_weight = 0.
        self._reset_recovery()

    def _reset_recovery(self):
        self.steady_ticks = 0
        self.recovery = None
        self.recovery_tick = 0
        self.gesture_ticks = 0
        self.roll_damping = 0
        self.tip_rates = deque(maxlen=self.ROCK_TICKS)
        self.head_ticks = self.pitch_damping = 0
        self.swing_side = None
        self.legs_seen = None

    def enable(self, enabled):
        # A late drag must not carry over to another Stand, even after a short timing hold.
        self.session = time.monotonic_ns() if enabled else None
        self.pose_steps.clear()
        self.levels = self.NEUTRAL
        self.reference = None
        self.balance_weight = 0.
        self.offsets = {}
        self._reset_recovery()

    # The policy observes every servo's angle and speed. It was never trained with an arm or the head held away
    # from its own targets, and answered a phone pose with the whole body (2026-12-13). While the phone holds a
    # joint, the policy sees it as if its own target had been written there: the measured angle less the offset
    # the pose put on the written target (the measured speed is kept). False: the measured joints, as before.
    HIDE_POSED = True

    def wrote(self, written, policy, dt):
        """After each write: keep the offset on each joint the phone holds, for the next observation."""
        previous, self.offsets = self.offsets, {}
        for i, offset in self.crouched.items():
            self.offsets[i] = (offset, (offset - previous.get(i, (0., 0.))[0]) / dt)
        if self.look_offset or self.look_seen:
            self.offsets[self.look_axis[0]] = (self.look_offset, (self.look_offset - self.look_seen) / dt)
        self.look_seen = self.look_offset
        if not self.HIDE_POSED:
            return
        # Angles only: the policy keeps the measured speeds. Taking the pose's rate off them as well fed the policy's
        # own arm output straight back to it, and the leg targets chattered (2-4.6 deg reversals for up to 9 s in
        # tests/test_stand_balance.py's fitted trials, 8 of 10 failing; angles only: 10 of 10 pass).
        for i in self.limited:
            self.offsets[i] = (float(written[i] - policy[i]), 0.)

    def observed(self, q, dq):
        """Servo angles and speeds for the policy's observation (see HIDE_POSED); the inputs are not changed."""
        # Save unmodified encoders before hiding the crouch. Only used on a near-straight catch.
        if len(self.limbs) == 2:
            self.legs_seen = tuple(tuple(float(q[i]) for i in limb[:4]) for _, limb in self.limbs)
        if not self.offsets:
            return q, dq
        q, dq = q.copy(), dq.copy()
        for i, (offset, rate) in self.offsets.items():
            q[i] -= offset
            dq[i] -= rate
        return q, dq

    def apply(self, state, previous, desired, *, gyro=None, gravity=None):
        """Bound each lift and the handoff back to the policy before normal target smoothing."""
        self.last_gyro = gyro
        desired = self._look(state, desired)
        enabled = state == "stand" and self.session is not None
        levels = self.levels if enabled else self.NEUTRAL
        dj = self.dj if self.dj and self.dj.stage != "stand" else None
        if dj and enabled:
            desired = dj.apply(self, previous, desired)
        if self.limited and state in ("fours", "pushup_down"):
            # The hands must land with the leg fold. A leftover manual shoulder
            # handoff can delay one arm well past contact. Normal slew limits still apply.
            self.limited.difference_update(self.roll_for_pitch, self.roll_for_pitch.values())
        if self.salute is not None and enabled:
            desired = desired.copy()
            self.salute.apply(previous, desired, gyro, gravity)
            self.limited.update(self.salute.indices)
        feedback = enabled and gravity is not None and gyro is not None and len(self.limbs) == 2
        if feedback:
            # Body +X points left and -Y forward. The gyro anticipates lean so a
            # push or a slow tip on uneven ground can engage assistance before a large tilt.
            projected = (gravity[0] + self.BALANCE_LEAD_S * gyro[1],
                         gravity[1] - self.BALANCE_LEAD_S * gyro[0])
            lean = max(abs(projected[0]), abs(projected[1]))
            self.balance_weight = max(0., self.balance_weight - 1 / self.BALANCE_FADE_STEPS,
                                      min(1., (lean - self.LEAN_DEADBAND) / self.LEAN_DEADBAND))
        else:
            self.balance_weight = 0.
            self.reference = None
        if feedback and gravity[2] < -.5:
            posing = any(levels) or bool(self.limited)
            self.gesture_ticks = self.BALANCE_FADE_STEPS if posing else max(0, self.gesture_ticks - 1)
            moving_head = any(levels[2:4]) or any(axis[0] in self.limited for axis in self.axes[2:4])
            self.head_ticks = self.BALANCE_FADE_STEPS if moving_head else max(0, self.head_ticks - 1)
            self._sense_tip(gyro, gravity, posing)
            if self.roll_damping and not self.recovery:
                # With the arms up the hips lag the target by 40-60 ms. Predicting
                # roll another 70 ms ahead fed the 6 Hz oscillation. Use measured
                # tilt near upright, restoring the lead on release or a large lean.
                blend = min(1., self.roll_damping / self.ROCK_TICKS,
                            max(0., 2. - abs(gravity[0]) / self.LEAN_DEADBAND))
                projected = (projected[0] - blend * self.BALANCE_LEAD_S * gyro[1], projected[1])
        else:
            self._reset_recovery()
        self.legs_seen = None
        goal = self.CROUCH if enabled and len(self.limbs) == 2 else 0.
        self.crouch += max(-self.CROUCH_STEP, min(self.CROUCH_STEP, goal - self.crouch))
        self.crouched = {}
        if not any(levels) and not self.limited and not self.balance_weight and not self.recovery and not self.crouch:
            self.reference = None
            return desired
        result = desired.copy()
        if self.crouch:
            for sign, (_, hip, knee, ankle, _, _) in self.limbs:
                for i, share in ((hip, .5), (knee, 1.), (ankle, -.5)):
                    lo, hi = self.bounds[i]
                    wanted = max(lo, min(hi, result[i] + sign * share * self.crouch))
                    self.crouched[i] = wanted - result[i]
                    result[i] = wanted
        # The persistent crouch can keep the first tilt sample from startup.
        # Re-anchor at gesture onset, leaving active balance corrections alone.
        if any(levels) and not self.limited and not self.balance_weight and not self.recovery:
            self.reference = None
        offset = 0.
        for (i, extent, step, lo, hi), level in zip(self.axes, levels):
            if dj and enabled and i in dj.ids:
                offset = max(offset, .2)
                continue
            if self.salute is not None and i in self.salute.indices:
                continue
            if level:
                self.limited.add(i)
                if i in self.roll_for_pitch:
                    # Pitch moves the hand the other way above shoulder height.
                    # Project onto the forward axis, fading through zero at horizontal.
                    level *= math.cos(previous[self.roll_for_pitch[i]])
            elif i not in self.limited:
                continue
            end = max(lo, min(extent if level >= 0 else -extent, hi))
            goal = desired[i] + abs(level) * (end - desired[i])
            if state != "stand":
                step = self.HANDOFF_STEP
            delta = goal - previous[i]
            if enabled and self.salute is None and not self.recovery:
                move = self._gesture_step(i, delta, step)
            else:
                self.pose_steps.pop(i, None)
                move = max(-step, min(step, delta))
            result[i] = max(lo, min(hi, previous[i] + move))
            # Start fading gesture assistance when the stick is released.
            # A measured tip can still call for full assistance immediately.
            if level:
                offset = max(offset, abs(result[i] - desired[i]))
            if not level and abs(delta - move) < 1e-9:
                self.limited.discard(i)
                self.pose_steps.pop(i, None)
        if feedback:
            self.balance_weight = max(self.balance_weight, min(1., offset / .2))
            self._balance(result, gravity, projected)
            if self.recovery:
                self._catch(result)
        return result

    def _gesture_step(self, i, delta, step):
        """Accelerate, brake and reverse a manual axis within its original speed limit."""
        last = self.pose_steps.get(i, 0.)
        accel = step / self.GESTURE_RAMP
        # At increment v, stopping over n ticks consumes n*v - accel*n*(n-1)/2.
        # Choose the largest v that still leaves room to brake at the requested pose.
        n = max(1, math.ceil(math.sqrt(.25 + 2 * abs(delta) / accel) - .5))
        speed = min(step, abs(delta) / n + accel * (n - 1) / 2)
        move = max(last - accel, min(last + accel, math.copysign(speed, delta)))
        self.pose_steps[i] = move
        return move

    def _look(self, state, desired):
        """Ease the head to the height the phone asked for; a head pose from the phone starts from there."""
        i, extent, _, lo, hi = self.look_axis
        goal = self.look * extent if state in self.LOOK_STATES else 0.
        self.look_offset += max(-self.LOOK_STEP, min(self.LOOK_STEP, goal - self.look_offset))
        if not self.look_offset:
            return desired
        desired = desired.copy()
        desired[i] = max(lo, min(hi, desired[i] + self.look_offset))
        return desired

    def camera_pitch(self, q, gravity):
        """Degrees the nose camera looks below level: its mount, the measured neck pitch and the torso's lean."""
        lean = math.atan2(-gravity[1], -gravity[2])
        return math.degrees(self.CAMERA_DOWN + q[self.look_axis[0]] + lean)

    def _rocking(self, axis, lean):
        """Check for repeated reversals without sustained tipping in the current direction."""
        if abs(lean) >= self.ROCK_LEAN:
            return False
        last = turns = 0
        total = 0.
        for i, sample in enumerate(reversed(self.tip_rates)):
            rate = sample[axis]
            if i < self.NET_TICKS:
                total += rate
            if abs(rate) >= self.ROCK_RATE:
                direction = 1 if rate > 0 else -1
                turns += last * direction < 0
                last = direction
        if turns < 2:
            return False
        # A reversal heading back toward the starting angle is still rocking.
        travel = total * .02 * math.copysign(1., self.tip_rates[-1][axis])
        return travel < self.ROCK_LEAN

    def _sense_tip(self, gyro, gravity, posing):
        """React to measured roll and pitch rates, independent of the source of the push."""
        forward, left = gyro[:2]
        speed = math.hypot(forward, left)
        guarding = self.gesture_ticks or self.roll_damping
        rocking_roll = False
        if guarding:
            self.tip_rates.append((float(forward), float(left)))
            rocking_roll = self._rocking(1, gravity[0])
            rocking_pitch = self.head_ticks and self._rocking(0, gravity[1])
            self.pitch_damping = 2 * self.ROCK_TICKS if rocking_pitch else max(0, self.pitch_damping - 1)
            # Keep damping through a release while rocking persists. After a
            # quiet cycle, bring the prediction back over the following cycle.
            self.roll_damping = 2 * self.ROCK_TICKS if rocking_roll else max(0, self.roll_damping - 1)
        else:
            self.tip_rates.clear()
            self.pitch_damping = 0
        # A deliberate gesture can rotate the torso. Reserve a catch step for
        # fast tipping and keep the requested shoulder axes under manual control.
        if posing and self.recovery and not self.recovery[0]:
            self._reset_recovery()
        if not self.recovery and self.steady_ticks < self.READY_TICKS:
            self.steady_ticks = self.steady_ticks + 1 if speed < .15 and gravity[2] < -.97 else 0
            return
        # A developing shove can turn an arm brace into a step. Keep the chosen
        # support leg through landing so the rebound cannot initiate another step.
        step = abs(forward) >= self.STEP_PITCH_RATE or abs(left) >= self.STEP_ROLL_RATE
        if guarding and (step or (not posing and speed >= self.BRACE_RATE)):
            # Keep an immediate response to a one-way tip on either axis.
            if self._rocking(0, gravity[1]):
                forward = 0.
            if rocking_roll:
                left = 0.
            speed = math.hypot(forward, left)
            step = abs(forward) >= self.STEP_PITCH_RATE or abs(left) >= self.STEP_ROLL_RATE
        if self.recovery and (self.recovery[0] or not step or self.recovery_tick > 5):
            return
        if self.head_ticks and not self.recovery and abs(left) < self.STEP_ROLL_RATE:
            # Require lean in the direction of travel. A continuing, slightly slower tip can
            # confirm the previous sample. Never promote a rejected oscillation into a step.
            direction = math.copysign(1., forward)
            lean = -gravity[1] * direction
            continuing = (abs(forward) >= self.PITCH_FOLLOW and lean >= .035 and len(self.tip_rates) >= 2
                          and self.tip_rates[-2][0] * direction >= self.STEP_PITCH_RATE
                          and not self._rocking(0, gravity[1]))
            if step and abs(forward) < self.PITCH_EMERGENCY and lean < self.PITCH_CONFIRM and not continuing:
                return
            step = step or continuing
        if step or (not posing and speed >= self.BRACE_RATE):
            if step and self.head_ticks and abs(left) < .35 * abs(forward):
                self.swing_side = self._swing_leg(gravity)
            self.recovery = (step, forward / speed, left / speed)
            self.recovery_tick = 0

    def _swing_leg(self, gravity):
        """Keep the lower foot planted in a near-straight catch. This is a geometric proxy for load."""
        lean = gravity[0]
        if self.legs_seen is not None:
            # v1.1 kinematic offsets in mm, projected along gravity for small hip yaw.
            # The foot box extends 37 mm from the sole centre towards toe and heel.
            depths = []
            for sign, (roll, hip, knee, ankle) in zip((1, -1), self.legs_seen):
                pitch = -gravity[1] + sign * hip
                shin = pitch - sign * knee
                foot = shin - sign * ankle
                length = 50 * math.cos(pitch) + 44 * math.cos(shin) + 33 * math.cos(foot)
                length += 37 * abs(math.sin(foot))
                depths.append(17 * sign * lean + 28.15 * sign * math.sin(lean - roll)
                              + length * math.cos(lean - roll))
            gap = depths[0] - depths[1]
            if abs(gap) > 1.5:
                return -1 if gap > 0 else 1
        # Similar heights: use the lean and the last 100 ms of lateral movement.
        rates = list(self.tip_rates)[-5:]
        motion = sum(y for _, y in rates) / max(1, len(rates))
        return 1 if lean + .08 * motion >= 0 else -1

    def _catch(self, target):
        """Swing the arms to counter the tip. For a fast tip, lift and reach with the falling-side leg."""
        step, forward, left = self.recovery
        tick = self.recovery_tick
        # Rise in 40 ms, hold through foot placement, then blend back into the
        # policy over 360 ms. The ordinary servo rate limits still apply.
        end = 32 if step else 28
        weight = min(1., (tick + 1) / 2., (end - tick) / 18.)
        lift = max(0., min(1., (tick + 1) / 2., (8 - tick) / 4.))
        for sign, indices in self.limbs:
            roll, hip, knee, ankle, pitch, shoulder = indices
            if step:
                swing = sign == (self.swing_side or (1 if left >= 0 else -1))
                reach = .5 * forward * weight if swing else 0.
                target[hip] += sign * (.06 * weight - reach)
                target[knee] += sign * (.12 * weight + (.35 * lift if swing else 0.))
                target[ankle] -= sign * (.06 * weight + reach)
                target[roll] += .36 * left * weight * (1. if swing else -.2)
            if pitch not in self.limited:
                target[pitch] += sign * forward * weight * (1. if step else .55)
            if shoulder not in self.limited:
                target[shoulder] += sign * weight * ((.4 if step else .09) + .6 * abs(left))
            for i in indices:
                lo, hi = self.bounds[i]
                target[i] = max(lo, min(hi, target[i]))
        self.recovery_tick += 1
        if self.recovery_tick >= end:
            self._reset_recovery()

    def _balance(self, target, gravity, projected):
        """Counter a shift in load with bounded hip and ankle corrections."""
        if self.reference is None:
            # Start from the pre-motion stance without adopting a large lean.
            limit = self.LEAN_DEADBAND
            self.reference = tuple(max(-limit, min(limit, g)) for g in gravity[:2])
        if self.pose_steps and any(self.levels) and not self.recovery:
            # Start at the settled posture, then ease toward upright so a lean
            # at gesture onset does not become a permanent set point. Freeze
            # the reference on release while the assist fades out.
            self.reference = tuple(g * (1. - self.RECENTER) for g in self.reference)
        roll = self.reference[0] - projected[0]
        pitch = self.reference[1] - projected[1]
        ankle = -pitch
        if self.pitch_damping and not self.recovery:
            # During repeated pitch reversals, reduce only the ankle prediction. Keep hip feedback,
            # the measured lean and the full response near a sustained tip.
            weight = min(1., self.pitch_damping / self.ROCK_TICKS,
                         max(0., 2. - abs(gravity[1]) / self.LEAN_DEADBAND))
            ankle += weight * (self.BALANCE_LEAD_S - self.ROCK_ANKLE_LEAD_S) * self.last_gyro[0]
        # Bound each residual before the usual joint limits and 50 Hz filters.
        correction = (max(-.08, min(.08, 1.2 * roll)), max(-.06, min(.06, .5 * pitch)),
                      max(-.08, min(.08, ankle)))
        for sign, indices in self.limbs:
            for i, change in zip((indices[0], indices[1], indices[3]),
                                 (correction[0], sign * correction[1], sign * correction[2])):
                lo, hi = self.bounds[i]
                target[i] = max(lo, min(hi, target[i] + self.balance_weight * change))


def slow_forward_walk(command):
    """Keep short taps, side steps, reversing and turning in place responsive."""
    forward, side, _ = command
    return forward >= .06 and abs(side) <= forward


def walk_stop_steps(phase, stride_steps):
    """Finish a forward slowdown near a change of support, before Stand resets the gait clock."""
    # The last tick enters Stand and therefore does not advance the walking clock.
    earliest = WALK_BRAKE_STEPS - 1
    extra = ((-phase - earliest / stride_steps) % .5) * stride_steps
    return min(WALK_BRAKE_MAX, WALK_BRAKE_STEPS + round(extra))


def walk_input(direction, speed):
    """Validate steering, legacy phone vectors, Studio arrows and neutral."""
    if isinstance(direction, dict):
        # Both axes are signed fractions of the active policy limits. A zero command
        # must use neutral so releases and the timing-hold interlock stay unambiguous.
        if (speed is not None or direction.keys() != {"drive", "turn"}
                or any(type(v) not in (int, float) or not -1 <= v <= 1 for v in direction.values())
                or not any(direction.values())):
            raise ValueError("Invalid joystick steering.")
        return direction
    if speed is not None and (type(speed) not in (int, float) or not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]):
        raise ValueError("Walk speed out of range.")
    if isinstance(direction, list):
        if (speed is None or len(direction) != 2
                or any(type(v) not in (int, float) or not -1 <= v <= 1 for v in direction)
                or not math.isclose(math.hypot(*direction), 1.0, abs_tol=1e-5)):
            raise ValueError("Invalid joystick direction.")
        return tuple(direction)
    if direction is not None and (not isinstance(direction, str) or direction not in DIRECTIONS):
        raise ValueError("Unknown walk direction.")
    return direction


def standing_policies(tasks, *, wave=False, monkey=True):
    policies = ["stand"]
    if wave:
        policies.append("wave")
    if "posture" in tasks:
        policies.append("sit")
    if "knuckle_walk" in tasks:
        policies.append("fours")
        if "pushup" in tasks:
            policies.append("pushup")
    policies.extend(task for task in TRICKS if task in tasks)
    if (monkey and "reverse_somersault" in tasks and "knuckle_walk" in tasks
            and ("recovery" in tasks or "getup" in tasks)):
        policies.append("reverse_somersault_monkey")
    return policies


def available_policies(controller, *, wave=False):
    state, tasks = controller.state, controller.tasks
    if state in BIPED:
        return standing_policies(tasks, wave=wave and state == "stand",
                                 monkey=state == "stand" and getattr(controller, "can_roll_to_fours", False))
    if state == "fours":
        policies = ["stand"] if controller.task_of("fours_up") is not None else []
        if "pushup" in tasks:
            policies.append("pushup")
        return policies
    if state in ("sitting", "sitting_down", "dance", "pushup", "pushup_down"):
        return ["stand"]
    return []


class ControlSession:
    def __init__(self, fd, output, *, prepare=False):
        self.fd = fd
        self.output = output
        self.pending = b""
        self.last_contact = None
        self.direction = self.applied_direction = self.policy = None
        self.speed = self.applied_speed = None  # None: the fixed DIRECTIONS speeds
        self.walk_command = self.walk_from = self.walk_to = ZERO
        self.walk_step = self.walk_steps = WALK_ACCEL_STEPS
        self.walk_stopping = self.forced_neutral = False
        self.stop_reason = self.reported_state = None
        self.last_pulse = 0.0
        self.status_log = None
        self.waiting_for_plan = self.direction_blocked = False
        self.timing_hold = False
        self.stand_pose = None
        self.push_walk = None
        self.wave_available = self.wave_requested = self.waving = False
        self.view_tick = 0
        self.pose_plan = None
        self.pose_servos = None
        self.preparing = prepare
        self.start_requested = False
        self.armed = self.ended = False

    def emit(self, kind, **data):
        print(json.dumps({"type": kind, **data}), file=self.output, flush=True)

    def request_stop(self, reason):
        self.stop_reason = reason
        raise KeyboardInterrupt

    def read(self):
        # Limit the work in the 50 Hz loop and reject a backed-up command stream.
        for _ in range(4):
            if not select.select([self.fd], [], [], 0)[0]:
                break
            chunk = os.read(self.fd, PENDING_LIMIT)
            if not chunk:
                self.request_stop("Studio disconnected.")
            self.pending += chunk
            if len(self.pending) > PENDING_LIMIT:
                raise RuntimeError("The Studio command stream overflowed.")
            while b"\n" in self.pending:
                line, self.pending = self.pending.split(b"\n", 1)
                message = json.loads(line)
                kind = message["type"]
                if kind == "stop":
                    self.request_stop("Stopped in Studio.")
                if kind == "heartbeat":
                    speed = message.get("speed")
                    direction = walk_input(message.get("direction"), speed)
                    look = look_input(message.get("look"))
                    if self.stand_pose is not None:
                        self.stand_pose.look = look
                    dj = getattr(self.stand_pose, "dj", None)
                    if dj and "dj" in message and self.stand_pose.session == message["dj"]["stand"]:
                        cue = message["dj"]
                        dj.command(cue["stand"],cue["action"],cue.get("seconds",0.))
                    elif dj and dj.stage != "stand":
                        dj.retreat("control released")
                        message.pop("pose",None)
                        direction = None
                    if message.get("disconnected") and not self.forced_neutral:
                        self._last_dj = None
                    if "pose" in message:
                        pose = message["pose"]
                        levels = pose_input(pose)
                        if (self.stand_pose is None or pose["stand_id"] != self.stand_pose.session
                                or direction is not None or self.direction is not None or self.policy is not None):
                            continue
                        self.stand_pose.levels = levels
                    self.speed = speed
                    self.forced_neutral = message.get("disconnected", False)
                    self.last_contact = time.monotonic()
                    if direction is None:
                        self.direction_blocked = False
                    elif self.timing_hold:
                        self.direction_blocked = True
                    if not self.direction_blocked:
                        self.direction = direction
                elif kind == "policy":
                    if self.timing_hold:
                        self.emit("policy", policy=message["policy"], accepted=False,
                                  message="Motion is paused while Harambot recovers its timing.")
                    else:
                        self.policy = message["policy"]
                elif kind == "pose_plan" and self.waiting_for_plan:
                    self.pose_plan = message
                elif kind == "hold" and self.preparing:
                    self.start_requested = True
                else:
                    raise ValueError("Unknown Studio command.")

    def guard(self):
        now = time.monotonic()
        if self.last_contact is not None and now - self.last_contact > CONTACT_TIMEOUT:
            self.request_stop("Lost the Studio connection.")
        self.read()
        if self.last_contact is None:
            self.request_stop("Studio control was never established.")
        if now - self.last_contact > WALK_TIMEOUT:
            self.direction = None
            self.forced_neutral = True
            if self.stand_pose is not None:
                self.stand_pose.levels = self.stand_pose.NEUTRAL
                self.stand_pose.look = 0.

    def arm(self, runtime, actual, pose, gravity):
        import numpy as np

        from pose_setup_pi import tilt_degrees

        servos = runtime.servos
        active = servos.active_joint_indices
        stale = [sid for sid in servos.ids if servos._stale[sid]]
        if stale:
            raise RuntimeError(f"No fresh position from servo IDs {', '.join(map(str, stale))}. Try again.")
        # A servo turned by hand past its 0/4095 seam counts on (4540 seen on ID 30, 2026-12-04): a goal inside
        # 0..4095 would then send it the long way round, so torque stays off until the joint is turned back.
        past = [f"{sid} (reads {servos._raw[sid]})" for sid in servos.ids if not 0 <= servos._raw[sid] <= 4095]
        if past:
            raise RuntimeError(f"Servo ID {', '.join(past)} was turned past its end. Move that joint back toward "
                               "the standing pose, or power the robot off and on, then try again.")
        # 2026-12-04 (the user): start as the terminal run does, from whatever pose the supported robot
        # is in. Before, this refused unless upright (12 deg) and within 15 deg of the standing pose.
        if not np.isfinite(pose[active]).all() or not np.isfinite(actual[active]).all():
            raise RuntimeError("A joint position could not be read before enabling torque.")
        tilt_degrees(gravity)  # raises on an invalid orientation reading
        self.guard()
        self.direction = self.policy = None
        self.emit("ramping")
        self.armed = True

    def verify_armed(self, runtime):
        from pose_setup_pi import torque_mismatches

        if wrong := torque_mismatches(runtime.servos, 1):
            raise RuntimeError(f"Torque enable did not verify on servo IDs {', '.join(map(str, wrong))}.")

    def check_ramp(self, gravity):
        from pose_setup_pi import tilt_degrees

        self.guard()
        tilt_degrees(gravity)  # the torso is held by hand in the ramp: only an invalid reading stops it

    def pulse(self):
        now = time.monotonic()
        if now - self.last_pulse >= 1.0:
            # The policy loop already reads one servo per step. Report a recent sweep
            # once per second without any extra bus transactions.
            if self.status_log:
                volts = median(sample[1] for sample in islice(reversed(self.status_log), 19))
                self.emit("pulse", voltage_v=volts)
            else:
                self.emit("pulse")
            self.last_pulse = now

    VIEW_EVERY = 3  # 50 Hz steps between camera angles sent to the phone: 60 ms

    def view(self, q, gravity):
        """While the phone holds the obstacle view, tell it where the camera points: its depth scale hangs on it."""
        pose = self.stand_pose
        if pose is None or not pose.look or q is None or gravity is None:
            self.view_tick = 0
            return
        self.view_tick += 1
        if self.view_tick % self.VIEW_EVERY == 1:
            self.emit("view", pitch_deg=round(pose.camera_pitch(q, gravity), 2))

    def keep_positioning(self):
        self.guard()
        self.pulse()
        return True

    def request_pose_plan(self, snapshot, tick=None):
        """`tick` runs every pass while waiting: the powered hold's guards, when torque is on."""
        self.pose_plan = None
        self.waiting_for_plan = True
        self.emit("plan_request", **snapshot)
        deadline = time.monotonic() + 14.
        try:
            while self.pose_plan is None:
                self.keep_positioning()
                if tick is not None:
                    tick()
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out checking the route to the default pose.")
                if self.pose_plan is None:
                    time.sleep(.04)
        finally:
            self.waiting_for_plan = False
        if "error" in self.pose_plan:
            raise RuntimeError(self.pose_plan["error"])
        return self.pose_plan["path"]

    def wait_to_hold(self, servos, sensor, boot):
        """Torque off, waiting for Hold. The robot may be moved: the route is found after the freeze."""
        from pose_setup_pi import PERIOD, angles, health, tilt, voltage

        next_health = 0.
        i = 0
        while True:
            self.keep_positioning()
            now = time.monotonic()
            angles(servos)
            if tilt(sensor) > 25.:
                raise RuntimeError("Support Harambot upright before positioning.")
            voltage(servos, servos.ids[i % len(servos.ids)])
            if now >= next_health:
                health(boot)
                next_health = now + .8
            if not i:
                self.emit("prepared")
            i += 1
            if self.start_requested:
                return
            time.sleep(max(0., now + PERIOD - time.monotonic()))

    def position(self, runtime, pose, *, full_servos, cfg, boot):
        import numpy as np
        from pose_setup_pi import (PERIOD, ROOT, PoseMoved, angles, health, ramp_pose, ramp_segments, tilt,
                                   torque_mismatches)

        from . import stock_wave
        from .motion_profile import POSITION_MAX_SPEED

        self.pose_servos = full_servos
        sensor = runtime.imu
        commanded = runtime.servos.active_joint_indices
        target_pose = full_servos.default_angles.copy()
        target_pose[commanded] = pose[commanded]
        joints = [dict(j, default=float(default)) for j, default in zip(cfg["joints"], target_pose)]
        try:
            wave, arm_servos = stock_wave.prepare(ROOT, cfg, target_pose, full_servos)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Wave unavailable: {error}", flush=True)
            wave = arm_servos = None

        max_speed = POSITION_MAX_SPEED
        fast_route = False

        def plan(start, tick=None):
            nonlocal fast_route
            path = np.asarray(self.request_pose_plan({"model": cfg["body_model_hash"], "joints": joints,
                                                     "q": start.tolist()}, tick), dtype=float)
            if (path.ndim != 2 or path.shape[1] != len(pose) or not 2 <= len(path) <= 6
                    or not np.isfinite(path).all() or not np.allclose(path[0], start, atol=1e-8, rtol=0)
                    or not np.allclose(path[-1], target_pose, atol=1e-8, rtol=0)):
                raise RuntimeError("The default pose route did not match the robot.")
            minimum_time = sum(seconds for _, _, seconds in ramp_segments(path, max_speed=max_speed, min_segment=.12))
            fast_route = minimum_time <= HOLD_FAST_RAMP_SECONDS
            return (path, HOLD_FAST_RAMP_SECONDS if fast_route else HOLD_RAMP_SECONDS,
                    .12 if fast_route else .35)

        def arm(_seconds):
            # Torque comes on next, holding the joints where they are while the route is checked.
            self.preparing = False
            self.armed = True
            self.emit("frozen")

        self.guard()
        if tilt(sensor) > 25.:
            raise RuntimeError("Support Harambot upright before positioning.")
        if self.preparing:
            # Torque off: show that a route exists from about here, then wait for Hold. The
            # route that is driven is planned again from the frozen pose (ramp_pose, replan).
            plan(angles(full_servos))
            self.wait_to_hold(full_servos, sensor, boot)
            health(boot)
            if wrong := torque_mismatches(full_servos, 0):
                raise RuntimeError(f"Torque changed before positioning on servo IDs {', '.join(map(str, wrong))}.")
        for attempt in range(3):
            try:
                target, sample, feedback = ramp_pose(
                    full_servos, sensor, None, boot, arm=arm, keep_going=self.keep_positioning,
                    max_speed=max_speed, include_feedback=True, replan=plan,
                    on_ramp=lambda seconds: self.emit("ramping", seconds=round(seconds, 1)),
                )
                break
            except PoseMoved:
                if self.armed or attempt == 2:
                    raise

        self.direction = self.policy = None
        start_time = time.monotonic()
        settled_since = None
        settle_seconds = .08 if fast_route else .6
        ready = False

        def show_hold(kind):
            self.reported_state = "hold"
            self.emit(kind, state="hold", can_walk=self.can_walk(runtime.ctl),
                      policies=standing_policies(runtime.ctl.tasks, wave=wave is not None,
                                                 monkey=getattr(runtime.ctl, "can_roll_to_fours", False)))

        while True:
            self.keep_positioning()
            now = time.monotonic()
            error, _ = sample(target, now)
            if not ready:
                settled_since = (now if settled_since is None else settled_since) if error <= 3. else None
                if settled_since is not None and now - settled_since >= settle_seconds:
                    show_hold("ready")
                    self.direction = self.policy = None
                    ready = True
                elif now - start_time >= .6 and error > 3.:
                    raise RuntimeError(f"The default pose did not settle within three degrees ({error:.1f}).")
            if ready and self.policy == "wave":
                self.policy = None
                if wave is None or self.direction is not None or error > 3. or tilt(sensor) > 8.:
                    self.emit("policy", policy="wave", accepted=False,
                              message="Wave requires a steady default pose with the torso supported upright.")
                    continue
                if wrong := torque_mismatches(full_servos, 1):
                    raise RuntimeError(f"Torque changed before the wave on servo IDs {', '.join(map(str, wrong))}.")
                self.emit("policy", policy="wave", accepted=True)
                self.emit("state", state="wave", can_walk=False, policies=[])
                max_tilt = math.degrees(math.acos(cfg["thresholds"]["standing_up"]))
                stock_wave.play(wave, arm_servos, target, feedback, self.keep_positioning, max_tilt=max_tilt)
                self.direction_blocked = self.direction is not None
                self.direction = self.policy = None
                self.emit("policy", policy="wave", accepted=True, message="Wave complete.")
                show_hold("state")
                continue
            if ready and (self.direction is not None or self.policy is not None):
                if tilt(sensor) <= 8. and error <= 4.:
                    return full_servos.ids
                self.direction_blocked = self.direction is not None
                self.direction = self.policy = None
                self.emit("blocked", message="Bring the supported torso upright before starting a policy or walking.")
            time.sleep(max(0., now + PERIOD - time.monotonic()))

    def salute_available(self, controller):
        return (self.can_pose(controller) and self.stand_pose is not None
                and bool(self.stand_pose.salute_indices) and "reverse_somersault" in controller.tasks)

    def state(self, kind, controller, *, salute_from=None):
        self.reported_state = controller.state
        extra = {}
        if self.stand_pose is not None:
            self.stand_pose.enable(self.can_pose(controller))
            if self.stand_pose.session is not None:
                extra["stand_id"] = self.stand_pose.session
        if salute_from is not None:
            extra["salute_from"] = salute_from
        if self.timing_hold:
            self.emit(kind, state="timing_hold", can_walk=False, policies=[])
        elif self.waving:
            self.emit(kind, state="wave", can_walk=False, policies=[])
        else:
            choices = available_policies(controller, wave=self.wave_available)
            if self.salute_available(controller):
                choices.append("salute")
            self.emit(kind, state=controller.state, can_walk=self.can_walk(controller), policies=choices, **extra)

    def can_pose(self, controller):
        # The first acceleration steps can still report Stand below the walk threshold.
        return controller.state == "stand" and self.applied_direction is None and not self.timing_hold and not self.waving

    def wave_started(self, controller, reason):
        self.wave_requested = False
        self.emit("policy", policy="wave", accepted=reason is None, message=reason)
        if reason is None:
            self.waving = True
            self.state("state", controller)

    def wave_finished(self, controller):
        self.waving = False
        self.emit("policy", policy="wave", accepted=True, message="Wave complete.")
        self.state("state", controller)

    def set_timing_hold(self, controller, *, active):
        if active and getattr(self.stand_pose,"dj",None):
            self.stand_pose.dj.retreat("timing hold")
        self.timing_hold = active
        if active:
            self.direction_blocked = self.direction_blocked or self.direction is not None
            self.direction = self.applied_direction = self.policy = None
            self.applied_speed = None
            self.walk_command = ZERO
            self.walk_stopping = False
        self.state("state", controller)

    def ready(self, runtime):
        self.guard()
        self.direction = self.policy = None
        self.status_log = getattr(runtime, "log", {}).get("status")
        self.last_pulse = time.monotonic()
        self.state("ready", runtime.ctl)

    @staticmethod
    def can_walk(controller):
        return WALK_POLICY.get(controller.state) in controller.tasks

    def _apply_direction(self, controller):
        can_walk = self.can_walk(controller)
        direction = self.direction if can_walk else None
        speed = self.speed if direction is not None else None
        changed = direction != self.applied_direction
        # A stale link, a policy request or a change of state cancels any remaining steps.
        brake = controller.state == "walk" and not self.forced_neutral and self.policy is None and not self.timing_hold
        if changed or speed != self.applied_speed or (self.walk_stopping and not brake):
            self.applied_direction, self.applied_speed = direction, speed
            self.walk_stopping = False
            if direction is None:
                steps = 0
                if brake and slow_forward_walk(self.walk_command):
                    walk = controller.tasks["walk"]
                    steps = walk_stop_steps(walk.phase, walk.gait_period / walk.dt)
                if steps:
                    self.walk_from, self.walk_to = self.walk_command, ZERO
                    self.walk_step, self.walk_steps = 0, steps
                    self.walk_stopping = True
                else:
                    self.walk_command = ZERO
                    controller.set_command(ZERO)
            else:
                walk = controller.tasks[WALK_POLICY[controller.state]]
                if isinstance(direction, dict):
                    drive, turn = direction["drive"], direction["turn"]
                    vx = vy = 0.0
                    if drive:
                        top = min(SPEED_RANGE[1], walk.vx_range[1] if drive > 0 else -walk.vx_range[0])
                        vx = math.copysign(SPEED_RANGE[0] + abs(drive) * (top - SPEED_RANGE[0]), drive)
                    yaw = turn * (walk.wz_range[1] if turn > 0 else -walk.wz_range[0])
                elif isinstance(direction, tuple):
                    vx, vy, yaw = direction[0] * speed, direction[1] * speed, 0.0
                else:
                    vx, vy, yaw = DIRECTIONS[direction]
                    if speed is not None:
                        vx, vy = math.copysign(speed, vx) if vx else 0.0, math.copysign(speed, vy) if vy else 0.0
                self.walk_from = self.walk_command
                self.walk_to = (max(walk.vx_range[0], min(vx, walk.vx_range[1])),
                                max(walk.vy_range[0], min(vy, walk.vy_range[1])), yaw)
                self.walk_step = 0
                # Preserve Studio's side steps. A joystick sweep out of forward travel needs the slow ramp.
                side_step = vy and not vx and (not isinstance(direction, tuple) or not self.walk_from[0])
                self.walk_steps = SIDE_STEP_ACCEL_STEPS if side_step else WALK_ACCEL_STEPS
            if can_walk and changed:
                self.emit("direction", direction=direction)
        if (direction is not None or self.walk_stopping) and self.walk_step < self.walk_steps:
            self.walk_step += 1
            weight = 0.5 - 0.5 * math.cos(math.pi * self.walk_step / self.walk_steps)
            self.walk_command = tuple(start + weight * (end - start)
                                      for start, end in zip(self.walk_from, self.walk_to))
            if self.walk_stopping and (self.walk_step == self.walk_steps or max(map(abs, self.walk_command)) <= .001):
                self.walk_command = ZERO
                self.walk_stopping = False
            controller.set_command(self.walk_command)
        return direction

    def update(self, controller, q, gravity) -> bool:
        """Apply motion commands and report a release that enters Stand."""
        self.guard()
        self.view(q, gravity)
        pose = self.stand_pose
        dj = getattr(pose,"dj",None)
        if dj and dj.available:
            if dj.stage != "stand" and (controller.state != "stand" or self.timing_hold or
                    self.forced_neutral or pose.session != dj.session or pose.recovery):
                dj.retreat("Stand interrupted")
            dj.observe(q, gravity)
            status = (dj.stage, pose.session, dj.reason, dj.ready_seconds, dj.extended)
            if getattr(self,"_last_dj",None) != status:
                self.emit("dj", stage=dj.stage, stand_id=pose.session, reason=dj.reason,
                          ready_seconds=dj.ready_seconds, extended=dj.extended)
                self._last_dj=status
            if dj.stage != "stand":
                self.direction = self.policy = None
        if pose is not None and pose.salute is not None:
            action = pose.salute
            self.direction = self.policy = None
            if self.forced_neutral or self.timing_hold or pose.recovery or -gravity[2] < .95:
                action.failed = True
            if controller.state != "stand" or pose.session is None or self.timing_hold or pose.recovery:
                action.failed = True
                done = True
            else:
                done = action.settled(q, gravity, pose.last_gyro)
            if done or action.tick >= action.LOWER + 55:
                success = done and action.reached and not action.failed
                origin = pose.session if success else None
                pose.salute = None
                pose.limited.difference_update(action.indices)
                self.emit("policy", policy="salute", accepted=success,
                          message="Salute complete." if success else "Salute interrupted. Roll canceled.")
                self.state("state", controller, salute_from=origin)
            self.pulse()
            return False
        if self.waving:
            # Stop and the contact watchdog remain live. Never queue walking or another trick behind a wave.
            self.direction = self.policy = None
            self.pulse()
            return False
        was_walking = (self.applied_direction is not None or self.walk_stopping) and controller.state == "walk"
        direction = self._apply_direction(controller)
        if self.policy is not None:
            policy, self.policy = self.policy, None
            reason = None
            if direction is not None:
                reason = "Release the direction before starting a policy."
            elif policy == "salute":
                if (not self.salute_available(controller) or pose.session is None or self.forced_neutral
                        or any(pose.levels) or pose.limited or pose.recovery or pose.look or -gravity[2] < .99
                        or pose.last_gyro is None or not sum(float(v)**2 for v in pose.last_gyro) < .5**2):
                    reason = "Wait for steady Stand with arms centered."
                else:
                    pose.salute = FilmSalute(pose.salute_indices)
                    self.emit("policy", policy=policy, accepted=True)
                    self.emit("state", state="salute", can_walk=False, policies=[])
                    return False
            elif policy not in available_policies(controller, wave=self.wave_available):
                reason = "That policy is unavailable in the current motion state."
            elif policy == "wave":
                # The loop checks the measured and commanded poses, motion and voltage before accepting.
                self.wave_requested = True
                return False
            elif policy == "stand":
                if controller.state in ("walk", "run"):
                    controller.set_command(ZERO)
                controller.stand(q, gravity)
            elif policy == "sit":
                controller.sit()
            elif policy == "fours":
                controller.fours()
            elif policy == "pushup":
                controller.pushup()
            else:
                controller.trick(policy)
            self.emit("policy", policy=policy, accepted=reason is None, message=reason)
        if (controller.state != self.reported_state or
                self.stand_pose is not None and (self.stand_pose.session is not None) != self.can_pose(controller)):
            self.state("state", controller)
        self.pulse()
        return was_walking and direction is None and controller.state == "stand"

    def end(self, message, *, torque_off):
        self.ended = True
        self.emit("ended", message=message, torque_off=torque_off)

    def release(self, runtime, message):
        from pose_setup_pi import release

        # Reuse the guarded ramp's readback of each active servo after torque release.
        try:
            if self.armed:
                release(self.pose_servos if self.pose_servos is not None else runtime.servos)
        except (RuntimeError, OSError):
            self.end("Torque release could not be verified. Use the physical cutoff.", torque_off=False)
            raise
        else:
            self.end(self.stop_reason or message, torque_off=True)


def phone_stand_pose(joints, active):
    """Phone trial: half the Stand pitch correction bypasses smoothing."""
    import numpy as np
    from . import phone_robot as robot

    class SplitStandPose(StandPose):
        """Use apply(), then limit_targets() in place of robot.limit_targets(), then wrote().

        A fraction of 0 keeps normal smoothing. A fraction of 1 passes the
        correction immediately, still subject to the same slew and joint limits.
        Pitch affects hips and ankles. Roll affects the hips only.
        """

        balance_law = StandPose._balance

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

    return SplitStandPose(joints, active, pitch=.5, roll=0.)


def main(*, prepare=False):
    phone = sys.argv[1:] == ["--phone"]
    if not prepare and not phone and sys.argv[1:] not in ([], ["--hold"]):
        raise SystemExit("Unsupported Studio control mode.")
    session = ControlSession(sys.stdin.fileno(), sys.stdout, prepare=prepare)
    try:
        with redirect_stdout(sys.stderr), ExitStack() as connection:
            from pathlib import Path

            from pose_setup_pi import BOOT, ROOT, connected, configuration, locked_servos
            from servo_bench import PI_UART
            # ios/install.sh ships private copies of both the session and the loop.
            if phone and Path(__file__).with_name("phone_robot.py").is_file():
                from .phone_robot import Robot
            else:
                from .robot import Robot

            configured, records, _ = configuration()
            installed = json.loads((ROOT / "robot.json").read_text())
            hold = prepare or sys.argv[1:] == ["--hold"]
            active_ids = installed["servo"]["active_ids"]
            if not hold:
                configured["servo"]["active_ids"] = active_ids
            if phone and not hold and configured["servo"]["baud"] == 500_000:
                # Session-only option. Never change the exported bundle or the Studio/keyboard setup.
                configured["imu"]["stream_hz"] = (200, 100)
            boot = BOOT.read_text().strip()
            # A read-only Studio poll can still be completing when Enable is pressed: one takes 2.8 s on the Pi
            # (measured 2026-12-04) and a second can be queued behind it, so wait up to 10 s for the port.
            for attempt in range(40):
                try:
                    devices = connection.enter_context(connected(configured, records, boot))
                    break
                except OSError as error:
                    if error.errno not in (errno.EBUSY, errno.EAGAIN) or attempt == 39:
                        raise
                    time.sleep(0.25)
            position = None
            if hold:
                full_servos, sensor = devices
                body_cfg = dict(configured, servo=dict(configured["servo"], active_ids=active_ids))
                body = locked_servos(body_cfg, full_servos.bus.fd)
                body.quiet = full_servos.quiet
                devices = body, sensor
                position = partial(session.position, full_servos=full_servos, cfg=configured, boot=boot)
            # HARAMBOT_BUNDLE (robot.toml, hardware_status.bundle): which exported policies the session runs.
            bundle = Path(os.environ.get("HARAMBOT_BUNDLE") or ROOT)
            robot = Robot(bundle, PI_UART, devices=devices)
            if phone:
                session.stand_pose = phone_stand_pose(robot.robot["joints"], robot.servos.active_joint_indices)
                # Pushes in Stand: quieter arms, and a single shove is walked off (shove.py).
                from . import shove
                session.stand_pose.BRACE_RATE = shove.BRACE_RATE
                session.stand_pose.CROUCH = shove.STAND_CROUCH
                session.push_walk = shove.PushWalk(float(robot.robot["dt"]))
            robot.log = {name: deque(maxlen=3000) for name in robot.log}
            robot.no_getup = True  # a fall ends the session with torque off, as `run --no-getup`
            robot.run(controls=session, position=position)
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        if not session.ended:
            session.end(str(error) or "Motion session stopped.", torque_off=False)
        return 1
    return 0


def prepare_hold():
    return main(prepare=True)


if __name__ == "__main__":
    raise SystemExit(main())
