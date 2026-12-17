"""50 Hz servo commands for the fitted CPU simulation. No device is opened.

Use the Pi's own numerical routines. Only the sensor/actuator boundary is
simulated here. Keep this out of nominal training and the separate skating rig.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

# The Pi package lives next to the simulation and is not a pip dependency.
HARDWARE = Path(__file__).resolve().parents[2] / "hardware"
if str(HARDWARE) not in sys.path:
    sys.path.append(str(HARDWARE))
from harambot_runtime import robot, studio_control  # noqa: E402
from harambot_runtime.controller import ForwardRoll, STILL_GYRO, STILL_JOINTS, stalled_tuck  # noqa: E402
from harambot_runtime.kinematics import Kinematics  # noqa: E402
from mico.stand_catch import StandCatch  # noqa: E402
from mico.walk_recovery import WalkRecovery  # noqa: E402

TICKS_PER_RAD = 4096 / math.tau


def encoder(angles):
    return np.rint(angles * TICKS_PER_RAD) / TICKS_PER_RAD


def make_stand_pose(env):
    """Use the same neutral Stand feedback in live simulation and policy trials."""
    from mico.env import ACT_JOINTS

    joints = [dict(name=name, lo=lo, hi=hi)
              for name, lo, hi in zip(ACT_JOINTS, env.ctrl_lo, env.ctrl_hi)]
    cfg = getattr(env, "cfg", None)
    direct = getattr(cfg, "stand_balance_direct", ())
    if direct:
        from mico.stand_filter import SplitStandPose

        pitch, roll = direct
        pose = SplitStandPose(joints, range(len(joints)), pitch=pitch, roll=roll)
    else:
        pose = studio_control.StandPose(joints, range(len(joints)))
    pose.enable(True)
    if cfg is None:  # a bare stand-in for the env (tests/test_stand_balance.py): the runtime's reflex as it is
        return pose
    if cfg.stand_brace_rate:
        pose.BRACE_RATE = float(cfg.stand_brace_rate)
    if cfg.stand_crouch:
        pose.CROUCH = float(cfg.stand_crouch)
    if cfg.pose_step_rate:
        # A gesture holds the arms, so the reflex has no arm brace: a tip under its step rate gets no answer and
        # the step comes when the torso is already over. Start the step at a lower pitch rate while posing.
        sense, rates = pose._sense_tip, (pose.STEP_PITCH_RATE, float(cfg.pose_step_rate))

        def sense_tip(gyro, gravity, posing):
            pose.STEP_PITCH_RATE = rates[bool(posing)]
            sense(gyro, gravity, posing)

        pose._sense_tip = sense_tip
    if cfg.pose_yield:
        # A push ends the gesture (TaskConfig.pose_yield): from then on the reflex is told the arms are free.
        rate, release = float(cfg.pose_yield[0]), bool(cfg.pose_yield[1])
        sense_posing, yielded = pose._sense_tip, dict(active=False, release=False)
        pose.yields = 0

        def sense_yield(gyro, gravity, posing):
            if yielded["release"]:
                pose.limited.clear()  # one step late: this step's levels had put the joints back in
                yielded["release"] = False
            if (posing and not yielded["active"] and not pose.recovery and pose.steady_ticks >= pose.READY_TICKS
                    and math.hypot(gyro[0], gyro[1]) >= rate):
                pose.levels = pose.NEUTRAL
                yielded.update(active=True, release=release)
                pose.yields += 1
            if yielded["active"]:
                if any(pose.levels) or not (pose.limited or pose.recovery or yielded["release"]):
                    yielded["active"] = False  # a new gesture, or the arms are back and the reflex is done
                else:
                    posing = False
            sense_posing(gyro, gravity, posing)

        pose._sense_tip = sense_yield
    if cfg.stand_balance:
        gain, ankle, hip = cfg.stand_balance

        def balance(target, gravity, projected):
            # StandPose._balance with the pitch correction's gain and bounds from TaskConfig.stand_balance.
            if pose.reference is None:
                limit = pose.LEAN_DEADBAND
                pose.reference = tuple(max(-limit, min(limit, g)) for g in gravity[:2])
            roll = pose.reference[0] - projected[0]
            pitch = pose.reference[1] - projected[1]
            correction = (max(-.08, min(.08, 1.2 * roll)), max(-hip, min(hip, .5 * gain * pitch)),
                          max(-ankle, min(ankle, -gain * pitch)))
            for sign, indices in pose.limbs:
                for i, change in zip((indices[0], indices[1], indices[3]),
                                     (correction[0], sign * correction[1], sign * correction[2])):
                    lo, hi = pose.bounds[i]
                    target[i] = max(lo, min(hi, target[i] + pose.balance_weight * change))

        if direct:
            pose.balance_law = balance
        else:
            pose._balance = balance
    return pose


class WalkRamp:
    """Studio joystick interpolation. Repeated key messages must not restart a ramp."""

    def __init__(self):
        self.target = self.current = np.zeros(3)
        self.index = self.steps = 0
        self.stop_steps = 0

    def brake(self, phase, stride_steps):
        if not self.stop_steps and studio_control.slow_forward_walk(self.current):
            self.stop_steps = studio_control.walk_stop_steps(phase, stride_steps)
        return bool(self.stop_steps)

    def advance(self, request, steps=None):
        if np.any(request):
            self.stop_steps = 0
        elif self.stop_steps:
            steps = self.stop_steps
        if not np.array_equal(request, self.target):
            self.start = self.current
            self.target = np.array(request, dtype=float)
            side = not request[0] and not self.start[0]
            self.steps = studio_control.SIDE_STEP_ACCEL_STEPS if side else studio_control.WALK_ACCEL_STEPS
            if steps is not None:
                self.steps = steps  # a step against a push (TaskConfig.stand_push_walk) cannot wait for the ramp
            self.index = 0
        if self.index < self.steps:
            self.index += 1
            self.current = robot.blend_targets(self.start, self.target, self.index / self.steps)
        return self.current.copy()


class BodyControl:
    """Per-world target history, kept across policy changes and discarded on reset."""

    stalled_tuck = staticmethod(stalled_tuck)

    def __init__(self, model, targets, actual, dt):
        from export_robot_policies import kinematics_spec
        from mico.env import ACT_JOINTS

        if not math.isclose(dt, robot.PERIOD):
            raise ValueError("The fitted controller requires 50 Hz")
        self.kin = Kinematics(kinematics_spec(model))
        self.phases = {}
        self.previous = targets.copy()
        self.raw = targets.copy()
        self.q = self.last_q = encoder(actual)
        self.dq = np.zeros_like(self.q)
        self.smoothing = robot.TargetSmoothing(self.previous, self.q)
        self.handoff = robot.PoseHandoff()
        limits = np.array([model.actuator(name).ctrlrange for name in ACT_JOINTS])
        self.ctrl_lo, self.ctrl_hi = limits.T
        joints = [dict(name=name, lo=lo, hi=hi) for name, (lo, hi) in zip(ACT_JOINTS, limits)]
        self.rise_brake = robot.RiseBrake(joints)
        self.finish = robot.RecoveryFinish(joints)
        self.feet = robot.FootPlacement(joints)
        self.forward_roll = ForwardRoll()
        self.limiter = robot.sit_current_limiter()
        self.recovery_limit = robot.RecoveryLimit()
        self.capped_until = 0
        self.amps = (0., 0.)
        self.tick = 0
        self.release = None
        self.stand_pose = None
        self.stand_catch = StandCatch()
        self.walk_recovery = WalkRecovery()
        self.walk = WalkRamp()
        self.walk_steps = None  # ramp length of the next walk request; None: Studio's
        self.rapid = None
        self.applied_state = None
        self.state = None
        self.run_stopping = False
        self.blend = {}  # state: share of each target step written (TaskConfig.run_yaw_filter and the like)
        self.play = {}  # state: half the dead band on each written target, rad (TaskConfig.state_play)
        self.hold = {}  # state: the reversal each written target waits out, rad (TaskConfig.state_hold)
        self.hold_upright = {}  # state: the hold acts while the torso's up axis is this close to vertical (cosine)
        self.heading = np.zeros(len(targets))  # the way each target last moved in a state with a hold

    def feedback(self, actual):
        # The controller estimates velocity from successive encoder readings.
        # Reading the observation more than once cannot advance this clock.
        self.q = encoder(actual)
        self.dq = (self.q - self.last_q) / robot.PERIOD

    def still(self, gyro):
        return np.linalg.norm(gyro) < STILL_GYRO and np.mean(np.abs(self.dq)) < STILL_JOINTS

    def walk_command(self, command, walking):
        if self.walk_recovery.active and walking:
            # The caller retains the latest operator request. Feed zero to the
            # gait during the catch and re-enter through the usual ramp.
            return np.zeros(3)
        if walking:
            return self.walk_recovery.steer(self.walk.advance(command, self.walk_steps))
        if self.walk.steps and self.applied_state == "walk" and not np.any(command):
            self.release = (self.tick, self.previous.copy())
        if self.walk.steps:
            self.walk = WalkRamp()
        return command

    def apply(self, desired, gyro, gravity, volts, *, applied_state, state, walk_command, run_stopping,
              phase=0., recovery_time=None):
        """One write, in robot._run order. Handoff sees the actor that produced the
        command, while filtering and current limiting use the resulting state.
        """
        returning = applied_state == "fours_up" and state == "fours"
        if returning:
            desired = self.q
        if applied_state == "somersault":
            desired = self.forward_roll.shape_targets(desired, self.ctrl_lo, self.ctrl_hi)
        self.raw = desired.copy()
        self.applied_state, self.state, self.run_stopping = applied_state, state, run_stopping
        if (applied_state == state == "walk" and walk_command is not None and not run_stopping
                and self.walk_steps is None and not self.walk_recovery.active):
            desired = self.feet.walk(desired, phase, walk_command, self.previous, self.q, gravity, gyro)
        else:
            self.feet.reset_walk()
        if applied_state == state == "fours_up" and recovery_time is not None:
            desired = self.feet.recover(desired, recovery_time, self.q, gravity)
        self.feet.handover(applied_state, state)
        # robot.toml starts the normal controller after positioning, with no --hold blend.
        target, upper_step = self.handoff.apply(applied_state, self.previous, desired)
        if self.release is not None:
            start, anchor = self.release
            age = self.tick - start + 1
            if state != "stand" or age > robot.WALK_RELEASE_STEPS:
                self.release = None
            else:
                target = robot.walk_release_targets(anchor, target, age)
        pose = self.stand_pose
        recovery = self.walk_recovery
        if (walk_command is None or state not in ("walk", "stand") or run_stopping
                or gravity[2] >= -.5 or (pose is not None and (any(pose.levels) or pose.limited))):
            recovery.reset()
        elif not recovery.active:
            if state == "walk" or self.release is not None:
                if state == "walk":
                    target = recovery.brace(target, phase, gyro, gravity)
                recovery.observe(gyro, gravity, self.q, self.dq, self.previous, walk_command, phase)
            else:
                recovery.reset()
        recovery.track_heading(gyro, gravity, robot.PERIOD)
        if recovery.active:
            self.walk = WalkRamp()
            self.release = None
            walk_command = np.zeros(3)
            target = recovery.advance(gyro, gravity, self.dq)
            if pose is not None:
                # Let the normal Stand reflex relinquish the joints.
                target = pose.apply(state, self.previous, target)
            pose = None
        if self.stand_catch is not None:
            neutral = (applied_state == state == "stand" and self.release is None
                       and walk_command is not None and not np.any(walk_command)
                       and pose is not None and pose.session is not None and not any(pose.levels) and not pose.limited)
            catch = self.stand_catch.update(gyro, gravity, neutral)
        else:
            catch = None
        if pose is not None:
            # A severe tip takes priority over the smaller arm/ankle response.
            # Keep the actor history, filtering and fall detection running.
            if catch is None:
                target = pose.apply(state, self.previous, target, gyro=gyro, gravity=gravity)
            else:
                target = pose.apply(state, self.previous, catch)
        if self.feet.planted:
            busy = recovery.active or catch is not None or (pose is not None and (pose.recovery or any(pose.levels)))
            target = self.feet.settle(target, self.q, self.dq, gyro, busy=busy)
        if applied_state == state and not recovery.active and catch is None:
            # A catch is written as it was fitted.
            if state in self.blend:
                share = self.blend[state]
                target = np.where(share < 1., self.previous + share * (target - self.previous), target)
            if state in self.play:
                # The written target stays where it is until the wanted one leaves the band around it, so a
                # reversal shorter than the band is not written and a long stroke trails by half the band.
                half = self.play[state]
                target = np.where(half > 0., np.clip(self.previous, target - half, target + half), target)
            if state in self.hold:
                # A move that goes on the way the last one went is written at once and in full. A reversal waits
                # until it is larger than the band, so a shorter one is never written and nothing trails.
                step = target - self.previous
                held = (step * self.heading < 0.) & (np.abs(step) <= self.hold[state])
                if -gravity[2] < self.hold_upright.get(state, -1.):
                    held[:] = False  # tipping: every correction is written
                target = np.where(held, self.previous, target)
                self.heading = np.where(held | (step == 0.), self.heading, np.sign(step))
        if applied_state == state == "fours_up" and not recovery.active and catch is None:
            target = self.finish.apply(target, self.q, gravity, self.kin.height(self.q, gravity))
        else:
            self.finish.reset()
        if self.rise_brake.active(state):
            if recovery.active or catch is not None or (pose is not None and (pose.recovery or any(pose.levels))):
                self.rise_brake.reset()
            else:
                # The Pi estimates height from the same observation it supplied to the actor.
                q = self.q if pose is None else pose.observed(self.q, self.dq)[0]
                target = self.rise_brake.apply(state, target, gyro, gravity, self.kin.height(q, gravity))
        self.rapid = self.smoothing.update(target, self.q, gyro, gravity, state=state,
                                           run_stopping=run_stopping, elapsed=(self.tick + 1) * robot.PERIOD)
        limit_targets = getattr(self.stand_pose, "limit_targets", robot.limit_targets)
        target = limit_targets(
            self.previous, target, walk_command=walk_command,
            policy_state=state, reversals=self.rapid if self.release is None else None,
            upper_step=upper_step, body_step=self.handoff.body_step)
        target = self.handoff.descent(self.previous, target, volts, gravity=gravity)
        if state in robot.CURRENT_LIMITED_STATES:
            self.capped_until = self.tick + 1 + robot.CURRENT_LIMIT_SETTLE_STEPS
        limiter, limited = self.recovery_limit.select(
            state if applied_state == state else None, gravity, volts, self.limiter, self.tick < self.capped_until)
        if applied_state == state == "somersault":
            limiter, limited = self.forward_roll.limit(limiter, limited, volts)
        if returning:
            self.recovery_limit.returning_to_fours()
        if limiter is not None:
            target, asked, allowed = limiter.apply(target, self.q, self.dq, slice(None), volts, limit=limited)
            self.amps = (asked, allowed)
        self.previous = target
        if self.stand_pose is not None:
            self.stand_pose.wrote(target, self.raw, robot.PERIOD)
        self.tick += 1
        self.last_q = self.q
        return target

    def single_state(self, task, command, goal):
        """One-actor sessions have no skill state machine."""
        if task == "walk":
            return "walk" if np.any(np.abs(command) > .001) else "stand"
        if task == "posture":
            return "sitting_down" if goal else "standing_up"
        return {"knuckle_walk": "fours", "recovery": "fours_up"}.get(task, task)
