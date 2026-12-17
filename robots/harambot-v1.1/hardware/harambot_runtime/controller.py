"""The skill state machine on the robot: mico.skills.SkillController with the robot's own measurements.

The same states, policies per state, handovers (the previous action re-expressed for the new policy, so the
servo targets don't jump; the gait clock restarted) and thresholds (robot.json "thresholds", mico.skills.Thresholds).
What the simulator reads from its state comes from the sensors instead:
- up, pitch, roll: from the IMU's gravity vector;
- torso height: from the leg angles and the tilt (kinematics.py), flat ground assumed;
- planar speed: not measured; "still" stands in for "speed < still_speed": gyro under STILL_GYRO and the servos
  slower than STILL_JOINTS on average;
- foot and hand contacts: not measured (only the push-up approach asked for them: it waits for a still, low pose).
The scripted salute and wave (mico.salute, mico.wave) are left out."""
from __future__ import annotations

import math

import numpy as np

from .current_limit import CurrentLimit
from .kinematics import Kinematics
from .policy import Policy
from .task import N_LEG, REFERENCE_TASKS, ROLL_TASKS, Task

STILL_GYRO = 0.5  # rad/s
STILL_JOINTS = 0.6  # rad/s, mean over the servos
MONKEY_ROLL = "reverse_somersault_monkey"
POLICY_OF = {"stand": "walk", "walk": "walk", "run": "run", "getup": "getup", "sitting_down": "posture",
             "sitting": "posture", "standing_up": "posture", "somersault": "somersault", "fours": "knuckle_walk",
             "fours_up": "recovery", "pushup_down": "knuckle_walk", "pushup": "pushup",
             "reverse_somersault": "reverse_somersault", MONKEY_ROLL: "reverse_somersault",
             "dance": "dance", "kick": "kick", "chest_beat": "chest_beat"}
FALLBACK_OF = {"stand": "posture", "standing_up": "getup", "fours_up": "getup"}


class RollStalled(RuntimeError):
    """A roll cannot safely continue into its next phase."""


class MonkeyLanding:
    """Reach for the floor before folding into the knuckle walker's neutral pose."""

    START = 4.62
    ARM_STEPS = 22
    LEG_DELAY = 18
    LEG_STEPS = 16

    def __init__(self, pose):
        self.pose = pose
        self.upper = self.legs = None
        self.tick = self.legs_tick = self.quiet = 0

    @staticmethod
    def blend(start, end, fraction):
        f = min(fraction, 1.)
        return start + f*f*(3. - 2.*f)*(end - start)

    def step(self, target, q, dq, m):
        # A forward tilt is intentional here. Abort a missed catch or a sideways fall.
        if not (-.95 < m["pitch"] < 1.48 and abs(m["roll"]) < .55):
            raise RollStalled("Backward roll missed the All Fours landing")
        if self.upper is None:
            self.upper = target[N_LEG:].copy()
        self.tick += 1
        target[N_LEG:] = self.blend(self.upper, self.pose[N_LEG:], self.tick / self.ARM_STEPS)
        if self.tick <= self.LEG_DELAY:
            return False
        if self.legs is None:
            self.legs = target[:N_LEG].copy()
        # Wait for both shoulders. After 200 ms allow up to 160 ms more only
        # while each lagging arm is moving forward and the body is still back.
        if not self.legs_tick and not (q[10] < -.95 and q[13] > .95):
            advancing = (q[10] < -.95 or dq[10] < -.5) and (q[13] > .95 or dq[13] > .5)
            if self.tick >= self.LEG_DELAY + 10 and (
                    not advancing or m["pitch"] > .72 or self.tick >= self.LEG_DELAY + 18):
                raise RollStalled("Backward roll arms did not reach forward")
            target[:N_LEG] = self.legs
            return False
        self.legs_tick += 1
        target[:N_LEG] = self.blend(self.legs, self.pose[:N_LEG], self.legs_tick / self.LEG_STEPS)
        # No contact switches on the Pi. Require both sides to track the support
        # pose and the torso to settle before exposing steering or Stand.
        ready = (self.legs_tick >= self.LEG_STEPS and m["still"] and .90 < m["pitch"] < 1.30
                 and abs(m["roll"]) < .18 and m["height"] > .09
                 and np.max(np.abs(q[:16] - self.pose[:16])) < .25)
        self.quiet = self.quiet + 1 if ready else 0
        if self.tick >= self.LEG_DELAY + self.LEG_STEPS + 50:
            raise RollStalled("Backward roll did not settle on all fours")
        return self.quiet >= 10


class ReverseRollLanding:
    """Synchronize the short, 50 Hz backward roll with the measured rotation."""

    START = 4.52  # reference seconds, after the tuck
    DAMP_FROM = 4.64
    MAX_LAG = .045  # radians, preserve large balance corrections
    ANKLE_LIMIT = .10  # radians of pitch feedback
    JOINTS = (3, 4, 8, 9)  # left and right knee, ankle
    REVERSAL_STEP = math.radians(2.)
    MAX_JOINT_SPEED = 1.5  # rad/s at each knee and ankle

    SQUAT = 4.96
    SQUAT_QUIET = 18  # 360 ms, consecutive samples
    SQUAT_LIMIT = 65  # 1.30 s maximum
    MAX_ADVANCE = 18  # at most 360 ms of the folded part of the reference

    def __init__(self, monkey_pose=None):
        self.monkey = MonkeyLanding(monkey_pose) if monkey_pose is not None else None
        self.advanced = self.waited = self.quiet = 0
        self.previous = None
        self.last_request = None
        self.positive = np.full(len(self.JOINTS), -10)
        self.negative = np.full(len(self.JOINTS), -10)
        self.damp_until = 0
        self.rate = self.ankle = self.brace = 0.
        self.ticks = self.holds = 0
        self.tilted_for = 0.

    def synchronize(self, task, gyro, gravity):
        # Only after inversion. On a fast roll the shoulders and knees must
        # start unfolding before the torso has already swung past vertical.
        end = 4.24 if self.advanced else 4.10
        if not (3.56 <= task.ref_t < end and gyro[0] < -1. and abs(gravity[0]) < .45):
            return
        pitch = math.atan2(-gravity[1], -gravity[2])
        ref = task.ref_gravity[task.ref_index()]
        lead = math.atan2(-ref[1], -ref[2]) - pitch
        if -.20 < pitch < 2.8 and lead > .32:
            extra = min(2, self.MAX_ADVANCE - self.advanced)
            task.ref_t += extra * task.dt
            self.advanced += extra

    def wait_in_squat(self, ref_t, m, q, dq):
        if self.monkey or not (self.SQUAT - 1e-6 <= ref_t < self.SQUAT + .01) or self.quiet >= self.SQUAT_QUIET:
            return False
        self.waited += 1
        stable = (m["still"] and .10 < m["pitch"] < .46 and abs(m["roll"]) < .12
                  and .125 < m["height"] < .165 and q[3] < -1.1 and q[8] > 1.1
                  and np.max(np.abs(np.take(dq, self.JOINTS))) < self.MAX_JOINT_SPEED)
        self.quiet = self.quiet + 1 if stable else 0
        if self.waited >= self.SQUAT_LIMIT and self.quiet < self.SQUAT_QUIET:
            raise RollStalled("Backward roll squat did not settle")
        return True

    @classmethod
    def steady_for_stand(cls, gyro, gravity, dq):
        # A twist about gravity doesn't change the lean. Limit it separately
        # so two small rates don't reset the landing timer when combined.
        down = np.asarray(gravity, dtype=float)
        magnitude = np.linalg.norm(down)
        if not .85 <= magnitude <= 1.15:
            return False
        down = down / magnitude
        twist = np.dot(gyro, down)
        tilt_rate = np.linalg.norm(gyro - twist * down)
        return (tilt_rate < STILL_GYRO and abs(twist) < STILL_GYRO
                and np.mean(np.abs(dq)) < STILL_JOINTS
                and np.max(np.abs(np.take(dq, cls.JOINTS))) < cls.MAX_JOINT_SPEED)

    def slow(self, ref_t):
        # Repeat one reference frame in five. The actor, sensors, fault checks
        # and target writes continue at 50 Hz even on a repeated frame.
        if ref_t < self.START - 1e-6:
            return False
        self.ticks += 1
        if 4.78 <= ref_t < 5.53 and self.ticks % 5 == 0:
            self.holds += 1
            return True
        return False

    def shape(self, target, ref_t, reference, gyro, gravity, lo, hi):
        if ref_t < self.START - 1e-6:
            return target
        pitch = math.atan2(-gravity[1], -gravity[2])
        self.rate += .35 * (float(gyro[0]) - self.rate)
        # Counter a forward pitch before the legs straighten. Anticipate at
        # most .30 rad of rotation, then ease the brace out as the rise ends.
        predicted = pitch + min(.30, max(0., .07 * gyro[0]))
        demand = min(1., max(0., (predicted - .41) / .16)) * min(1., max(0., (5.65 - ref_t) / .25))
        self.brace += min(.25, max(-.18, demand - self.brace))
        damping = ref_t >= self.DAMP_FROM - 1e-6
        if damping:
            # Follow the trajectory's changing pitch, including the deliberate
            # crouch. Bias the ankles oppositely for forward and backward sway.
            desired = min(.56, math.atan2(-reference[1], -reference[2]))
            correction = -.92 * (pitch - desired) - .035 * self.rate
            if self.waited and ref_t < self.SQUAT + .05:
                # Let the actor balance at a fixed crouch without chasing the
                # moving rise reference. The ankle offset tapers at the usual rate.
                correction = 0.
            correction = min(self.ANKLE_LIMIT, max(-self.ANKLE_LIMIT, correction))
            correction *= min(1., max(0., (5.78 - ref_t) / .28))
            self.ankle += min(.04, max(-.04, correction - self.ankle))

        out = target.copy()
        for i, adjustment in ((2, -.21 * self.brace), (3, .15 * self.brace), (4, self.ankle)):
            out[i] += adjustment
            out[i + 5] -= adjustment
        if damping:
            # A correction on one ankle affects the hip and knee on both sides.
            # Smooth together, independently of the upright-only reversal filter.
            joints = np.take(target, self.JOINTS)
            legs = out[:N_LEG]
            if self.previous is not None:
                delta = joints - self.last_request
                self.positive[delta > self.REVERSAL_STEP] = self.ticks
                self.negative[delta < -self.REVERSAL_STEP] = self.ticks
                if np.any(np.minimum(self.positive, self.negative) >= self.ticks - 3):
                    self.damp_until = self.ticks + 5
                weight, lag = (.8, .08) if self.ticks < self.damp_until else (.65, self.MAX_LAG)
                legs += np.clip(weight * (self.previous - legs), -lag, lag)
            self.last_request = joints
            self.previous = np.clip(legs, lo[:N_LEG], hi[:N_LEG])
        return np.clip(out, lo, hi)


class ReverseRollEntry:
    """Replace the preliminary rocking with a smooth reach to the on-back pose."""

    START = .24
    DURATION = .72
    SUPPORT_FRAME = 140
    LAUNCH = 3.0
    # Mirrored offsets in radians for hip pitch, knee, ankle, shoulder pitch and elbow.
    CURVE = ((2, 7, -.30), (3, 8, -.17), (4, 9, -.27), (10, 13, -.13), (12, 15, -.25))

    def __init__(self):
        self.anchor = None

    def step(self, task, previous, gyro, gravity, q):
        t = task.ref_t
        if t < self.START - 1e-5 or t >= self.LAUNCH:
            return None
        if self.anchor is None:
            self.anchor = previous.copy()
        support = task.ref_act[self.SUPPORT_FRAME]
        if t >= self.START + self.DURATION - 1e-5:
            # Do not push off from an upright, tilted or still tumbling pose.
            if not (gravity[1] > .94 and abs(gravity[0]) < .2 and np.linalg.norm(gyro) < 1.5
                    and np.max(np.abs(q - support)) < math.radians(30)):
                raise RollStalled("Backward roll stopped before launch: unstable support pose")
            task.ref_t = self.LAUNCH
            task.last_action = task.action_for_targets(previous)
            return None
        f = min(1., (t - self.START + task.dt) / self.DURATION)
        blend = f*f*f*(10 - 15*f + 6*f*f)
        curve = math.sin(math.pi*f)**2
        out = self.anchor + (support - self.anchor) * blend
        for left, right, angle in self.CURVE:
            out[left] += curve * angle
            out[right] -= curve * angle
        return np.clip(out, task.ctrl_lo, task.ctrl_hi)


class ForwardRoll:
    """Keep the tuck in step with the measured forward rotation."""

    BEND_SECONDS = .18
    ELBOW = .16
    SHOULDER_ROLL = -.04
    OPENING_VOLTAGE = 7.5
    OPENING_DIP = 6.6
    PUSH_OFF = -.07
    SYNC_LAG = math.radians(25.)
    MAX_SYNC_WAIT = .08

    def __init__(self):
        self.waited = 0
        self.behind = 0
        self.stalled = False
        self.peak = 0.
        self.bend_time = None
        self.finish_limit = CurrentLimit(7.)
        self.cleared = False
        self.opening_v = 0.
        self.opening_min = math.inf
        self.elapsed = 0.
        self.ref_t = 0.
        self.sync_ticks = 0
        self.paused_last = False
        self.inverted = False
        self.rollback_ticks = 0

    @property
    def low_supply(self):
        return self.opening_min < self.OPENING_DIP and self.opening_v < self.OPENING_VOLTAGE

    def limit(self, limiter, limited, volts=None):
        """Sample the opening supply once, then ease extension after push-off."""
        if self.elapsed < .33 and volts is not None and math.isfinite(volts) and volts > 0.:
            # Require a transient dip too. A modest resting voltage alone was
            # insufficient to distinguish straight rolls from power-limited ones.
            self.opening_min = min(self.opening_min, volts)
            self.opening_v = max(self.opening_v, volts)
        # A cap at launch lost rotation. Release it before the standing recovery.
        extension = self.low_supply and .74 <= self.elapsed < 1.58
        if not extension and (self.bend_time is None or self.bend_time < .48):
            return limiter, limited
        if limited and limiter is not None and limiter.amps <= self.finish_limit.amps:
            return limiter, limited
        return self.finish_limit, True

    def shape_targets(self, targets, lo, hi):
        """Adjust the push-off on a low supply, before the usual per-joint slew limit."""
        out = self.arm_targets(targets, lo, hi)
        if self.low_supply and .48 < self.ref_t < .70 and not self.stalled:
            shift = self.PUSH_OFF * math.sin(math.pi * (self.ref_t - .48) / .22) ** 2
            out = out.copy()
            for j, sign in ((4, 1.), (9, -1.)):
                out[j] = max(lo[j], min(hi[j], out[j] + sign * shift))
        return out

    def sync_turn(self, dt, gravity, reference):
        """Allow extra time to turn over without repeating a frame indefinitely."""
        if self.stalled or self.inverted or not .90 <= self.ref_t <= 1.50:
            return False
        pitch = math.atan2(-gravity[1], -gravity[2])
        if gravity[1] > 0. and gravity[2] > 0.:
            self.inverted = True
            return False
        self.peak = max(self.peak, pitch)
        # At 18:44 a 173° peak was followed by a rapid reversal. Avoid trying
        # to stand while the robot is still on the near side of the roll.
        reversing = self.peak >= math.radians(150.) and pitch < self.peak - math.radians(20.)
        self.rollback_ticks = self.rollback_ticks + 1 if reversing else 0
        if self.rollback_ticks >= 2:
            self.stalled = True
            return False
        if self.paused_last:
            self.paused_last = False
            return False
        if (not self.low_supply or reference is None or self.ref_t > 1.30 or pitch < math.radians(120.)
                or self.sync_ticks >= round(self.MAX_SYNC_WAIT / dt)):
            return False
        expected = math.atan2(-reference[1], -reference[2]) % math.tau
        if expected - pitch > self.SYNC_LAG:
            self.sync_ticks += 1
            self.paused_last = True
            return True
        return False

    def arm_targets(self, targets, lo, hi):
        """Delay elbow extension during a slow tuck without changing the actor history."""
        if self.bend_time is None or self.bend_time >= self.BEND_SECONDS or self.stalled:
            return targets
        weight = math.sin(math.pi * self.bend_time / self.BEND_SECONDS) ** 2
        out = targets.copy()
        # Each arm is shoulder pitch, shoulder roll, elbow. Joint axes are mirrored.
        for i, sign in ((N_LEG, 1.), (N_LEG + 3, -1.)):
            out[i + 1] += sign * weight * self.SHOULDER_ROLL
            out[i + 2] += sign * weight * self.ELBOW
        return np.clip(out, lo, hi)

    def hold(self, ref_t, dt, gravity, gyro=None, reference=None):
        self.ref_t = ref_t
        self.elapsed = ref_t + (self.waited + self.sync_ticks) * dt
        # The reference clock pauses at the tuck. Advance the bend in real
        # control ticks so a repeated frame cannot keep the arms bent.
        if self.bend_time is not None:
            self.bend_time += dt
        # At 580 ms this reference is pitched 42 degrees forward. In the failed
        # roll the body was only at 32 degrees. Repeat this frame for up to 80 ms
        # while still evaluating feedback, writing targets and checking voltage.
        if abs(ref_t - .58) < dt / 2:
            # Leave a roll that's already on pace alone. Once waiting, allow
            # the body to travel through the two-degree margin before release.
            pitch = math.atan2(-gravity[1], -gravity[2])
            if self.waited >= round(.08 / dt):
                # Still short after the entire wait: do not push off from an upright pose.
                self.stalled = pitch < math.radians(38)
            elif pitch < math.radians(40 if self.waited else 38):
                # The two planted-hand runs reached 32–37° at 3.9–4.3 rad/s.
                # Faster entries can catch up during the usual wait alone.
                if (not self.waited and pitch >= math.radians(30)
                        and gyro is not None and 3. <= gyro[0] <= 4.5):
                    self.bend_time = dt
                self.waited += 1
                return True
        # If the hands plant and the torso starts falling back, stop before
        # extending into the floor. The failed roll peaked at 114 degrees and
        # lost 9 degrees by 900 ms. Ignore small dips and rolls already over.
        if .70 <= ref_t < .96:
            pitch = math.atan2(-gravity[1], -gravity[2])
            self.peak = max(pitch, self.peak)
            if (math.radians(100) <= self.peak < math.radians(120)
                    and 0. < pitch < self.peak - math.radians(9)):
                self.stalled = True
        # The reference is going over the head now. If the torso is still on
        # the near side of 120 degrees, the following arm sweep can load a
        # planted elbow. Use the normal motion fault path before that sweep.
        if .96 <= ref_t < 1.10:
            short = gravity[2] < .5 and gravity[1] <= 0.  # exclude the far side of the roll
            self.behind = self.behind + 1 if short else 0
            self.stalled = self.behind >= 3
        if self.bend_time is not None and not self.cleared:
            # A planted roll can clear 120° yet stay loaded at 125–135°.
            # Latch passage so the check cannot fire on the way back to Stand.
            self.cleared = gravity[2] >= -math.cos(math.radians(140)) or (gravity[1] > 0. and gravity[2] > 0.)
            # Allow a slow but advancing turn another 160 ms. A return below
            # 120° after the handoff cannot use that extra extension.
            if not self.cleared and (self.bend_time >= 1.02 or (self.bend_time >= .86 and gravity[2] < .5)):
                self.stalled = True
        return self.sync_turn(dt, gravity, reference)


def stalled_tuck(ref_t, pitch):
    """Keep hand support when the torso is still low at the arm handoff."""
    # The reference is below 55°. In high-grip simulations, even 67–70°
    # can leave the feet too far behind the hands to extend the knees.
    return 4.10 <= ref_t < 4.40 and pitch > math.radians(66)


class Controller:
    def __init__(self, robot: dict, files: dict):
        """files: task -> loaded npz."""
        self.th = robot["thresholds"]
        self.tasks = {t: Task(d) for t, d in files.items()}
        self.policies = {t: Policy(d) for t, d in files.items()}
        self.kin = Kinematics(robot["kinematics"])
        self.dt = float(robot["dt"])
        self.goal_height = robot["goal_height"]
        if not {"walk", "run", "posture"} & set(self.tasks):
            raise ValueError("needs a walk, run or posture policy to stand on")
        self.command = np.zeros(3)
        self.state, self.task, self.timer, self.down_for, self.time = None, None, 0.0, 0.0, 0.0
        self.run_stopping, self.run_stop_elapsed = False, 0.0
        self.pushup_stop = self.dance_stop = False
        self.log: list[tuple[float, str]] = []
        self.targets = None
        self.ref_final_t = 0.0
        # This splice is specific to the deployed 50 Hz reference and a standing start.
        reverse = files.get("reverse_somersault", {})
        self.short_reverse = (str(reverse.get("run", "")) == "reverse_somersault_clockless_20261212"
                              and math.isclose(self.dt, .02) and len(reverse["ref_act"]) == 303)
        self.reverse_entry = None
        self.reverse_landing = None

    @property
    def current(self) -> Task:
        return self.tasks[self.task]

    @property
    def can_roll_to_fours(self):
        return (self.short_reverse and "knuckle_walk" in self.tasks
                and self.tasks["knuckle_walk"].fours_act is not None and self.task_of("fours_up") is not None)

    def task_of(self, state: str) -> str | None:
        if state == "stand" and "walk" in self.tasks:
            return "walk"
        if state == "stand" and "run" in self.tasks:
            return "run"
        for task in (POLICY_OF[state], FALLBACK_OF.get(state)):
            if task in self.tasks:
                return task
        return None

    def start(self, state: str, targets: np.ndarray) -> None:
        """Begin in `state` with the servos holding `targets` (the pose the robot was brought to)."""
        self.targets = np.asarray(targets, dtype=float).copy()
        self._enter(state)

    # ---------------------------------------------------------------- requests (as mico.skills)
    def set_command(self, cmd) -> None:
        self.command = np.array(cmd, dtype=float)
        if self.state in ("stand", "walk", "run"):
            moving = bool(np.any(np.abs(self.command) > 1e-3))
            if not moving and self.run_stopping:
                return
            self.run_stopping = False
            if not moving:
                if self.state == "run" and "walk" in self.tasks:
                    self.run_stopping, self.run_stop_elapsed = True, 0.0
                    self._enter("walk", keep_policy=True)
                else:
                    self._enter("stand", keep_policy=True)
            elif self.command[0] > 0.3 and "run" in self.tasks:
                t = self.tasks["run"]
                ranges = np.array([t.vx_range, t.vy_range, t.wz_range])
                self.command = np.clip(self.command, ranges[:, 0], ranges[:, 1])
                self._enter("run", keep_policy=True)
            elif "walk" in self.tasks:
                self.command[0] = np.clip(self.command[0], *self.tasks["walk"].vx_range)
                self._enter("walk", keep_policy=True)
        elif self.state == "fours":
            self._enter("fours", keep_policy=True)

    def sit(self) -> None:
        if self.state in ("stand", "walk", "run", "standing_up") and "posture" in self.tasks:
            self._enter("sitting_down")

    def stand(self, q: np.ndarray | None = None, gravity: np.ndarray | None = None) -> None:
        if self.state == "dance":
            self.dance_stop = True
            return
        if self.state == "pushup":
            self.pushup_stop = True
            return
        if self.state == "pushup_down":
            self._enter("fours")
        if self.state in ("sitting", "sitting_down"):
            self._enter("standing_up")
        elif self.state == "fours" and self.task_of("fours_up") is not None and q is not None:
            self._enter("fours_up")
            self.current.ref_t = self.current.nearest_reference_time(q, gravity)

    def fours(self) -> None:
        if self.state in ("stand", "walk", "run") and "knuckle_walk" in self.tasks:
            # Begin the same stationary descent as push-ups. A new command can steer on all fours.
            self.command[:] = 0.
            self._enter("fours")

    def trick(self, task: str) -> None:
        """Run a trick. Both backward rolls share one actor and have distinct finishes."""
        if task == "dance" and self.state == "dance":
            self.dance_stop = True
            return
        self.dance_stop = False
        if task == MONKEY_ROLL:
            if self.state != "stand" or not self.can_roll_to_fours:
                return
        elif self.state not in ("stand", "walk", "run") or task not in self.tasks:
            return
        self.command[:] = 0.0
        self._enter(task)

    def pushup(self) -> None:
        if "pushup" not in self.tasks or "knuckle_walk" not in self.tasks:
            return
        self.pushup_stop = False
        if self.state == "fours":
            self._enter("pushup")
        elif self.state in ("stand", "walk", "run"):
            self._enter("pushup_down")

    # ---------------------------------------------------------------- loop
    def _enter(self, state: str, keep_policy: bool = False) -> None:
        if state == MONKEY_ROLL and (self.state != "stand" or not self.can_roll_to_fours):
            raise RollStalled("Backward roll to All Fours requires Stand and the supported policies")
        if state != "walk":
            self.run_stopping = False
        old = self.task
        task = self.task_of(state)
        t = self.tasks[task]
        if task in REFERENCE_TASKS and (old != task or self.state != state):
            t.restart_reference()
            if task == "somersault":
                self.forward_roll = ForwardRoll()
            elif task == "reverse_somersault":
                self.reverse_entry = ReverseRollEntry() if self.short_reverse and self.state == "stand" else None
                pose = self.tasks["knuckle_walk"].fours_act if state == MONKEY_ROLL else None
                self.reverse_landing = ReverseRollLanding(pose) if self.reverse_entry is not None else None
        if task in ROLL_TASKS:
            moving = np.abs(t.ref_act - t.ref_act[-1]).max(axis=1) > 0.02
            self.ref_final_t = (np.nonzero(moving)[0].max() + 1) * t.dt if moving.any() else 0.0
        t.goal = (1 if state in ("sitting_down", "sitting") else 0) if task == "posture" else 0
        cmd = self.command if state in ("walk", "run", "fours") else np.zeros(3)
        if self.run_stopping:
            cmd = np.array([min(0.22, self.tasks["walk"].vx_range[1]), 0.0, 0.0])
        t.command = cmd.copy()
        if (state == "stand" and task == "walk") or (old != task and task in ("walk", "run", "knuckle_walk")):
            t.phase = 0.0
        if old != task:
            t.last_action = t.action_for_targets(self.targets)
        self.task = task
        if state != self.state:
            self.log.append((round(self.time, 2), state))
        self.state, self.timer = state, 0.0

    def measure(self, gyro, gravity, q, dq) -> dict:
        g = np.asarray(gravity, dtype=float)
        up = float(-g[2])  # R[2, 2]
        pitch = math.atan2(-g[1], -g[2])  # R[2, 1], R[2, 2]
        roll = float(-g[0])  # R[2, 0]
        height = self.kin.height(q, g)
        still = float(np.linalg.norm(gyro)) < STILL_GYRO and float(np.mean(np.abs(dq))) < STILL_JOINTS
        sit_err = np.asarray(q) - self.tasks["posture"].goal_act[1] if "posture" in self.tasks else np.zeros(1)
        return dict(up=up, pitch=pitch, roll=roll, height=height, still=still, sit_err=float(sit_err @ sit_err))

    def step(self, gyro, gravity, q, dq) -> np.ndarray:
        """One 50 Hz step: act on the current state's policy, update the clocks and the state; returns the targets."""
        th, t = self.th, self.current
        entry = None
        landing = self.reverse_landing if self.task == "reverse_somersault" else None
        if self.task == "reverse_somersault" and self.reverse_entry is not None:
            entry = self.reverse_entry.step(t, self.targets, gyro, gravity, q)
        if landing:
            landing.synchronize(t, gyro, gravity)
        obs = t.observation(gyro, gravity, q, dq)
        self.targets = t.apply_action(self.policies[self.task].act(obs))
        if entry is not None:
            self.targets = entry
        m = self.measure(gyro, gravity, q, dq)
        ref_t = t.ref_t if landing else 0.
        rolling = self.state == "somersault"
        reference = t.ref_gravity[t.ref_index()] if rolling and .90 <= t.ref_t <= 1.30 else None
        hold = rolling and self.forward_roll.hold(t.ref_t, self.dt, gravity, gyro, reference)
        if landing:
            if landing.wait_in_squat(ref_t, m, q, dq):
                landing.ticks += 1
                hold = True
            else:
                hold = landing.slow(ref_t)
        if not hold:
            t.advance(advance_phase=not (self.state == "stand" and self.task == "walk"))
        if landing and ref_t >= landing.START - 1e-6:
            # Aim for the next reference pose, or the same pose on a held frame.
            self.targets = landing.shape(self.targets, ref_t, t.ref_gravity[t.ref_index()],
                                         gyro, gravity, t.ctrl_lo, t.ctrl_hi)
        if rolling and self.forward_roll.stalled:
            raise RollStalled("Forward somersault stalled before inversion")
        if rolling and (self.forward_roll.bend_time is not None or self.forward_roll.low_supply):
            self.targets = self.forward_roll.shape_targets(self.targets, t.ctrl_lo, t.ctrl_hi)
        self.time += self.dt
        dt = self.dt
        up, height, still = m["up"], m["height"], m["still"]
        standing = up > th["standing_up"] and height > th["standing_height"] and still
        sitting_like = self.state in ("sitting_down", "sitting", "standing_up")
        if self.state in ("fours", "fours_up", "pushup_down", "pushup"):
            down = (not th["fours_pitch"][0] < m["pitch"] < th["fours_pitch"][1] or abs(m["roll"]) > th["fours_roll"]
                    or height < (0.07 if self.state == "pushup" else th["fours_height"]))
        else:
            down = up < th["fallen_up"] or (height < th["fallen_height"] and not sitting_like)
        self.down_for = self.down_for + dt if down else 0.0
        t = self.current
        if self.state == "pushup_down":
            ready = 0.8 < m["pitch"] < 1.5 and height > 0.09 and still
            self.timer = self.timer + dt if ready else 0.0
            if self.timer >= th["settle_for"]:
                self._enter("pushup")
            elif self.time - self.log[-1][0] > 6.0:
                self._enter("fours")
        elif self.state == "pushup" and (t.ref_t >= t.ref_intro_steps * t.dt + 3 * t.ref_cycle_duration or
                                          self.pushup_stop and t.ref_t > t.ref_intro_steps * t.dt + 0.3
                                          and t.ref_index() <= t.ref_intro_steps + 2):
            self._enter("fours")
            self.stand(q, gravity)
        elif self.state == MONKEY_ROLL:
            monkey = landing.monkey
            if ref_t >= monkey.START - 1e-6 and monkey.step(self.targets, q, dq, m):
                self.down_for = 0.
                self.command[:] = 0.
                self._enter("fours")
        elif self.state in ROLL_TASKS:
            if landing and ref_t >= landing.START - 1e-6:
                # The intentional low squat also counts toward down_for. Require
                # sustained tilt on its own before stopping the rise.
                landing.tilted_for = landing.tilted_for + dt if up < th["fallen_up"] else 0.
                if t.ref_t >= 4.92 and landing.tilted_for >= th["fallen_for"]:
                    raise RollStalled("Backward roll lost support during the rise")
            if t.ref_t >= self.ref_final_t:
                landed = up > th["standing_up"] and height > th["standing_height"]
                if landing:
                    # The torso can pass through vertical while tipping. Count
                    # only consecutive quiet samples and keep the original deadline.
                    landed = landed and up > .98 and landing.steady_for_stand(gyro, gravity, dq)
                self.timer = self.timer + dt if landed else 0.0
                held = landing.holds + landing.waited if landing else 0
                if self.timer >= th["settle_for"]:
                    self._enter("stand")
                elif t.ref_t + held * dt >= t.ref_duration + th["somersault_land"]:
                    if landing and "getup" not in self.tasks:
                        raise RollStalled("Backward roll did not settle before timeout")
                    self._enter("getup" if "getup" in self.tasks else "stand")
        elif self.state == "dance" and self.dance_stop and t.ref_index() <= 2 and t.ref_t > 0.3:
            self.command[:] = 0.0
            self._enter("stand")
        elif self.state in ("kick", "chest_beat") and t.ref_t >= t.ref_duration and standing:
            self._enter("stand")
        elif (self.state != "getup" and "getup" in self.tasks and self.down_for >= th["fallen_for"]
              and not (sitting_like and up >= th["fallen_up"])):
            self._enter("getup")
        elif (self.state == "fours_up" and self.task == "recovery" and "knuckle_walk" in self.tasks
              and stalled_tuck(t.ref_t, m["pitch"])):
            # Don't straighten the knees with the torso still over the hands.
            # Stay on all fours until the operator explicitly requests another rise.
            self.command[:] = 0.
            self.targets = np.asarray(q).copy()
            self._enter("fours")
        elif self.state in ("kick", "chest_beat", "fours_up") and t.ref_t > t.ref_duration + 2.0:
            self._enter("getup" if "getup" in self.tasks else "stand")
        elif self.state in ("getup", "standing_up", "fours_up"):
            # The rise from all fours hands over upright and high, still or not (mico.skills, 2026-12-13): once up,
            # the recovery policy kept the robot shaking, "still" never held and the timeout ended the rise in getup.
            # The rise from sitting likewise (2026-12-13): on the fitted model the posture policy, once up, stepped
            # backward without end and never came to rest (27 cm in 15 s; handed over, 6 cm and a quiet Stand).
            if self.state in ("fours_up", "standing_up"):
                standing = up > th["standing_up"] and height > th["standing_height"]
            self.timer = self.timer + dt if standing else 0.0
            if self.timer >= th["settle_for"]:
                self._enter("stand")
        elif self.state == "sitting_down":
            seated = abs(height - self.goal_height[1]) < th["sit_height"] and m["sit_err"] < th["sit_pose"] and still
            self.timer = self.timer + dt if seated else 0.0
            if self.timer >= th["settle_for"]:
                self._enter("sitting", keep_policy=True)
        elif self.run_stopping:
            self.run_stop_elapsed += dt
            walking = up > th["standing_up"] and height > th["standing_height"]
            self.timer = self.timer + dt if walking else 0.0
            walk_for = max(th["run_stop_walk_for"], self.tasks["walk"].gait_period)
            if self.run_stop_elapsed >= walk_for and self.timer >= th["settle_for"]:
                self._enter("stand", keep_policy=True)
        self.last_measure = m
        return self.targets
