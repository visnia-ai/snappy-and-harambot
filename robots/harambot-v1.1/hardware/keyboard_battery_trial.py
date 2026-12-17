"""Operator-driven keyboard trial for the lower-power Sit on battery power."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from harambot_runtime import robot
from harambot_runtime.controller import Controller


SIT_STATES = ("sitting_down", "sitting")
SEATED_READY_S = .8
DESCENT_ERROR_LIMIT = math.radians(4.)
SEATED_ADJUSTMENT_S = 1.
SEATED_LEFT_ADJUSTMENT_DEG = {"hip_pitch": -3., "elbow": -4., "ankle": 7.}
SEATED_LIMIT_MARGIN = math.radians(1.)


class BatteryTrial(Controller):
    def __init__(self, config, files):
        super().__init__(config, files)
        joints = {joint["name"]: i for i, joint in enumerate(config["joints"])}
        self.descent_joints = np.array([
            i for name, i in joints.items()
            if name.startswith("neck_") or name.endswith(("_roll", "_yaw"))
        ], dtype=np.intp)
        seat = self.tasks["posture"].goal_act[1]
        self.seated_adjustment = np.zeros_like(seat)
        for side, sign in (("left", 1.), ("right", -1.)):
            for joint, degrees in SEATED_LEFT_ADJUSTMENT_DEG.items():
                name = f"{side}_{joint}"
                index = joints[name]
                adjustment = math.radians(sign * degrees)
                angle = seat[index] + adjustment
                limits = config["joints"][index]
                if min(angle - limits["lo"], limits["hi"] - angle) < SEATED_LIMIT_MARGIN:
                    raise ValueError(f"Lower-power Sit target is too close to the joint limit at {name}")
                self.seated_adjustment[index] = adjustment
        self.reset_posture_trial()

    def reset_posture_trial(self):
        self.near_seat = self.seated_for = self.upright_for = 0.
        self.hold_start = self.handoff_start = self.request_time = None
        self.seated_adjustment_start = None
        self.sit_feedback = None

    def set_command(self, cmd):
        if self.state not in (*SIT_STATES, "standing_up"):
            super().set_command(cmd)

    def sit(self):
        m = getattr(self, "last_measure", {})
        if self.state != "stand" or np.any(self.command) or not m.get("still") or m["up"] <= .93:
            print("Sit requires a steady, supported Stand.", flush=True)
            return
        self.reset_posture_trial()
        super().sit()
        self.request_time = self.time

    def stand(self, q=None, gravity=None):
        if self.state in SIT_STATES:
            if self.state != "sitting" or self.seated_for < SEATED_READY_S:
                print("Rise requires a settled seat. Support Harambot and wait for the ready cue.", flush=True)
                return
            self.request_time = self.time
            self.command[:] = 0.
        super().stand(q, gravity)

    def step(self, gyro, gravity, q, dq):
        before = self.state
        if before in SIT_STATES:
            self.sit_feedback = q
            if before == "sitting" and self.seated_for >= SEATED_READY_S and self.seated_adjustment_start is None:
                self.seated_adjustment_start = self.time
        if before in (*SIT_STATES, "standing_up"):
            m = self.measure(gyro, gravity, q, dq)
            goal = self.tasks["posture"].goal_act[0 if before == "standing_up" else 1]
            leg_error = float(np.max(np.abs(q[:robot.N_LEG] - goal[:robot.N_LEG])))
            if self.request_time is not None and before != "sitting":
                timeout = 16. if before == "standing_up" else 14.
                if self.time - self.request_time >= timeout:
                    raise RuntimeError(f"The experimental posture did not finish in {timeout:.0f} seconds")
            if before == "standing_up":
                near = (m["up"] > .95 and m["height"] >= .153 and leg_error <= math.radians(16.)
                        and float(gyro @ gyro) < 1.25 ** 2)
                self.upright_for = self.upright_for + self.dt if near else 0.
                if self.upright_for >= .16:
                    self.handoff_pose, self.handoff_start = q.copy(), self.time
                    self.command[:] = 0.
                    self.start("stand", q)
            else:
                seated = (abs(m["height"] - self.goal_height[1]) <= .027 and m["up"] > .8
                          and leg_error < math.radians(16.))
                if before == "sitting":
                    prior = self.seated_for
                    self.seated_for = prior + self.dt if seated and m["still"] else 0.
                    if prior < SEATED_READY_S <= self.seated_for:
                        print("Seated and steady. Support the torso before pressing 2 to rise.", flush=True)
                if self.hold_start is None:
                    near = seated and float(gyro @ gyro) < 1.5 ** 2
                    self.near_seat = self.near_seat + self.dt if near else 0.
                    if self.near_seat >= .18:
                        self.hold_start, self.hold_from = self.time, q.copy()
                elif leg_error > .50 or m["up"] < .75:
                    self.hold_start, self.near_seat = None, 0.
        desired = super().step(gyro, gravity, q, dq)
        if self.state in SIT_STATES and self.hold_start is not None:
            self.targets = robot.blend_targets(self.hold_from, goal, min(1., (self.time-self.hold_start)/.6))
            return self.targets
        if self.state == "stand" and self.handoff_start is not None:
            elapsed = self.time - self.handoff_start
            if elapsed < .25:
                return robot.blend_targets(self.handoff_pose, desired, elapsed/.25)
            self.handoff_start = None
        return desired

    def limit_targets(self, previous, desired, *, walk_command, policy_state, reversals):
        targets = posture_targets(previous, desired, walk_command=walk_command,
                                  policy_state=policy_state, reversals=reversals)
        if policy_state not in SIT_STATES:
            return targets

        if self.seated_adjustment_start is None:
            selected = self.descent_joints
            measured = self.sit_feedback[selected]
            error = targets[selected] - measured
            targets[selected] = measured + np.clip(error, -DESCENT_ERROR_LIMIT, DESCENT_ERROR_LIMIT)
        else:
            elapsed = self.time - self.seated_adjustment_start
            weight = min(elapsed / SEATED_ADJUSTMENT_S, 1.)
            targets = robot.blend_targets(targets, targets + self.seated_adjustment, weight)

        return previous + np.clip(targets - previous, -robot.MAX_STEP, robot.MAX_STEP)


_original_limit_targets = robot.limit_targets


def posture_targets(previous, desired, *, walk_command, policy_state, reversals):
    targets = _original_limit_targets(previous, desired, walk_command=walk_command,
                                      policy_state=policy_state, reversals=reversals)
    if policy_state == "standing_up":
        targets = previous - math.expm1(-robot.PERIOD/.040) * (targets - previous)
    return targets


def main():
    root = Path.home() / "harambot" / "out_robot"
    config, files = robot.load(root)
    controller = BatteryTrial(config, files)
    runtime = robot.Robot(root, "/dev/serial0")
    runtime.ctl = controller
    runtime.no_getup = True
    robot.limit_targets = controller.limit_targets
    print("Lower-power Sit ready. Support Harambot during Sit and Rise.", flush=True)
    runtime.run()


if __name__ == "__main__":
    main()

