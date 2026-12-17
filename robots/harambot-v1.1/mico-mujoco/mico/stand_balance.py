"""Stand trials shared by the Studio and exported-policy MuJoCo evaluators."""
from dataclasses import dataclass

import numpy as np

from mico.env import heading_yaw
from mico.hardware_control import make_stand_pose, studio_control
from mico.stability import quiet_frames


def pose(**inputs):
    packet = dict(stand_id=1, left=0, right=0, yaw=0, pitch=0)
    return studio_control.pose_input({**packet, **inputs})


@dataclass(frozen=True)
class Phase:
    name: str
    # Phone inputs in StandPose order. Diagonal head inputs must fit the joystick.
    levels: tuple = studio_control.StandPose.NEUTRAL
    push: tuple = (0., 0.)  # forward, left, in units of the trial's impulse
    push_at: float = 0.

    @property
    def deadline(self):
        # A full lift through StandPose and the arm filter takes about 1.5 s.
        return 1. if any(self.push) and not self.push_at else 2.


LEFT = pose(left=1, yaw=.6, pitch=.6)
RIGHT = pose(right=1, yaw=-.6, pitch=-.6)
RELEASE = Phase("release")
STAND = {
    "stand_push": (Phase("forward", push=(1, 0)), Phase("backward", push=(-1, 0)),
                   Phase("left", push=(0, 1)), Phase("right", push=(0, -1))),
    "stand_arms": (Phase("left", pose(left=1), (0, 1), .6), Phase("right", pose(right=1)),
                   Phase("both", pose(left=1, right=1)), RELEASE),
    "stand_swing": (Phase("forward", pose(left_forward=1, right_forward=1), (1, 0), .4),
                    Phase("backward", pose(left_forward=-1, right_forward=-1)),
                    Phase("opposite", pose(left_forward=1, right_forward=-1)), RELEASE),
    "stand_head": (Phase("look_left", pose(yaw=1), (0, 1), .3), Phase("look_right", pose(yaw=-1)),
                   Phase("up", pose(pitch=-1)), Phase("down", pose(pitch=1)), RELEASE),
    "stand_combined": (Phase("left_down", LEFT, (0, 1), .4), Phase("right_up", RIGHT),
                       Phase("held_push", RIGHT, (1, 0)), RELEASE),
}


def stand_seconds(task):
    """Keep each pose for one second after its deadline, two for the last one."""
    return sum(p.deadline + 1 for p in STAND[task]) + 1


class StandTrial:
    """Replay the phone controls at zero walking command, without resetting between phases."""

    def __init__(self, task, env, push):
        control = getattr(env, "body_control", None)
        self.pose = control.stand_pose if control is not None else make_stand_pose(env)
        self.indices = env.act_qpos[[axis[0] for axis in self.pose.axes]]
        self.dt = env.dt
        self.phases = []
        self.impulses = {}
        self.levels = {}
        start = 0
        for i, phase in enumerate(STAND[task]):
            last = i == len(STAND[task]) - 1
            end = start + round((phase.deadline + (2 if last else 1)) / self.dt)
            self.levels[start] = phase.levels
            impulse = np.array(phase.push) * push
            if impulse.any():
                self.impulses[start + round(phase.push_at / self.dt)] = impulse
            self.phases.append((phase, start, end, impulse))
            start = end
        self.length = start
        self.samples = []

    def drive(self, env, tick):
        if tick in self.levels:
            self.pose.levels = self.levels[tick]
        if tick in self.impulses:
            yaw = heading_yaw(env._base_rotation())
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            f, left = self.impulses[tick]
            env.push(f * forward + left * np.array([-forward[1], forward[0]]))

    def record(self, env, state, feet):
        d = env.data
        self.samples.append((d.qpos[:3].copy(), env._base_rotation()[2].copy(), d.qpos[self.indices],
                             state == "stand", bool(np.all(feet)), np.abs(d.qvel[env.act_qvel]).mean(),
                             np.linalg.norm(d.qvel[3:6]), np.linalg.norm(d.qvel[:2])))

    def score(self, warmup):
        """Check sustained recovery while loaded and on release, relative to the same initial stance."""
        n = len(self.samples) - warmup
        if n <= 0:
            return dict(recovered=False, executed=False, reason="interrupted during warmup")
        xyz, up, angles, stand, feet, joint, gyro, speed = map(np.asarray, zip(*self.samples))
        before = slice(warmup - round(.4 / self.dt), warmup)
        origin = xyz[before, :2].mean(axis=0)
        upright = up[before].mean(axis=0)
        upright /= np.linalg.norm(upright)
        tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))
        change = np.degrees(np.arccos(np.clip(up @ upright, -1, 1)))
        drift = np.linalg.norm(xyz[:, :2] - origin, axis=1)
        checks = dict(stand=stand, feet=feet, quiet=quiet_frames(joint, gyro, speed),
                      height=xyz[:, 2] > .15, tilt=tilt <= 8, lean=change <= 5, drift=drift <= .03)
        steady = np.logical_and.reduce(list(checks.values()))
        neutral = np.degrees(angles[before].mean(axis=0))
        extent = np.degrees([axis[1] for axis in self.pose.axes])
        tolerance = np.array([6 if name.startswith("neck") else 10 for name, *_ in self.pose.AXES])
        reports = {}
        previous = np.zeros_like(neutral, dtype=bool)
        for phase, start, end, impulse in self.phases:
            if n < end:
                reports[phase.name] = dict(pose_ok=False, recovered=False, reason="interrupted")
                break
            span = slice(warmup + start, warmup + end)
            # Use measured joints. A blocked lift, reversed gaze or stuck release cannot pass.
            levels = np.array(phase.levels)
            goal = neutral * (1 - abs(levels)) + levels * extent
            measured = np.degrees(angles[span])
            # Uncommanded axes are free to counterbalance. Check newly released joints too,
            # and require the complete neutral pose on the final return.
            active = levels != 0
            required = active | previous if active.any() else np.ones_like(active)
            reached = (abs(measured[:, required] - goal[required]) <= tolerance[required]).all(axis=1)
            previous = active
            late = round(phase.deadline / self.dt)
            unstable = np.flatnonzero(~steady[span])
            recovery = (int(unstable[-1]) + 1) if unstable.size else 0
            reports[phase.name] = dict(
                pose_ok=bool(reached[late:].all()), recovered=bool(recovery <= late),
                recovery_s=round(recovery * self.dt, 3) if recovery < len(measured) else None,
                missed=[key for key, ok in checks.items() if not ok[span][late:].all()],
                push_mps=impulse.tolist(), angles_deg=measured[-1].round(2).tolist())
        ready = bool(steady[before].all())
        peak = float(tilt[warmup:].max())
        return dict(started_stable=ready, stayed_standing=bool(stand.all()),
                    executed=all(p["pose_ok"] for p in reports.values()),
                    recovered=bool(ready and stand.all() and peak <= 15
                                   and all(p["recovered"] for p in reports.values())),
                    peak_tilt_deg=peak, max_drift_m=float(drift[warmup:].max()), phases=reports)
