"""One skill's observation, action-to-target mapping and clocks: mico.env.MicoWalkEnv without the physics.

Mirrors (and is checked against, by export_robot_policies.py) MicoWalkEnv._obs, apply_action, _action_base,
style_reference, _ref_index, _pushup_phase, restart_reference, nearest_reference_time, action_for_ctrl and the
clock updates of MicoWalkEnv.step. Arrays are in ACT_JOINTS order (robot.json "joints")."""
from __future__ import annotations

import math

import numpy as np

CYCLIC_TASKS = ("pushup", "dance")
ROLL_TASKS = ("somersault", "reverse_somersault")
MOTION_TASKS = ("recovery", "dance", "kick", "chest_beat")
REFERENCE_TASKS = ("getup", "pushup", *ROLL_TASKS, *MOTION_TASKS)
RESIDUAL_TASKS = ("pushup", *ROLL_TASKS, *MOTION_TASKS)
N_LEG = 10  # LEG_JOINTS come first in ACT_JOINTS, then 6 arm joints, then 3 neck joints
N_ARM = 6


class Task:
    def __init__(self, data):
        g = lambda k: np.asarray(data[k], dtype=np.float64)
        self.name = str(data["task"])
        self.dt = float(data["dt"])
        self.gait_period = float(data["gait_period"])
        self.action_scales, self.ctrl_lo, self.ctrl_hi = g("action_scales"), g("ctrl_lo"), g("ctrl_hi")
        self.default_act, self.goal_act, self.goal_height = g("default_act"), g("goal_act"), g("goal_height")
        self.obs_scale = g("obs_scale")
        self.fours_act = g("fours_act") if "fours_act" in data else None
        self.ref_act, self.ref_gravity = g("ref_act"), g("ref_gravity")
        self.ref_intro_steps = int(data["ref_intro_steps"])
        self.track_pose_sigma, self.track_gravity_sigma = float(data["track_pose_sigma"]), float(data["track_gravity_sigma"])
        self.style = {k[len("style_"):]: float(data[k]) for k in (data.files if hasattr(data, "files") else data) if k.startswith("style_")}
        self.vx_range, self.vy_range, self.wz_range = g("vx_range"), g("vy_range"), g("wz_range")
        n = len(self.default_act)
        self.phase, self.ref_t, self.goal = 0.0, 0.0, 0
        self.command = np.zeros(3)
        self.last_action = np.zeros(n)
        self.targets = self.default_act.copy()

    # ---------------------------------------------------------------- clocks and references
    @property
    def ref_duration(self) -> float:
        return (len(self.ref_act) - 1) * self.dt

    @property
    def ref_cycle_duration(self) -> float:
        return self.ref_duration - self.ref_intro_steps * self.dt

    def pushup_phase(self) -> float:
        intro = self.ref_intro_steps * self.dt
        return self.ref_t / intro - 1 if self.ref_t < intro else ((self.ref_t - intro) / self.ref_cycle_duration) % 1.0

    def ref_index(self, ahead: int = 0) -> int:
        k = int(round(self.ref_t / self.dt)) + ahead
        if self.name in CYCLIC_TASKS and k >= self.ref_intro_steps:
            return self.ref_intro_steps + (k - self.ref_intro_steps) % (len(self.ref_act) - self.ref_intro_steps - 1)
        return min(k, len(self.ref_act) - 1)

    def restart_reference(self) -> None:
        self.ref_t = 0.0
        if self.name in CYCLIC_TASKS:
            self.phase = self.pushup_phase()

    def nearest_reference_time(self, q: np.ndarray, gravity: np.ndarray) -> float:
        """Time of the reference pose nearest the robot's servo angles and torso tilt (up = -gravity in the body)."""
        cost = (np.sum((self.ref_act - q) ** 2, axis=1) / self.track_pose_sigma
                + np.sum((self.ref_gravity - gravity) ** 2, axis=1) / self.track_gravity_sigma)
        return float(np.argmin(cost)) * self.dt

    def advance(self, *, advance_phase: bool = True) -> None:
        """The clocks after one control step (MicoWalkEnv.step, after the physics)."""
        self.ref_t += self.dt
        if advance_phase:
            self.phase = self.pushup_phase() if self.name in CYCLIC_TASKS else (self.phase + self.dt / self.gait_period) % 1.0

    # ---------------------------------------------------------------- actions
    def style_reference(self) -> np.ndarray:
        st = self.style
        cx, cy, cz = self.command.tolist()
        s1, s2 = math.sin(2 * math.pi * self.phase), math.sin(4 * math.pi * self.phase)
        speed = min(max(math.hypot(cx, cy) / st["full_speed"], 0.0), 1.0)
        speed = max(speed, 0.5 * min(1.0, abs(cz) / 0.6))
        swing = st["arm_swing_idle"] + (st["arm_swing_walk"] - st["arm_swing_idle"]) * speed
        ref = self.default_act[N_LEG:].copy()
        for k, side_sign in ((0, 1.0), (3, -1.0)):
            ref[k] += -swing * s1
            ref[k + 1] += side_sign * (st["arm_out"] + st["arm_flap"] * s2 * speed)
            ref[k + 2] += -side_sign * st["elbow_bounce"] * 0.5 * (1 + s2) * speed
        ref[N_ARM + 0] += min(max(st["head_turn"] * cz, -0.6), 0.6)
        ref[N_ARM + 1] += -st["head_look_up"] + st["head_nod"] * s2 * speed
        ref[N_ARM + 2] += st["head_bob"] * s1 * speed
        return ref

    def action_base(self) -> np.ndarray:
        if self.name in ("walk", "run"):
            return np.concatenate([self.default_act[:N_LEG], self.style_reference()])
        if self.name in RESIDUAL_TASKS:
            return self.ref_act[self.ref_index(ahead=1)]
        if self.name == "knuckle_walk":
            return self.fours_act
        return self.goal_act[self.goal] if self.name == "posture" else self.default_act

    def apply_action(self, action: np.ndarray) -> np.ndarray:
        """Servo targets (rad, joint frame) for an action; keeps the clipped action as the next `last_action`."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.targets = np.clip(self.action_base() + action * self.action_scales, self.ctrl_lo, self.ctrl_hi)
        self.last_action = action
        return self.targets

    def action_for_targets(self, targets: np.ndarray) -> np.ndarray:
        """The action giving these targets in this task (handing over between policies without a jump)."""
        return np.clip((np.asarray(targets) - self.action_base()) / self.action_scales, -1.0, 1.0)

    # ---------------------------------------------------------------- observation
    def observation(self, gyro: np.ndarray, gravity: np.ndarray, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """gyro (rad/s) and gravity (unit vector) in the torso frame, servo angles and speeds (rad, rad/s)."""
        n = len(q)
        o = np.zeros(3 + 3 + 3 + 3 * n + 3)
        o[0:3], o[3:6] = gyro, gravity
        o[6:9] = self.command * (4.0, 4.0, 1.0)
        o[9:9 + n] = q - self.default_act
        o[9 + n:9 + 2 * n] = dq
        o[9 + 2 * n:9 + 3 * n] = self.last_action
        o[-3:-1] = math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)
        o[-1] = (self.pushup_phase() if self.name in CYCLIC_TASKS else
                 min(self.ref_t / self.ref_duration, 1.0) if self.name in REFERENCE_TASKS else self.goal)
        return (o * self.obs_scale).astype(np.float32)
