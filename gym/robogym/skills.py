"""Skills: walk, get up, sit down and stand up on one robot, each by its own ONNX policy, with smooth handovers.

Mico's skill controller (robots/mico/mico-mujoco/mico/skills.py) for any robogym robot. Each policy is a run's
policy.onnx with its policy.json (robogym/ppo.py: observation layout, action scale, clip and filter, gait clock, goal
or reference input): onnxruntime alone drives it, as on the robot. States, and the policy that drives each:

- "stand" / "walk": the walk policy (zero command / the velocity command);
- "getup": the getup policy, entered whenever the robot is down (the IMU's tilt, or the base low) and left once it
  stands still; the get-up reference restarts at each entry;
- "sitting_down" -> "sitting": the posture policy with the sit goal (it keeps holding the pose while sitting);
- "standing_up": the getup policy (sitting is one of its starts), then back to "stand". Rising from sitting needs
  the hands or momentum, which the getup policy learns and the posture policy need not.

Handover: at a switch, the previous action is re-expressed in the new policy's action space (the same servo targets:
action = (target - home) / scale, within its clip), so the targets don't jump; the gait clock restarts with walk.
Detection uses what the robot measures (IMU attitude, servo angles) plus the base height, which on hardware comes from
the leg angles. Thresholds are Mico's, in standing heights.

    robogym skills --robot mico --walk runs/<walk> --getup runs/<getup> --posture runs/<posture> [--seeds 5]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .evaluate import DOWN_HEIGHT, DOWN_UP, POSE_ERROR, POSE_HEIGHT, STANDING_HEIGHT, STANDING_UP, STILL_SPEED
from .robot import Robot
from .sim import BatchSim

STATES = ("stand", "walk", "getup", "sitting_down", "sitting", "standing_up")
POLICY_OF = {"stand": "walk", "walk": "walk", "getup": "getup", "sitting_down": "posture", "sitting": "posture",
             "standing_up": "getup"}


class OnnxSkill:
    """One policy: policy.onnx and the interface policy.json describes."""

    def __init__(self, run_dir: str | Path, robot: Robot):
        import onnxruntime as ort

        run_dir = Path(run_dir)
        self.meta = m = json.loads((run_dir / "policy.json").read_text())
        if m.get("joints") != robot.joints:
            raise ValueError(f"{run_dir}: the policy drives {m.get('joints')}, not {robot.name}'s joints")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(run_dir / "policy.onnx"), opts, providers=["CPUExecutionProvider"])
        self.label = f"{run_dir.name}/policy.onnx"
        self.task = m["task"]
        self.blocks = [name for name, _ in m["observation"]]
        self.home = np.asarray(m["home"], float)
        self.scale = np.broadcast_to(np.asarray(m["action_scale"], float), (robot.n,)).copy()
        self.clip, self.filter = float(m.get("network_output_clip", 4.0)), float(m.get("action_filter", 1.0))
        self.clock_hz = float(m.get("clock_hz", 0.0))
        self.command_scale = np.asarray(m.get("command_scale", [1.0, 1.0, 1.0]), float)
        self.goals = list(m.get("goals", []))
        self.reference_s = float(m.get("reference_duration_s") or 0.0)
        from .tasks import style_table
        self.style = style_table(robot, {"name": self.task, "style": m["style"]}) if m.get("style") else None

    def base(self, phase: float, command: np.ndarray) -> np.ndarray:
        """What action 0 holds: home, or for a policy with a style the style joints' reference now."""
        if self.style is None:
            return self.home
        from .tasks import style_reference
        from .xp import NumpyXP
        return style_reference(NumpyXP(), self.style, self.home, np.array([phase]), np.asarray(command, float)[None])[0]

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"obs": np.asarray(obs, np.float32)[None]})[0][0]


@dataclass
class Thresholds:
    """Mico's skill-controller thresholds (mico/skills.py), in standing heights where they are lengths."""

    fallen_up: float = DOWN_UP              # the base's up axis (z component) below this: down
    fallen_height: float = DOWN_HEIGHT      # base below this share of the standing height, while not sitting: down
    fallen_for: float = 0.15                # s, before switching to getup
    standing_up: float = STANDING_UP
    standing_height: float = STANDING_HEIGHT
    still_speed: float = STILL_SPEED        # heights/s
    settle_for: float = 0.4                 # s, standing (or sitting) still before the next state
    sit_height: float = POSE_HEIGHT         # heights, base within this of the sit pose's
    sit_pose: float = POSE_ERROR            # rad^2, mean squared joint error to the sit pose


class SkillController:
    """Drives one robot in a simulator of its own (robogym's CPU backend, nominal robot) with the three policies.
    Requests: set_command, sit, stand, push."""

    def __init__(self, robot: Robot, policies: dict[str, OnnxSkill], thresholds: Thresholds | None = None,
                 seed: int = 0, sit_pose: str = "sit"):
        missing = {"walk", "getup", "posture"} - set(policies)
        if missing:
            raise ValueError(f"missing policies: {sorted(missing)}")
        self.robot, self.policies, self.th = robot, policies, thresholds or Thresholds()
        self.sim = BatchSim(robot, 1, nthread=1, seed=seed, variants=False)
        self.sim.reset(None, joint_noise=0.0)
        self.sit_q = robot.poses[sit_pose][robot.qpos_adr]
        self.sit_height = float(robot.poses[sit_pose][robot.base_qpos + 2])
        self.command = np.zeros(3)                  # m/s forward, m/s left, rad/s turn
        self.action = np.zeros(robot.n)             # the current policy's (filtered) action
        self.phase = 0.0
        self.ref_t = 0.0
        self.state: str | None = None
        self.timer = self.down_for = self.time = 0.0
        self.log: list[tuple[float, str]] = []
        self.sim.step(robot.home[None])             # one step, so the sensors read something
        self._enter("stand")

    # ------------------------------------------------------------------------------------------ requests
    def set_command(self, cmd) -> None:
        self.command = np.asarray(cmd, float)[:3]
        if self.state in ("stand", "walk"):
            self._enter("walk" if np.any(np.abs(self.command) > 1e-3) else "stand")

    def sit(self) -> None:
        if self.state in ("stand", "walk", "standing_up"):
            self._enter("sitting_down")

    def stand(self) -> None:
        if self.state in ("sitting", "sitting_down"):
            self._enter("standing_up")

    def push(self, velocity) -> None:
        """Kick the base horizontally (m/s)."""
        d = self.sim._v0 + self.robot.base_dof
        self.sim.state[0, d:d + 2] += np.asarray(velocity, float)[:2]

    # ------------------------------------------------------------------------------------------ loop
    @property
    def policy(self) -> OnnxSkill:
        return self.policies[POLICY_OF[self.state]]

    def _enter(self, state: str) -> None:
        old = self.policy if self.state is not None else None
        new = self.policies[POLICY_OF[state]]
        if old is not new:
            # the same servo targets, expressed for the new policy
            target = self.sim.target[0]
            cmd = self.command if state == "walk" else np.zeros(3)
            phase = 0.0 if POLICY_OF[state] == "walk" else self.phase
            self.action = np.clip((target - new.base(phase, cmd)) / new.scale, -new.clip, new.clip)
        if POLICY_OF[state] == "walk" and (old is not new):
            self.phase = 0.0
        if POLICY_OF[state] == "getup" and (old is not new or self.state != state):
            self.ref_t = 0.0                        # the get-up reference from its start (from sitting too)
        if state != self.state:
            self.log.append((round(self.time, 2), state))
        self.state, self.timer = state, 0.0

    def goal_index(self) -> int:
        p = self.policy
        if not p.goals:
            return 0
        want = "sit" if self.state in ("sitting_down", "sitting") else "home"
        return p.goals.index(want) if want in p.goals else 0

    def observe(self) -> np.ndarray:
        s, p = self.sim, self.policy
        cmd = self.command if self.state == "walk" else np.zeros(3)
        parts = {"gyro": s.reading("gyro")[0], "gravity": s.gravity[0], "joint_pos_minus_home": s.joint_pos[0] - p.home,
                 "joint_vel": s.joint_vel[0], "last_action": self.action,
                 "command_fwd_side_turn_normalised": cmd / p.command_scale,
                 "gait_clock_sin_cos": np.array([np.sin(self.phase), np.cos(self.phase)]),
                 "goal_index": np.array([float(self.goal_index())]),
                 "reference_progress": np.array([min(self.ref_t / max(p.reference_s, 1e-9), 1.0)])}
        return np.concatenate([parts[b] for b in p.blocks]).astype(np.float32)

    def measure(self) -> dict:
        s, h = self.sim, self.robot.home_height
        x, y = s.base_quat[0, 1], s.base_quat[0, 2]
        return dict(up=float(1 - 2 * (x * x + y * y)), height=float(s.base_pos[0, 2]),
                    speed=float(np.linalg.norm(s.base_vel[0, :2])), feet_down=bool(s.foot_contact[0].all()),
                    sit_err=float(((s.joint_pos[0] - self.sit_q) ** 2).mean()), h=h)

    def step(self) -> dict:
        """One control step: the current state's policy acts, then the state is updated."""
        p, r, th = self.policy, self.robot, self.th
        raw = np.clip(p.act(self.observe()), -p.clip, p.clip)
        self.action = self.action + p.filter * (raw - self.action)
        cmd = self.command if self.state == "walk" else np.zeros(3)
        self.sim.step((p.base(self.phase, cmd) + p.scale * self.action)[None])
        dt = r.dt
        self.time += dt
        self.phase = (self.phase + 2 * np.pi * p.clock_hz * dt) % (2 * np.pi)
        self.ref_t += dt

        m = self.measure()
        h = m["h"]
        sitting_like = self.state in ("sitting_down", "sitting", "standing_up")
        down = m["up"] < th.fallen_up or (m["height"] < th.fallen_height * h and not sitting_like)
        self.down_for = self.down_for + dt if down else 0.0
        standing = (m["up"] > th.standing_up and m["height"] > th.standing_height * h and m["feet_down"]
                    and m["speed"] < th.still_speed * h)
        if self.state != "getup" and self.down_for >= th.fallen_for and not (sitting_like and m["up"] >= th.fallen_up):
            self._enter("getup")
        elif self.state in ("getup", "standing_up"):
            self.timer = self.timer + dt if standing else 0.0
            if self.timer >= th.settle_for:
                self._enter("stand")
        elif self.state == "sitting_down":
            seated = (abs(m["height"] - self.sit_height) < th.sit_height * h and m["sit_err"] < th.sit_pose
                      and m["speed"] < th.still_speed * h)
            self.timer = self.timer + dt if seated else 0.0
            if self.timer >= th.settle_for:
                self._enter("sitting")
        return {"state": self.state, **m, "time": self.time}

    def close(self) -> None:
        self.sim.close()


def run_scenario(robot: Robot, policies: dict[str, OnnxSkill], seed: int = 0) -> dict:
    """Mico's skills_demo scenario: stand, walk, turn, a small push, sit, stay seated, stand up, walk again, a big
    push and get up. Returns which steps worked and the state log. Speeds scale with the robot's height (Mico's
    0.15 m/s and 0.25 / 1.5 m/s pushes at 0.19 m)."""
    ctl = SkillController(robot, policies, seed=seed)
    k = robot.home_height / 0.19
    rng = np.random.default_rng(seed)
    checks: dict[str, bool | float | None] = {}

    def run(seconds: float, until=None) -> bool:
        for _ in range(int(seconds / robot.dt)):
            ctl.step()
            if until is not None and until():
                return True
        return until is None

    def stays_up(seconds: float) -> bool:
        return not run(seconds, until=lambda: ctl.state == "getup")

    run(2.0)
    ctl.set_command([0.15 * k, 0.0, 0.0])
    checks["walk 4 s"] = stays_up(4.0)
    ctl.set_command([0.1 * k, 0.0, 0.4])
    checks["turn 3 s"] = stays_up(3.0)
    angle = rng.uniform(0, 2 * np.pi)
    ctl.push(0.25 * k * np.array([np.cos(angle), np.sin(angle)]))
    checks["small push absorbed"] = stays_up(2.0)
    ctl.set_command([0.0, 0.0, 0.0])
    run(1.0)
    ctl.sit()
    checks["sits down"] = run(6.0, until=lambda: ctl.state == "sitting")
    checks["stays seated 3 s"] = (not run(3.0, until=lambda: ctl.state == "getup")) if checks["sits down"] else None
    ctl.stand()
    checks["stands up"] = run(8.0, until=lambda: ctl.state == "stand")
    ctl.push(1.5 * k * np.array([np.cos(angle), np.sin(angle)]))
    checks["big push knocks it down"] = run(2.0, until=lambda: ctl.state == "getup")
    if checks["big push knocks it down"]:
        t0 = ctl.time
        checks["gets up"] = run(10.0, until=lambda: ctl.state == "stand")
        checks["get-up time (s)"] = round(ctl.time - t0, 1) if checks["gets up"] else None
    ctl.close()
    return {"seed": seed, "checks": checks, "log": ctl.log}
