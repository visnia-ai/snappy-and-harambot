"""One robot stepped in real time by the browser's websocket loop (Policies › Live drive).

The base session runs one policy on one env from the robot adapter, follows the command sliders and gives pushes.
A robot with more to drive (postures, a skill controller) subclasses it, handles its own messages in `handle` and
adds fields to `frame`; Robot.live_session() returns the subclass.
"""

from __future__ import annotations

import time

import numpy as np


class LiveSession:
    def __init__(self, robot, store):
        """`store` is the robot's studio.policy.PolicyStore: load(run, file) -> policy (.act(obs)), task(run), runs(),
        best(run)."""
        self.robot, self.store = robot, store
        self.task = robot.tasks[0].id
        self.command = np.zeros(len(robot.command.labels)) if robot.command else None
        self.policy = None
        self.policy_label: str | None = None
        self.env = self.make_live_env()
        self.obs, _ = self.env.reset(seed=0)
        self.steps = 0
        self.fell_at: float | None = None

    @property
    def dt(self) -> float:
        return self.robot.control_dt

    def make_live_env(self):
        return self.robot.make_env(self.task, 1e9, False, self.command)

    def set_policy(self, run: str, file: str) -> None:
        self.policy = self.store.load(run, file)
        self.policy_label = f"{run}/{file}"
        task = self.store.task(run)
        if task != self.task:
            self.task = task
            self.env = self.make_live_env()

    def handle(self, msg: dict) -> bool:
        """A message from the browser other than policy/reset/pause; False if this session doesn't know it."""
        kind = msg.get("type")
        if kind == "command":
            self.set_command(msg["command"])
        elif kind == "push":
            self.push(float(msg.get("strength", 0.25)))
        else:
            return False
        return True

    def set_command(self, cmd) -> None:
        self.command = np.asarray(cmd, dtype=float)
        self.robot.set_command(self.env, self.command)

    def push(self, strength: float = 0.25) -> None:
        self.robot.push(self.env, strength)

    def reset(self) -> None:
        self.obs, _ = self.env.reset()
        if self.command is not None:
            self.set_command(self.command)
        self.steps = 0
        self.fell_at = None

    def act(self):
        if self.policy is None:
            return np.zeros(self.env.action_space.shape)
        return self.policy.act(self.obs)

    def step(self) -> dict:
        if self.fell_at is not None:
            if time.time() - self.fell_at > 1.0:
                self.reset()
        else:
            self.obs, _, terminated, _, _ = self.env.step(self.act())
            self.steps += 1
            if terminated:
                self.fell_at = time.time()
        return self.frame()

    def frame(self) -> dict:
        return {
            "qpos": self.robot.qpos(self.env).tolist(),
            "command": self.command.tolist() if self.command is not None else None,
            "time": self.steps * self.dt,
            "fallen": self.fell_at is not None,
            "policy": self.policy_label,
            "task": self.task,
            **self.robot.frame_info(self.env),
        }
