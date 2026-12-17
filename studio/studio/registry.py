"""Every robot in one studio process: the registry the server routes /api/r/<robot>/... through.

The registry is built from the repository's robot.toml files (studio.robot.discover_robots). A robot's adapter is
loaded the first time something asks for it (Mico's model and policies are heavy), with its model, runs, trainer,
policies and model watch (a RobotContext). Its Checks and Build views need no adapter: they read the robot.toml and
the design folder only.
"""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from studio.build_view import BuildStore
from studio.checks_view import ChecksStore
from studio.model_info import ModelInfo
from studio.model_watch import ModelWatch
from studio.policy import PolicyStore
from studio.robot import REPO, Robot, discover_robots, load_adapter
from studio.runs import RunStore

RETRY_S = 5.0  # a robot whose adapter failed to load is tried again after this long


class RobotContext:
    """One loaded robot: its adapter and everything the studio keeps for it."""

    def __init__(self, entry: dict, robot: Robot):
        self.entry, self.robot = entry, robot
        self.id = entry["id"]
        self.model = ModelInfo(robot)
        self.runs = RunStore(robot)
        self.trainer = self.runs.trainer
        self.policies = PolicyStore(self.runs)
        self.watch = ModelWatch(robot, self.model)

    def manifest(self) -> dict:
        return {**self.robot.manifest(), "id": self.id}


class UnknownRobot(LookupError):
    pass


class RobotUnavailable(RuntimeError):
    """The robot is registered but its adapter could not be loaded (e.g. its model is not built yet)."""


class Registry:
    def __init__(self, root: Path = REPO, initial: str | None = None, extra: list[dict] | None = None):
        """`initial`: the robot the web app opens first (a robot id, or a module:Class adapter spec, which is then
        registered under that spec). `extra` entries are registered besides the discovered ones (tests)."""
        self.root = root
        self.initial_spec = initial
        self.extra = list(extra or [])
        self._entries: dict[str, dict] = {}
        self._scanned = 0.0
        self._contexts: dict[str, RobotContext] = {}
        self._errors: dict[str, tuple[float, str]] = {}
        self._checks: dict[str, ChecksStore] = {}
        self._builds: dict[str, BuildStore] = {}
        self._lock = threading.Lock()
        self._load_locks: dict[str, threading.Lock] = {}
        self.refresh()

    # ------------------------------------------------------------------------------------------ entries
    def refresh(self) -> list[dict]:
        found = {e["id"]: e for e in discover_robots(self.root)}
        for e in self.extra:
            found[e["id"]] = e
        spec = self.initial_spec
        if spec and ":" in spec and spec not in found:  # an adapter named by module:Class, not by a robot.toml
            found[spec] = {"id": spec, "name": spec.rpartition(":")[2], "project": ".", "port": None, "spec": spec,
                           "adapter": spec, "toml": None, "design": None, "parts": None, "checks": None, "build": {},
                           "gym": None, "frame": {}}
        with self._lock:
            self._entries = found
            self._scanned = time.time()
        return self.entries()

    def entries(self) -> list[dict]:
        if time.time() - self._scanned > 10.0:  # robots added or renamed while the studio runs
            self.refresh()
        return sorted(self._entries.values(), key=lambda e: e["name"].lower())

    def entry(self, rid: str) -> dict:
        e = self._entries.get(rid)
        if e is None:
            self.refresh()
            e = self._entries.get(rid)
        if e is None:
            raise UnknownRobot(f"no robot {rid!r}")
        return e

    @property
    def initial(self) -> str | None:
        """The robot the web app opens when the URL names none."""
        spec = self.initial_spec
        if spec and spec in self._entries:
            return spec
        entries = self.entries()
        trains = [e for e in entries if e.get("adapter") != "design"]  # a robot with training before a bare design
        return (trains or entries)[0]["id"] if entries else None

    # ------------------------------------------------------------------------------------------ robots
    def loaded(self, rid: str) -> bool:
        return rid in self._contexts

    def error(self, rid: str) -> str | None:
        e = self._errors.get(rid)
        return e[1] if e else None

    def get(self, rid: str) -> RobotContext:
        """The robot's context, loading its adapter the first time (blocking: call it from a worker thread)."""
        ctx = self._contexts.get(rid)
        if ctx is not None:
            return ctx
        entry = self.entry(rid)
        with self._lock:
            lock = self._load_locks.setdefault(rid, threading.Lock())
        with lock:
            ctx = self._contexts.get(rid)
            if ctx is not None:
                return ctx
            failed = self._errors.get(rid)
            if failed and time.time() - failed[0] < RETRY_S:
                raise RobotUnavailable(failed[1])
            try:
                toml = self.root / entry["toml"] if entry.get("toml") else None
                robot = load_adapter(entry["spec"] if toml is None else entry["id"], toml)
                ctx = RobotContext(entry, robot)
            except Exception as e:  # noqa: BLE001  reported to the browser; the other robots keep working
                msg = f"{entry['name']} could not be loaded: {type(e).__name__}: {e}"
                self._errors[rid] = (time.time(), msg + "\n" + traceback.format_exc(limit=6))
                raise RobotUnavailable(msg) from e
            self._errors.pop(rid, None)
            self._contexts[rid] = ctx
            return ctx

    def contexts(self) -> list[RobotContext]:
        return list(self._contexts.values())

    def check_stores(self) -> list[ChecksStore]:
        return list(self._checks.values())

    def checks(self, rid: str) -> ChecksStore:
        entry = self.entry(rid)
        with self._lock:
            if rid not in self._checks:
                self._checks[rid] = ChecksStore(entry, self.root)
            return self._checks[rid]

    def build(self, rid: str) -> BuildStore:
        entry = self.entry(rid)
        with self._lock:
            if rid not in self._builds:
                self._builds[rid] = BuildStore(entry, self.root)
            return self._builds[rid]
