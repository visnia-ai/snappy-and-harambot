"""On-demand hardware snapshots from a robot's configured SSH probe."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

CACHE_SECONDS = 2
# The Pi's SSH address is the person's, not the robot's (it changes with the network: a phone's hotspot, home): kept in
# ~/.config/robotics/hardware.toml, a table per robot id, `ssh = "user@host"`; it overrides robot.toml's [hardware_status]
PERSONAL = Path.home() / ".config" / "robotics" / "hardware.toml"


def personal(rid: str, path: Path | None = None) -> dict:
    """This person's settings for robot `rid` (its table in PERSONAL), {} if none."""
    import tomllib
    try:
        return dict(tomllib.loads((path or PERSONAL).read_text()).get(rid, {}))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def no_address(rid: str) -> dict:
    """The snapshot shown when no SSH address is set for the robot."""
    why = (f"No address for this robot's Pi: put it in {PERSONAL} as [{rid}] ssh = \"user@host\" "
           "(the Pi's user and its name or IP on your network).")
    off = {"state": "unavailable"}
    return {"pi": {"state": "unavailable", "detail": why}, "adapter": off, "imu": off, "camera": off, "servos": {},
            "checked_at": datetime.now(timezone.utc).isoformat(), "last_seen_at": None}


SHUTDOWN_DELAY = 3
SHUTDOWN_COMMAND = (
    "sudo -n /usr/bin/systemd-run --quiet --unit=robot-studio-shutdown "
    f"--on-active={SHUTDOWN_DELAY}s --timer-property=AccuracySec=100ms /usr/sbin/shutdown -h now "
    "|| /usr/bin/systemctl is-active --quiet robot-studio-shutdown.timer"
)


def remote_command(python: str | None) -> str:
    command = "exec python3 -B -"
    if python:
        executable = '"$HOME"/' + shlex.quote(python)
        command = f"if [ -x {executable} ]; then exec {executable} -B -; fi; {command}"
    return f"exec timeout 7s sh -c {shlex.quote(command)}"


def ssh_args(target: str, command: str, *options: str) -> list[str]:
    return ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=3", "-oStrictHostKeyChecking=yes",
            *options, "--", target, command]


class HardwareMonitor:
    def __init__(self, target: str, probe: Path, python: str | None):
        self.target = target
        self.probe = probe
        self.command = remote_command(python)
        self._lock = threading.Lock()
        self._cached: dict | None = None
        self._expires = 0.0
        self._last_seen: str | None = None

    def read(self, *, preparing=False) -> dict:
        """Share one probe across tabs and discard readings after a failed probe."""
        with self._lock:
            if self._cached is not None and (preparing or time.monotonic() < self._expires):
                return self._cached
            data = self._sample()
            checked_at = datetime.now(timezone.utc).isoformat()
            if data["pi"].get("state") == "online":
                self._last_seen = checked_at
            self._cached = {**data, "checked_at": checked_at, "last_seen_at": self._last_seen}
            self._expires = time.monotonic() + CACHE_SECONDS
            return self._cached

    def shutdown(self) -> None:
        """Schedule a clean halt after SSH has time to return the timer's acknowledgement."""
        with self._lock:
            self._ssh(SHUTDOWN_COMMAND, timeout=8).check_returncode()
            self._expires = 0

    def during_motion(self) -> dict:
        """The control loop owns the UART and IMU. Avoid starting a competing probe."""
        with self._lock:
            cached = self._cached or {}
            busy = {"state": "busy", "detail": "Studio motion control is using the sensors."}
            return {
                "checked_at": cached.get("checked_at", datetime.now(timezone.utc).isoformat()),
                "last_seen_at": self._last_seen,
                "pi": cached.get("pi", {"state": "unverified"}),
                "adapter": busy,
                "imu": busy,
                "camera": cached.get("camera", {"state": "unavailable"}),
                "motion": cached.get("motion", {"policies": []}),
                "servos": {},
            }

    def _ssh(self, command: str, *, timeout: int, data: bytes = b"") -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ssh_args(self.target, command),
            input=data,
            capture_output=True,
            timeout=timeout,
            env={**os.environ, "LC_ALL": "C"},
        )

    def _sample(self) -> dict:
        data = {
            "pi": {"state": "disconnected", "detail": f"Studio could not reach {self.target.rsplit('@', 1)[-1]} over SSH."},
            "adapter": {"state": "unavailable"},
            "imu": {"state": "unavailable"},
            "camera": {"state": "unavailable"},
            "motion": {"policies": []},
            "servos": {},
        }
        try:
            result = self._ssh(self.command, timeout=11, data=self.probe.read_bytes())
            output, error = result.stdout, result.stderr
            if result.returncode != 0 and result.returncode != 255:
                data["pi"] = {"state": "unavailable", "detail": "The Pi did not return a diagnostics response."}
        except subprocess.TimeoutExpired as e:
            output, error = e.stdout or b"", e.stderr or b""
        except OSError:
            data["pi"] = {"state": "unavailable", "detail": "Studio could not start the SSH diagnostics probe."}
            return data

        if b"host key verification failed" in error.lower():
            data["pi"] = {"state": "unavailable", "detail": "The Pi’s SSH host key could not be verified."}
        elif b"permission denied" in error.lower() and not output:
            data["pi"] = {"state": "unavailable", "detail": "The Pi rejected Studio’s SSH authentication."}

        # The Pi reports each device separately, so slow or broken sensors cannot hide a reachable Pi.
        for line in output.splitlines():
            try:
                reading = json.loads(line)
            except ValueError:
                continue
            if isinstance(reading, dict):
                data.update((key, value) for key, value in reading.items() if key in data and isinstance(value, dict))
        return data


@lru_cache(maxsize=8)
def monitor(target: str, probe: Path, python: str | None) -> HardwareMonitor:
    return HardwareMonitor(target, probe, python)
