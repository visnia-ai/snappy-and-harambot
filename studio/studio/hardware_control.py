"""Relay one local Studio session to the Pi's guarded motion process."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import sys
from contextlib import suppress
from pathlib import Path
from threading import Lock
from time import monotonic

from anyio import CancelScope
from fastapi import WebSocket, WebSocketDisconnect

from studio.hardware_status import SHUTDOWN_DELAY, ssh_args

OWNERS = {}
PREPARERS = {}
SHUTDOWN_PENDING = {}
DIRECTIONS = ("forward", "backward", "left", "right")


def ownership(target: str):
    return OWNERS.setdefault(target, Lock())


def preparation(target: str):
    return PREPARERS.setdefault(target, Lock())


def shutdown_requested(target: str):
    SHUTDOWN_PENDING[target] = monotonic() + SHUTDOWN_DELAY + 2


def shutting_down(target: str):
    return SHUTDOWN_PENDING.get(target, 0) > monotonic()


def config_command(config: dict, *, prepare=False) -> str | None:
    directory, python = config.get("controls"), config.get("python")
    if not directory or not python:
        return None
    # Import an explicit entry point so an older Pi runtime cannot treat preparation as a motion command.
    entry = (["-c", "from harambot_runtime.studio_control import prepare_hold; raise SystemExit(prepare_hold())"]
             if prepare else ["-m", "harambot_runtime.studio_control"])
    bundle = config.get("bundle")  # the policy bundle the session runs, relative to the controls folder
    if bundle is not None and not re.fullmatch(r"[A-Za-z0-9_./-]{1,80}", bundle):
        return None
    env = f"HARAMBOT_BUNDLE={shlex.quote(bundle)} " if bundle else ""
    return (f'cd -- "$HOME"/{shlex.quote(directory)} && '
            f'{env}exec "$HOME"/{shlex.quote(python)} -u {shlex.join(entry)}')


def input_message(raw: str) -> dict:
    if len(raw) > 256:
        raise ValueError("Studio motion command is too long.")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected a Studio motion command.")
    kind = data.get("type")
    if kind == "heartbeat":
        direction = data.get("direction")
        speed = data.get("speed")
        if direction is None or direction in DIRECTIONS:
            if speed is None:
                return {"type": kind, "direction": direction}
            if not isinstance(speed, bool) and isinstance(speed, (int, float)) and 0.02 <= speed <= 0.25:
                return {"type": kind, "direction": direction, "speed": round(float(speed), 3)}
    elif kind == "policy":
        policy = data.get("policy")
        if isinstance(policy, str) and re.fullmatch(r"[a-z_]{1,40}", policy):
            return {"type": kind, "policy": policy}
    elif kind in ("arm", "prepare", "hold", "stop"):
        return {"type": kind}
    raise ValueError("Unknown Studio motion command.")


async def _write(writer: asyncio.StreamWriter, data: dict):
    writer.write(json.dumps(data).encode() + b"\n")
    await asyncio.wait_for(writer.drain(), timeout=0.6)


KEEPALIVE = 0.15  # s between heartbeats to the Pi, whose watchdog cuts torque after 1.2 s of silence
WALK_FRESH = 0.45  # s a browser heartbeat keeps its walk direction alive


class Contact:
    """The browser's newest heartbeat. The server, not the page, keeps the Pi session alive (2026-12-04, the
    user): a hidden tab's timers slow to one a second or less, and the robot must hold its pose meanwhile.
    A walk direction is passed on only while the page's own heartbeats are fresh, so walking stops when the
    page is hidden; the session ends when the browser's connection closes."""

    def __init__(self):
        self.direction = self.speed = None
        self.seen = 0.0
        self.stopping = False

    def heard(self, data: dict):
        self.direction, self.speed, self.seen = data.get("direction"), data.get("speed"), monotonic()

    def message(self) -> dict:
        fresh = monotonic() - self.seen <= WALK_FRESH
        data = {"type": "heartbeat", "direction": self.direction if fresh else None}
        if self.speed is not None:
            data["speed"] = self.speed
        return data


async def _keepalive(writer: asyncio.StreamWriter, contact: Contact):
    with suppress(OSError):  # the Pi process ended: its last event says why
        while not contact.stopping:
            await _write(writer, contact.message())
            await asyncio.sleep(KEEPALIVE)
    await asyncio.Event().wait()  # never the task that ends the session: the Pi's "ended" does


async def _browser_input(ws: WebSocket, writer: asyncio.StreamWriter, start_hold=None, contact: Contact | None = None):
    stopping = False
    while True:
        data = input_message(await ws.receive_text())
        if stopping:
            continue
        if contact is not None:
            if data["type"] == "heartbeat":
                contact.heard(data)
                data = contact.message()  # at once, so an arrow press or release is not delayed
            elif data["type"] == "stop":
                contact.stopping = True
        if data["type"] == "hold" and start_hold is not None:
            start_hold()
            start_hold = None
        elif data["type"] in ("arm", "prepare", "hold"):
            raise ValueError("The motion session is already open.")
        await _write(writer, data)
        stopping = data["type"] == "stop"


async def _plan_pose(planner: Path, request: dict):
    process = await asyncio.create_subprocess_exec(
        sys.executable, str(planner), "--plan-stdin",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(json.dumps(request).encode()), timeout=12)
        if process.returncode != 0:
            lines = stderr.decode(errors="replace").strip().splitlines()
            message = lines[-1] if lines else "Could not check the route to the default pose."
            return {"type": "pose_plan", "error": message[:300]}
        return {"type": "pose_plan", "path": json.loads(stdout)["path"]}
    except (OSError, TimeoutError, ValueError, KeyError):
        return {"type": "pose_plan", "error": "Could not check the route to the default pose."}
    finally:
        if process.returncode is None:
            with CancelScope(shield=True):
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()


async def _pi_output(ws: WebSocket, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, planner: Path | None):
    timeout = 20
    while line := await asyncio.wait_for(reader.readline(), timeout=timeout):
        data = json.loads(line)
        kind = data["type"]
        if kind == "plan_request":
            if planner is None:
                raise ValueError("Default pose planning is unavailable for this robot.")
            await ws.send_json({"type": "planning"})
            await _write(writer, await _plan_pose(planner, data))
            continue
        if kind in ("prepared", "ready") or (kind == "ramping" and "seconds" in data):
            timeout = 4
        if kind != "pulse":
            await ws.send_json(data)
        if kind == "ended":
            return
    raise OSError("The Pi motion runtime disconnected. Check that the matching runtime is installed.")


async def run_control(ws: WebSocket, target: str, command: str, planner: Path | None = None, *,
                      prepare_command: str | None = None):
    """The Pi also has its own watchdog, in case SSH or this server disappears."""
    process = None
    tasks = set()
    motion, prepare = ownership(target), preparation(target)
    reserved = powered = False

    def start_hold():
        nonlocal powered
        if shutting_down(target) or not motion.acquire(blocking=False):
            raise ValueError("Another operation is using the motion controls.")
        powered = True
        if shutting_down(target):
            raise ValueError("The Pi has a shutdown pending.")

    try:
        if motion.locked() or prepare.locked():
            raise ValueError("Another Studio session owns the motion controls.")
        if shutting_down(target):
            raise ValueError("The Pi has a shutdown pending.")
        mode = input_message(await asyncio.wait_for(ws.receive_text(), 5))["type"]
        if mode not in ("arm", "prepare", "hold"):
            raise ValueError("Enable motion control before sending commands.")
        if mode != "arm":
            if planner is None:
                raise ValueError("Default pose planning is unavailable for this robot.")
            if mode == "prepare":
                if prepare_command is None:
                    raise ValueError("Default pose preparation is unavailable for this robot.")
                command = prepare_command
            else:
                command += " --hold"
        if mode == "prepare":
            if motion.locked() or not prepare.acquire(blocking=False):
                raise ValueError("Another Studio session owns the motion controls.")
            reserved = True
        else:
            if prepare.locked():
                raise ValueError("Another Studio session is preparing the default pose.")
            start_hold()
        await ws.send_json({"type": "starting"})
        process = await asyncio.create_subprocess_exec(
            *ssh_args(target, command, "-oServerAliveInterval=2", "-oServerAliveCountMax=2"),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        contact = Contact()
        tasks = {
            asyncio.create_task(_browser_input(ws, process.stdin, start_hold if reserved else None, contact)),
            asyncio.create_task(_keepalive(process.stdin, contact)),
            asyncio.create_task(_pi_output(ws, process.stdout, process.stdin, planner)),
        }
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
        pass
    except (OSError, ValueError, TimeoutError) as error:
        detail = "The Pi motion runtime timed out." if isinstance(error, TimeoutError) else str(error)
        try:
            await ws.send_json({"type": "ended", "message": detail,
                                "torque_off": not motion.locked() and (process is None or reserved)})
        except (WebSocketDisconnect, RuntimeError):
            pass
    finally:
        try:
            if process is not None:
                process.stdin.close()
            for task in tasks:
                task.cancel()
            with CancelScope(shield=True):
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if process is not None:
                    try:
                        await asyncio.wait_for(process.wait(), 4)
                    except TimeoutError:
                        with suppress(ProcessLookupError):
                            process.kill()
                        await process.wait()
        finally:
            if powered:
                motion.release()
            if reserved:
                prepare.release()
