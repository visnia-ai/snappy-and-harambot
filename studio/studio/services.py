"""Background programs a robot declares in its robot.toml, started with Robot Studio and stopped with it.

    [[studio.services]]
    name = "AI bridge"         # for the log
    run = "ios/ai_bridge.py"   # relative to the robot.toml's folder; run with Studio's own Python, in that folder
    args = []                  # optional
    port = 8771                # optional: left alone if something already listens there (started by hand, or by
                               # another Studio)
    info = ["--studio-info"]   # optional: the program run with these prints its panel for the Hardware tab as JSON:
                               # {title, lines: [str], qr: {modules: ["0101…"], caption}, copy: {label, text},
                               #  actions: [{id, label, args}]}; an action runs the program with its args

Only `python -m studio` starts them (it sets $STUDIO_SERVICES; --no-services turns them off), so tests and other
imports of studio.server never do. They inherit Studio's environment and terminal, and are stopped when Studio quits.
A panel may hold a secret (a pairing code), so Studio shows it only to a page opened on this machine.
"""

from __future__ import annotations

import json
import logging
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger("uvicorn.error")
ENV_VAR = "STUDIO_SERVICES"
INFO_TTL = 4.0      # s a panel is reused, so polling pages don't each start the program
INFO_TIMEOUT = 150  # s; the first QR code compiles a Swift script


def parse(here: Path, declared) -> list[dict]:
    """[[studio.services]] of the robot.toml in `here`, with paths resolved; entries without `run` are dropped."""
    out = []
    for s in declared if isinstance(declared, list) else []:
        if not isinstance(s, dict) or not s.get("run"):
            continue
        run = (here / s["run"]).resolve()
        out.append({"name": s.get("name") or run.stem, "run": str(run), "args": [str(a) for a in s.get("args", [])],
                    "cwd": str((here / s.get("cwd", ".")).resolve()),
                    "port": int(s["port"]) if s.get("port") else None,
                    "info": [str(a) for a in s.get("info", [])] or None})
    return out


_panels: dict[str, tuple[float, dict]] = {}


def panel(service: dict, python: str = sys.executable) -> dict:
    """The service's panel (its `info` command's JSON), reused for INFO_TTL; {"error": …} when it fails."""
    key = json.dumps([service["run"], service["info"]])
    cached = _panels.get(key)
    if cached and time.monotonic() - cached[0] < INFO_TTL:
        return cached[1]
    try:
        out = subprocess.run([python, service["run"], *service["info"]], cwd=service["cwd"], capture_output=True,
                             text=True, timeout=INFO_TIMEOUT, stdin=subprocess.DEVNULL)
        if out.returncode != 0:
            raise RuntimeError((out.stderr.strip().splitlines() or [f"exit {out.returncode}"])[-1][:300])
        result = json.loads(out.stdout)
        if not isinstance(result, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
        result = {"error": f"{service['name']}: {e}"}
    _panels[key] = (time.monotonic(), result)
    return result


def run_action(service: dict, action_id: str, python: str = sys.executable, wait: float = 4.0) -> dict:
    """Start the panel action `action_id` (detached) and return what it printed in its first `wait` seconds, e.g. a
    sign-in link. Raises KeyError for an action the panel doesn't offer now."""
    _panels.clear()
    action = next((a for a in panel(service, python).get("actions", []) if a.get("id") == action_id), None)
    if action is None:
        raise KeyError(action_id)
    proc = subprocess.Popen([python, service["run"], *[str(a) for a in action.get("args", [])]], cwd=service["cwd"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []

    def drain():  # keeps reading after we return, so a chatty action never blocks on a full pipe
        for line in proc.stdout:
            lines.append(line.rstrip())
        proc.wait()
        _panels.clear()

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    reader.join(wait)
    _panels.clear()
    return {"running": proc.poll() is None, "exit": proc.poll(), "output": "\n".join(lines)[-2000:]}


def listening(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


class Services:
    def __init__(self, python: str = sys.executable):
        self.python = python
        self.running: list[tuple[str, subprocess.Popen]] = []

    def start(self, entries: list[dict]) -> None:
        for entry in entries:
            for s in entry.get("services") or []:
                label = f"{entry['name']}: {s['name']}"
                if s["port"] and listening(s["port"]):
                    log.info("%s already listens on port %d; not started again", label, s["port"])
                    continue
                if not Path(s["run"]).is_file():
                    log.warning("%s: %s not found", label, s["run"])
                    continue
                try:
                    proc = subprocess.Popen([self.python, s["run"], *s["args"]], cwd=s["cwd"],
                                            stdin=subprocess.DEVNULL)
                except OSError as e:
                    log.warning("%s could not start: %s", label, e)
                    continue
                log.info("%s started (pid %d)", label, proc.pid)
                self.running.append((label, proc))

    def stop(self, timeout: float = 3.0) -> None:
        for _, proc in self.running:
            if proc.poll() is None:
                proc.terminate()
        for label, proc in self.running:
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                log.warning("%s did not stop; killed", label)
                proc.kill()
                proc.wait()
        self.running.clear()
