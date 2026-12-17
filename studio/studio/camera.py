"""A live camera feed for a robot that has one (robot.toml [camera]), paced by the camera's own temperature.

Built for Agent Eyes, whose board (a XIAO ESP32-S3 on the wearer's face) heats with how continuously its radio sends:
continuous video at 5 fps reached 56 °C, a 720p still every 3 s about 45 °C (robots/agent-eyes/docs/software.md). So
the feed is a series of 720p stills (/capture?res=720p), never the glasses' /stream, and a `Pacer` sets the time
between them from the chip temperature in /status, read every few seconds: faster while cool, slower near the limit,
paused just under it until the chip has cooled. The firmware's own settings (camera standby, power save, transmit
power) are left as they are.

One loop per robot, shared by every page that watches it; it runs only while at least one does. robot.toml:

    [camera]
    url = "http://agent-eyes.local"      # answers /status (chip_temp_c) and /capture?res=720p
    settings = "software/glasses.json"   # optional: its `orient` (none|vflip|hflip|rot180|rot90|rot270)
    limit_c = 50                         # the chip never goes past this; the feed pauses 1 °C under it
    min_interval_s = 1.0                 # the fastest the feed goes
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

log = logging.getLogger("uvicorn.error")

STATUS_EVERY_S = 5.0     # how often the temperature is read
RETRY_S = 3.0            # after the camera did not answer
HISTORY = 720            # temperature points kept (an hour at one per 5 s)
ORIENTS = ("none", "vflip", "hflip", "rot180", "rot90", "rot270")


def camera_config(here: Path, cfg: dict | None) -> dict | None:
    """robot.toml's [camera] with its defaults, or None for a robot without one."""
    if not cfg or not cfg.get("url"):
        return None
    orient = cfg.get("orient")
    if orient is None and cfg.get("settings"):
        try:
            orient = json.loads((here / cfg["settings"]).read_text()).get("orient")
        except (OSError, ValueError):
            orient = None
    return {"url": str(cfg["url"]).rstrip("/"), "orient": orient if orient in ORIENTS else "none",
            "limit_c": float(cfg.get("limit_c", 50.0)), "min_interval_s": float(cfg.get("min_interval_s", 1.0))}


@dataclass
class Pacer:
    """The time between stills, from the chip temperature. `slow_c` and over: one rung slower per reading; under
    `fast_c`: one rung faster; at `stop_c` (1 °C under the limit) the feed pauses until the chip is at `resume_c`."""

    limit_c: float = 50.0
    min_interval_s: float = 1.0
    rung: int = 0
    cooling: bool = False
    rungs: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        self.rungs = tuple(sorted({max(self.min_interval_s, s) for s in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0)}))

    @property
    def stop_c(self) -> float:
        return self.limit_c - 1.0

    @property
    def slow_c(self) -> float:
        return self.limit_c - 3.0

    @property
    def fast_c(self) -> float:
        return self.limit_c - 6.0

    @property
    def resume_c(self) -> float:
        return self.limit_c - 5.0

    @property
    def interval_s(self) -> float:
        return self.rungs[self.rung]

    def update(self, temp_c: float | None) -> None:
        if temp_c is None:
            return
        last = len(self.rungs) - 1
        if temp_c >= self.stop_c:
            self.cooling, self.rung = True, last
        elif self.cooling:
            if temp_c <= self.resume_c:
                self.cooling = False
        elif temp_c >= self.slow_c:
            self.rung = min(self.rung + 1, last)
        elif temp_c < self.fast_c:
            self.rung = max(self.rung - 1, 0)


class Camera:
    """The loop that fetches stills and the temperature for every page watching this camera."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.pacer = Pacer(cfg["limit_c"], cfg["min_interval_s"])
        self.subscribers: set[asyncio.Queue] = set()
        self.history: deque[tuple[float, float]] = deque(maxlen=HISTORY)
        self.task: asyncio.Task | None = None
        self.state = "starting"          # live | cooling | offline | starting
        self.error: str | None = None
        self.status: dict = {}
        self.frames = 0
        self.frame_times: deque[float] = deque(maxlen=10)

    # ------------------------------------------------------------------ subscribers
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        self.subscribers.add(q)
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._run())
        q.put_nowait(json.dumps({"type": "history", "points": list(self.history), **self._summary()}))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.subscribers.discard(q)

    def _send(self, msg: str | bytes) -> None:
        for q in list(self.subscribers):
            if q.full():                  # a slow page: drop its oldest message, never hold the loop
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(msg)

    def _summary(self) -> dict:
        p, s = self.pacer, self.status
        ft = self.frame_times
        fps = (len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) > 1 and ft[-1] > ft[0] else 0.0
        return {"state": self.state, "error": self.error, "chip_c": s.get("chip_temp_c"), "limit_c": p.limit_c,
                "stop_c": p.stop_c, "slow_c": p.slow_c, "resume_c": p.resume_c, "interval_s": p.interval_s,
                "fps": round(fps, 2), "frames": self.frames, "battery_v": s.get("battery_v"),
                "rssi_dbm": s.get("rssi_dbm"), "orient": self.cfg["orient"], "url": self.cfg["url"]}

    # ------------------------------------------------------------------ the loop
    async def _resolve(self) -> str:
        """The URL with its host looked up once (IPv4): a .local name through the system's resolver can take
        seconds per request (it also asks for an IPv6 address the glasses do not have), longer than the timeout."""
        u = urlsplit(self.cfg["url"])
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(u.hostname, u.port or 80, family=socket.AF_INET)
        except OSError:
            return self.cfg["url"]
        netloc = infos[0][4][0] + (f":{u.port}" if u.port else "")
        return urlunsplit((u.scheme, netloc, u.path, "", ""))

    async def _run(self) -> None:
        url = await self._resolve()
        next_status = next_frame = 0.0
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=4.0)) as http:
            while self.subscribers:
                now = time.monotonic()
                try:
                    if now >= next_status:
                        r = await http.get(f"{url}/status")
                        r.raise_for_status()
                        self.status = r.json()
                        temp = self.status.get("chip_temp_c")
                        if temp is not None:
                            self.history.append((time.time(), float(temp)))
                        self.pacer.update(temp)
                        self.state, self.error = ("cooling" if self.pacer.cooling else "live"), None
                        self._send(json.dumps({"type": "status", "point": self.history[-1] if self.history else None,
                                               **self._summary()}))
                        next_status = time.monotonic() + STATUS_EVERY_S
                    if not self.pacer.cooling and time.monotonic() >= next_frame:
                        start = time.monotonic()
                        r = await http.get(f"{url}/capture", params={"res": "720p"})
                        r.raise_for_status()
                        self.frames += 1
                        self.frame_times.append(time.monotonic())
                        self._send(r.content)
                        next_frame = start + self.pacer.interval_s
                except (httpx.HTTPError, ValueError) as e:
                    self.state, self.error = "offline", f"{url}: {e.__class__.__name__}: {e}"
                    url = await self._resolve()   # the glasses may have a new address after rejoining Wi-Fi
                    self._send(json.dumps({"type": "status", "point": None, **self._summary()}))
                    next_status = next_frame = time.monotonic() + RETRY_S
                wake = next_status if self.pacer.cooling else min(next_status, next_frame)
                await asyncio.sleep(max(0.05, wake - time.monotonic()))
        self.state = "starting"
