"""The Hardware tab's camera feed: the Pi's camera as MJPEG over SSH, shared by every page that watches it.

robot.toml, under [hardware_status]:

    camera = { rotation = 180 }      # also width (640), height (480), fps (15), quality (70); `camera = true` for all defaults

The Pi runs rpicam-vid only while a page watches. Studio writes a line to it every second and the Pi stops the
camera when the lines stop, so a closed laptop or a lost network does not leave the camera running.
"""

from __future__ import annotations

import asyncio
import shlex
from contextlib import suppress

from anyio import CancelScope
from fastapi import WebSocket, WebSocketDisconnect

from studio.hardware_status import ssh_args

SOI, EOI = b"\xff\xd8", b"\xff\xd9"   # a JPEG's first and last two bytes
RANGES = {"width": (160, 1920, 640), "height": (120, 1080, 480), "fps": (1, 30, 15), "quality": (10, 95, 70)}
HEARTBEAT = 1.0      # s between Studio's lines to the Pi
WATCHDOG = 5         # s without one before the Pi stops the camera
FIRST_FRAME = 12     # s the camera may take to send its first picture
STALL = 5            # s without a picture after that
MAX_FRAME = 4 << 20  # bytes: more than this without a whole JPEG is not a camera stream
ENDED = "The camera stream ended."

FEEDS: dict[tuple[str, str], "CameraFeed"] = {}


def stream_command(config) -> str | None:
    """The Pi's command for [hardware_status] camera, or None without one or with a setting out of range."""
    if config is True:
        config = {}
    if not isinstance(config, dict) or set(config) - {*RANGES, "rotation"}:
        return None
    rotation = config.get("rotation", 0)
    if rotation not in (0, 180) or isinstance(rotation, bool):  # all rpicam-vid turns the picture by
        return None
    values = {}
    for name, (low, high, default) in RANGES.items():
        value = config.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            return None
        values[name] = str(value)
    video = shlex.join([
        "rpicam-vid", "--nopreview", "--timeout", "0", "--codec", "mjpeg", "--width", values["width"],
        "--height", values["height"], "--framerate", values["fps"], "--quality", values["quality"],
        "--rotation", str(rotation), "--flush", "--output", "-",
    ])
    # The camera's input is /dev/null (a background job), so the lines Studio sends reach only `read`.
    script = (f"nice -n 10 {video} & camera=$!; "
              f"while kill -0 $camera 2>/dev/null && read -r -t {WATCHDOG} _; do :; done; "
              "kill $camera 2>/dev/null; wait $camera")
    return f"exec bash -c {shlex.quote(script)}"


def take_frames(buffer: bytearray) -> list[bytes]:
    """Remove and return the whole JPEGs at the front of an MJPEG byte stream; a partial one stays."""
    frames = []
    while True:
        start = buffer.find(SOI)
        if start < 0:
            del buffer[:-1]  # the last byte may be the first half of a marker
            return frames
        end = buffer.find(EOI, start + 2)
        if end < 0:
            del buffer[:start]
            return frames
        frames.append(bytes(buffer[start:end + 2]))
        del buffer[:end + 2]


def failure(stderr: bytes, returncode: int | None, target: str) -> str:
    """Why a stream that stopped by itself did, from what the Pi (or ssh) printed."""
    text = stderr.decode(errors="replace").lower()
    if "no cameras available" in text:
        return "No camera was detected on the Pi."
    if "failed to acquire camera" in text or "resource busy" in text or "in use by another process" in text:
        return "Another process on the Pi is using the camera."
    if "rpicam-vid: command not found" in text or "rpicam-vid: not found" in text:
        return "rpicam-vid is missing on the Pi."
    if returncode == 255:
        return f"Studio could not reach {target.rsplit('@', 1)[-1]} over SSH."
    return ENDED


async def _heartbeat(stdin: asyncio.StreamWriter):
    with suppress(OSError):  # the stream ended: its reader says why
        while True:
            stdin.write(b"\n")
            await stdin.drain()
            await asyncio.sleep(HEARTBEAT)


async def _tail(reader: asyncio.StreamReader, size: int = 4096) -> bytes:
    tail = b""
    while chunk := await reader.read(size):
        tail = (tail + chunk)[-size:]
    return tail


class CameraFeed:
    """Runs the Pi's camera while at least one page watches, and hands each page the newest picture."""

    def __init__(self, target: str, command: str):
        self.target, self.command = target, command
        self._viewers = 0
        self._stream: asyncio.Task | None = None  # the run pages are watching
        self._camera = asyncio.Lock()             # held until the Pi has let go of the camera
        self._latest: bytes | str = ENDED         # a JPEG, or why the stream ended
        self._count = 0
        self._fresh = asyncio.Event()

    @property
    def running(self) -> bool:
        """Whether a stream still holds the Pi's camera (for a moment after the last page has left, too)."""
        return self._camera.locked()

    def _publish(self, latest: bytes | str):
        self._latest = latest
        self._count += 1
        fresh, self._fresh = self._fresh, asyncio.Event()
        fresh.set()

    async def watch(self, send) -> str:
        """Pass each new picture to `send` (a slow page skips some) until the stream ends; returns why it did."""
        self._viewers += 1
        try:
            if self._stream is None:
                self._stream = asyncio.create_task(self._relay())
            seen = self._count
            while True:
                if self._count == seen:
                    await self._fresh.wait()
                seen, latest = self._count, self._latest
                if isinstance(latest, str):
                    return latest
                await send(latest)
        finally:
            self._viewers -= 1
            if not self._viewers and self._stream is not None:
                # A page that arrives from now on starts a new stream, which waits for this one's camera.
                stream, self._stream = self._stream, None
                stream.cancel()

    async def _relay(self):
        this = asyncio.current_task()
        reason = ENDED
        try:
            async with self._camera:
                reason = await self._read()
        except TimeoutError:
            reason = "The camera sent no picture in time."
        except (OSError, ValueError):
            reason = "Studio could not read the camera stream."
        finally:
            if self._stream is this:  # it stopped by itself: tell the pages still watching
                self._stream = None
                self._publish(reason)

    async def _read(self) -> str:
        process = await asyncio.create_subprocess_exec(
            *ssh_args(self.target, self.command, "-oServerAliveInterval=2", "-oServerAliveCountMax=2"),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        beat = asyncio.create_task(_heartbeat(process.stdin))
        printed = asyncio.create_task(_tail(process.stderr))
        try:
            buffer, patience = bytearray(), FIRST_FRAME
            while chunk := await asyncio.wait_for(process.stdout.read(1 << 16), patience):
                buffer += chunk
                for frame in take_frames(buffer):
                    self._publish(frame)
                    patience = STALL
                if len(buffer) > MAX_FRAME:
                    raise ValueError("not an MJPEG stream")
            with suppress(TimeoutError):
                async with asyncio.timeout(3):
                    return failure(await printed, await process.wait(), self.target)
            return ENDED
        finally:
            beat.cancel()
            process.stdin.close()  # the Pi stops the camera when its input closes
            try:
                with suppress(TimeoutError):
                    async with asyncio.timeout(3):
                        with suppress(OSError):
                            await process.stdin.wait_closed()
                        while await process.stdout.read(1 << 16):  # to their ends, so the pipes close here
                            pass
                        await asyncio.wait({printed})
                        await process.wait()
            finally:
                printed.cancel()
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()


def camera_feed(target: str, config) -> CameraFeed | None:
    command = stream_command(config)
    if command is None:
        return None
    feed = FEEDS.get((target, command))
    if feed is None:
        feed = FEEDS[target, command] = CameraFeed(target, command)
    return feed


async def show(ws: WebSocket, feed: CameraFeed):
    """One page's view: each picture as a binary JPEG message, then {type: ended, message} if the stream stops."""
    gone = asyncio.create_task(ws.receive())  # the page sends nothing: this ends when it leaves
    view = asyncio.create_task(feed.watch(ws.send_bytes))
    try:
        await asyncio.wait({gone, view}, return_when=asyncio.FIRST_COMPLETED)
        if view.done() and not gone.done():
            await ws.send_json({"type": "ended", "message": view.result()})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        gone.cancel()
        view.cancel()
        with CancelScope(shield=True):  # a cancellation arriving here would lose its origin in gather
            await asyncio.gather(gone, view, return_exceptions=True)
