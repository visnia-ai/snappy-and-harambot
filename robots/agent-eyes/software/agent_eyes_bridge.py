"""Agent Eyes bridge: the glasses' camera and microphone for an AI agent (Claude Code, Codex, any MCP client).

Runs on the laptop, started by the agent as an MCP server over stdio. The camera sleeps until it is asked: stills on
demand, and short MJPEG bursts (/stream?s=&fps=, at most 60 s, served on the glasses' port 81) only when the agent
wants motion (the board and camera get warm streaming, so frames come in short bursts the agent decides on). It holds
the last RING_S seconds of burst frames, fetches what the wearer says
(hold the look button to talk: the glasses record it and the frame at that moment), turns speech into text on the
laptop (--stt, or a Whisper package if one is installed), and answers:

    look(detail="fast"|"full")   a 1280 x 720 still (fast: about 0.2-0.4 s, the camera wakes if asleep; a burst's
                                  newest frame if one is running), or a fresh autofocused 2560 x 1920 still (~1.7 s)
    watch(seconds, fps, count)   films a short burst now (at most 60 s) and returns a few frames spread over it
    recent(seconds, count)       a few frames spread over the last seconds of bursts (what just happened)
    pinned()                     the frames the wearer pinned with the look button, newest first, then forgets them
    wait_for_pin(timeout_s)      blocks until the wearer presses the look button (or the timeout), returns that frame
    wait_for_voice(timeout_s)    blocks until the wearer says something (hold to talk), returns the words and the
                                  frame at that moment
    voice()                      what the wearer said since the last call, with the frames
    status()                     battery, temperature, Wi-Fi signal, frame rate, stream age

Hands-free conversation, without the agent having to wait in a tool: --drive runs an agent command per utterance
(e.g. --drive "claude -p --continue {prompt}" or --drive "codex exec resume --last {prompt}") and --speak reads the
answer aloud on the laptop (macOS `say`, else `espeak`).

Images go back as MCP image content (JPEG, base64) with a short text line; no structuredContent (Claude Code drops
the images when a result carries it). Python standard library only.

    claude mcp add agent-eyes -- python3 /path/to/agent_eyes_bridge.py --glasses http://agent-eyes.local
    python3 agent_eyes_bridge.py --glasses http://192.168.1.50 ...                (an IP works where mDNS does not)
    python3 agent_eyes_bridge.py --glasses http://127.0.0.1:8099 --selftest      (against software/fake_glasses.py)
    python3 agent_eyes_bridge.py --drive "claude -p --continue {prompt}" --speak --stt "whisper-cli -m base.en.bin -nt -f {wav}"
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

PROTOCOL = "2025-06-18"
RING_S = 30.0                  # seconds of frames kept
RING_FPS = 2.0                 # frames a second kept in the ring (the stream runs faster; the agent needs few)
BURST_MAX_S = 60               # the firmware ends a stream after s seconds, 60 at most, fps at most 15
BURST_MAX_FPS = 15
MAX_RECENT = 6                 # images per recent() call: each costs the agent about a thousand tokens

TOOLS = [
    {"name": "look", "description": "See what the wearer sees now. detail='fast' returns a 1280 x 720 still (about "
     "0.2-0.4 s: the camera wakes for it); detail='full' asks the glasses for a fresh autofocused 2560 x 1920 still "
     "(about 1.7 s): use it to read small text, part markings or fine detail.",
     "inputSchema": {"type": "object", "properties": {"detail": {"type": "string", "enum": ["fast", "full"],
                                                                 "default": "fast"}}}},
    {"name": "watch", "description": "Film a short burst now and return `count` frames spread over it, oldest first: "
     "use it when motion matters (what the wearer is doing, whether something moves). The camera streams only for "
     "these `seconds` (at most 60; it warms the glasses, so keep bursts short). Blocks for `seconds`.",
     "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number", "default": 5},
                                                      "fps": {"type": "number", "default": 5},
                                                      "count": {"type": "integer", "default": 4}}}},
    {"name": "recent", "description": "Frames spread evenly over the last `seconds` (at most 30) of the bursts that "
     "ran (watch, or --stream), oldest first. Empty if no burst ran lately: then use watch. Keep count small: each "
     "image costs context.",
     "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number", "default": 10},
                                                      "count": {"type": "integer", "default": 3}}}},
    {"name": "pinned", "description": "Frames the wearer pinned with the look button since the last call (newest "
     "first, at most 4), with how long ago each was pinned.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "wait_for_pin", "description": "Wait until the wearer presses the look button (they point the glasses at "
     "something and press), then return that frame. Use when you asked the wearer to show you something.",
     "inputSchema": {"type": "object", "properties": {"timeout_s": {"type": "number", "default": 60}}}},
    {"name": "wait_for_voice", "description": "Wait until the wearer speaks to you (they hold the look button while "
     "talking), then return what they said, as text, with the camera frame from that moment. Call it again after "
     "answering to keep a spoken conversation going.",
     "inputSchema": {"type": "object", "properties": {"timeout_s": {"type": "number", "default": 120}}}},
    {"name": "voice", "description": "What the wearer said since the last call (text, oldest first), each with the "
     "frame from that moment (at most 3).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "status", "description": "The glasses' battery, temperature, Wi-Fi signal and stream rate.",
     "inputSchema": {"type": "object", "properties": {}}},
]


def transcribe(wav: bytes, stt: str | None) -> str:
    """Speech to text on the laptop: --stt's command ({wav}: a file; its stdout is the text), else the first Whisper
    package installed (mlx_whisper on Apple silicon, faster_whisper, openai-whisper)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav)
        path = f.name
    try:
        if stt:
            cmd = [a.replace("{wav}", path) for a in shlex.split(stt)]
            return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
        try:
            import mlx_whisper                                       # type: ignore
            return mlx_whisper.transcribe(path)["text"].strip()
        except ImportError:
            pass
        try:
            from faster_whisper import WhisperModel                  # type: ignore
            segs, _ = WhisperModel("base.en", compute_type="int8").transcribe(path)
            return " ".join(s.text.strip() for s in segs)
        except ImportError:
            pass
        try:
            import whisper                                           # type: ignore
            return whisper.load_model("base.en").transcribe(path)["text"].strip()
        except ImportError:
            return "(speech arrived but no speech-to-text is set up: install mlx-whisper or faster-whisper, or pass --stt)"
    finally:
        os.unlink(path)


ORIENTATIONS = ("none", "vflip", "hflip", "rot180", "rot90", "rot270")
CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glasses.json")


def saved_orientation() -> str:
    """The camera's orientation in the frame it is mounted in now (glasses.json beside this file: how to turn each
    picture so that up is up). Measured, not designed: redo it when the camera is remounted (docs/software.md)."""
    try:
        with open(CONFIG) as f:
            o = json.load(f).get("orient", "none")
        return o if o in ORIENTATIONS else "none"
    except (OSError, ValueError):
        return "none"


def orient_jpeg(jpeg: bytes, orient: str) -> bytes:
    """Turn or mirror a JPEG (decoded and encoded again at quality 90: about 15 ms for 1280 x 720, estimate)."""
    if orient == "none" or not jpeg:
        return jpeg
    import io

    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    op = {"vflip": Image.Transpose.FLIP_TOP_BOTTOM, "hflip": Image.Transpose.FLIP_LEFT_RIGHT,
          "rot180": Image.Transpose.ROTATE_180, "rot90": Image.Transpose.ROTATE_90,
          "rot270": Image.Transpose.ROTATE_270}[orient]
    try:
        out = io.BytesIO()
        Image.open(io.BytesIO(jpeg)).transpose(op).save(out, "JPEG", quality=90)
        return out.getvalue()
    except Exception:                                                # noqa: BLE001: a damaged frame goes through as is
        return jpeg


class Glasses:
    """The connection to the glasses: a reader thread on the MJPEG stream, a ring of recent frames, the pins and the
    utterances."""

    def __init__(self, base: str, timeout: float = 5.0, stt: str | None = None, stream: bool = False,
                 orient: str = "none"):
        self.base = base.rstrip("/")
        self.orient = orient                 # how every picture is turned on arrival (ORIENTATIONS)
        self.timeout = timeout
        self.stt = stt
        self.said: list[tuple[float, str, bytes | None]] = []       # (time, text, frame)
        self.said_event = threading.Event()
        self.ring: collections.deque = collections.deque()        # (time, jpeg)
        self.newest: tuple[float, bytes] | None = None
        self.pins: list[tuple[float, bytes]] = []
        self.pin_event = threading.Event()
        self.lock = threading.Lock()
        self.error: str | None = None
        self.frames = 0
        self.burst_lock = threading.Lock()   # one burst at a time: the glasses' stream server has one task
        self.burst_until = 0.0
        self.burst_stop = threading.Event()  # set: the running burst closes its connection (the glasses then stop)
        if stream:                           # --stream: bursts back to back (warm glasses); default: stills on demand
            threading.Thread(target=self._stream, daemon=True).start()
        threading.Thread(target=self._poll_pins, daemon=True).start()

    # ------------------------------------------------------------------------------------------------ http
    def get(self, path: str, timeout: float | None = None) -> bytes:
        with urllib.request.urlopen(self.base + path, timeout=timeout or self.timeout) as r:
            return r.read()

    def image(self, path: str, timeout: float | None = None) -> bytes:
        """A picture from the glasses, turned the right way up."""
        return orient_jpeg(self.get(path, timeout), self.orient)

    def get_json(self, path: str) -> dict:
        return json.loads(self.get(path))

    # ------------------------------------------------------------------------------------------------ the stream
    def _read_stream(self, seconds: float, fps: float) -> int:
        """One burst: /stream?s=&fps= (the glasses send it on to port 81) until the glasses end it. Returns the number
        of frames read."""
        s, f = int(min(max(round(seconds), 1), BURST_MAX_S)), int(min(max(round(fps), 1), BURST_MAX_FPS))
        n = 0
        self.burst_until = time.time() + s
        try:
            with urllib.request.urlopen(f"{self.base}/stream?s={s}&fps={f}", timeout=10) as r:
                self.error = None
                buf = b""
                while True:
                    chunk = r.read1(16384) if hasattr(r, "read1") else r.read(16384)
                    if not chunk or self.burst_stop.is_set():
                        return n                                     # the glasses ended the burst, or we did
                    buf += chunk
                    while True:                                      # every complete JPEG in the buffer
                        a = buf.find(b"\xff\xd8")
                        b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                        if a < 0 or b < 0:
                            break
                        self._frame(orient_jpeg(buf[a:b + 2], self.orient))
                        n += 1
                        buf = buf[b + 2:]
                    if len(buf) > 4_000_000:                         # a stream with no end marker: start over
                        buf = b""
        finally:
            self.burst_until = 0.0

    def burst(self, seconds: float, fps: float = 5.0) -> int:
        """Stream for `seconds` now (blocking); the frames land in the ring. If a burst is running already (--stream,
        or another tool's), its frames serve: wait `seconds` and count them."""
        if not self.burst_lock.acquire(blocking=False):
            n0 = self.frames
            time.sleep(min(max(seconds, 1.0), BURST_MAX_S))
            return self.frames - n0
        self.burst_lock.release()
        with self.burst_lock:
            self.burst_stop.clear()
            try:
                return self._read_stream(seconds, fps)
            except Exception as e:                                   # noqa: BLE001: the glasses come and go
                self.error = f"stream: {e}"
                raise

    def stop_burst(self) -> None:
        if self.burst_until:
            self.burst_stop.set()

    def _stream(self) -> None:
        """--stream: bursts back to back for ever, reconnecting after a drop (the old continuous mode)."""
        while True:
            try:
                self.burst(BURST_MAX_S, 5)
            except Exception:                                        # noqa: BLE001
                time.sleep(2.0)

    def _frame(self, jpeg: bytes) -> None:
        now = time.time()
        with self.lock:
            self.frames += 1
            self.newest = (now, jpeg)
            if not self.ring or now - self.ring[-1][0] >= 1.0 / RING_FPS:
                self.ring.append((now, jpeg))
            while self.ring and now - self.ring[0][0] > RING_S:
                self.ring.popleft()

    def _poll_pins(self) -> None:
        """The glasses count look-button presses (/status 'pins': a short press pins the frame, kept at /pin.jpg) and
        utterances ('utterances': hold to talk; the recording at /voice.wav, the frame from its start at /voice.jpg)."""
        seen = heard = None
        while True:
            try:
                st = self.get_json("/status")
                n, u = int(st.get("pins", 0)), int(st.get("utterances", 0))
                if heard is not None and u > heard:
                    threading.Thread(target=self._fetch_voice, daemon=True).start()
                heard = u
                if seen is not None and n > seen:
                    try:
                        jpeg = self.image("/pin.jpg", timeout=8)
                    except Exception:                                # noqa: BLE001: fall back to the stream
                        jpeg = self.newest[1] if self.newest else None
                    if jpeg:
                        with self.lock:
                            self.pins.append((time.time(), jpeg))
                            self.pins = self.pins[-8:]
                        self.pin_event.set()
                seen = n
            except Exception:                                        # noqa: BLE001
                pass
            time.sleep(0.25)

    def _fetch_voice(self) -> None:
        try:
            wav = self.get("/voice.wav", timeout=15)
            try:
                jpeg = self.image("/voice.jpg", timeout=8)
            except Exception:                                        # noqa: BLE001
                jpeg = self.newest[1] if self.newest else None
            text = transcribe(wav, self.stt)
        except Exception as e:                                       # noqa: BLE001
            text, jpeg = f"(an utterance could not be fetched: {e})", None
        with self.lock:
            self.said.append((time.time(), text, jpeg))
            self.said = self.said[-8:]
        self.said_event.set()

    # ------------------------------------------------------------------------------------------------ tools
    def voice(self) -> tuple[list[bytes], str]:
        with self.lock:
            said, self.said = self.said, []
            self.said_event.clear()
        if not said:
            return [], "the wearer has said nothing since the last call"
        now = time.time()
        lines = [f'{now - t:.0f} s ago: "{text}"' for t, text, _ in said]
        return [j for _, _, j in said if j][-3:], "The wearer said (oldest first):\n" + "\n".join(lines)

    def wait_for_voice(self, timeout_s: float = 120) -> tuple[list[bytes], str]:
        if not self.said_event.wait(min(max(timeout_s, 1.0), 900)):
            return [], f"the wearer said nothing in {timeout_s:.0f} s"
        return self.voice()

    def look(self, detail: str = "fast") -> tuple[list[bytes], str]:
        if detail == "full":
            t0 = time.time()
            jpeg = self.image("/capture?res=full", timeout=15)
            return [jpeg], f"full-resolution still, focused and fetched in {time.time() - t0:.1f} s ({len(jpeg) // 1024} kB)"
        with self.lock:
            newest = self.newest
        if newest is None or time.time() - newest[0] > 1.0:          # no burst running: a still (the camera wakes)
            t0 = time.time()
            jpeg = self.image("/capture?res=720p", timeout=10)
            self._frame(jpeg)
            return [jpeg], f"still at 1280 x 720, taken and fetched in {time.time() - t0:.1f} s"
        return [newest[1]], f"burst frame, {time.time() - newest[0]:.2f} s old"

    def watch(self, seconds: float = 5, fps: float = 5, count: int = 4) -> tuple[list[bytes], str]:
        t0 = time.time()
        seconds = min(max(float(seconds), 1.0), BURST_MAX_S)
        n = self.burst(seconds, fps)
        if not n:
            return [], "the burst brought no frames (status)"
        imgs, text = self.recent(min(time.time() - t0 + 0.5, RING_S), count)
        return imgs, f"burst of {n} frames over {time.time() - t0:.1f} s; " + text

    def recent(self, seconds: float = 10, count: int = 3) -> tuple[list[bytes], str]:
        seconds, count = min(max(seconds, 1.0), RING_S), min(max(int(count), 1), MAX_RECENT)
        now = time.time()
        with self.lock:
            frames = [f for f in self.ring if now - f[0] <= seconds]
        if not frames:
            return [], "no frames in that time: the camera streams only in bursts; use watch to film one"
        idx = sorted({round(i * (len(frames) - 1) / max(count - 1, 1)) for i in range(count)})
        picked = [frames[i] for i in idx]
        ages = ", ".join(f"{now - t:.1f}" for t, _ in picked)
        return [j for _, j in picked], f"{len(picked)} frames, oldest first, taken {ages} s ago"

    def pinned(self) -> tuple[list[bytes], str]:
        with self.lock:
            pins, self.pins = self.pins[::-1][:4], []
            self.pin_event.clear()
        if not pins:
            return [], "nothing pinned since the last call"
        now = time.time()
        return [j for _, j in pins], "pinned " + ", ".join(f"{now - t:.0f} s ago" for t, _ in pins) + " (newest first)"

    def wait_for_pin(self, timeout_s: float = 60) -> tuple[list[bytes], str]:
        with self.lock:
            self.pins = []
            self.pin_event.clear()
        if not self.pin_event.wait(min(max(timeout_s, 1.0), 600)):
            return [], f"no press in {timeout_s:.0f} s"
        return self.pinned()

    def status(self) -> tuple[list[bytes], str]:
        try:
            s = self.get_json("/status")
        except Exception as e:                                        # noqa: BLE001
            return [], f"the glasses do not answer at {self.base}: {e}"
        with self.lock:
            age = time.time() - self.newest[0] if self.newest else None
        s["bridge"] = {"frames_received": self.frames, "newest_frame_age_s": None if age is None else round(age, 2),
                       "ring_frames": len(self.ring), "burst_running": self.burst_until > time.time(),
                       "stream_error": self.error}
        return [], json.dumps(s)


# ---------------------------------------------------------------------------------------------------- MCP (stdio)
def result_content(images: list[bytes], text: str) -> dict:
    content = [{"type": "image", "data": base64.b64encode(j).decode(), "mimeType": "image/jpeg"} for j in images]
    return {"content": content + [{"type": "text", "text": text}]}


def handle(g: Glasses, msg: dict) -> dict | None:
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if mid is None:                                                  # a notification: no answer
        return None
    if method == "initialize":
        res = {"protocolVersion": params.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
               "serverInfo": {"name": "agent-eyes", "version": "0.1.0"},
               "instructions": "The user wears camera glasses. Call look() to see what they see; look(detail='full') "
                               "to read small text; watch() to film a short burst when motion matters (keep it "
                               "short: streaming warms the glasses); recent() for frames of the last bursts; "
                               "wait_for_pin() after asking them to show you something. Images cost context: ask "
                               "for few."}
    elif method == "tools/list":
        res = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        fn = getattr(g, name, None) if name in {t["name"] for t in TOOLS} else None
        if fn is None:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"no tool {name}"}}
        try:
            res = result_content(*fn(**args))
        except Exception as e:                                        # noqa: BLE001: report, keep serving
            res = {"content": [{"type": "text", "text": f"{name} failed: {e}"}], "isError": True}
    elif method == "ping":
        res = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


def serve(g: Glasses) -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        out = handle(g, msg)
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


def selftest(g: Glasses) -> int:
    """Each tool once against the glasses (or software/fake_glasses.py): what an agent would get."""
    time.sleep(3.0)
    bad = 0
    for name, args in (("status", {}), ("look", {}), ("look", {"detail": "full"}),
                       ("watch", {"seconds": 2, "fps": 5, "count": 3}), ("recent", {"seconds": 3, "count": 3}),
                       ("pinned", {}), ("wait_for_voice", {"timeout_s": 8})):
        out = handle(g, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        res = out.get("result", {})
        imgs = [c for c in res.get("content", []) if c["type"] == "image"]
        text = " ".join(c["text"] for c in res.get("content", []) if c["type"] == "text")
        ok = not res.get("isError") and (name in ("status", "pinned") or imgs)
        bad += not ok
        sizes = ",".join(f"{len(base64.b64decode(c['data'])) // 1024}kB" for c in imgs)
        print(f"{'ok ' if ok else 'BAD'} {name}{args}: {len(imgs)} image(s) {sizes} | {text[:150]}")
    return bad


def speak(text: str) -> None:
    tts = shutil.which("say") or shutil.which("espeak")
    if tts and text:
        subprocess.run([tts, text[:600]], timeout=120)


def drive(g: Glasses, template: str, talk: bool) -> None:
    """Hands-free: each utterance becomes one agent turn (the command's {prompt}); its answer is printed and, with
    --speak, read aloud. The frame from the moment of speaking is saved and named in the prompt (Claude Code reads
    images with its Read tool; for Codex add `-i {image}` to the template)."""
    folder = Path(tempfile.gettempdir()) / "agent-eyes"
    folder.mkdir(exist_ok=True)
    print(f"driving: {template}  (hold the look button and talk)", file=sys.stderr)
    while True:
        g.said_event.wait()
        with g.lock:
            said, g.said = g.said, []
            g.said_event.clear()
        for t, text, jpeg in said:
            image = folder / f"voice-{int(t)}.jpg"
            if jpeg:
                image.write_bytes(jpeg)
            prompt = (f'The glasses wearer says: "{text}". What their camera saw as they said it: {image}. Answer in '
                      "one or two sentences they can listen to, then any detail.")
            cmd = [a.replace("{prompt}", prompt).replace("{image}", str(image)) for a in shlex.split(template)]
            print(f"> {text}", file=sys.stderr)
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout.strip()
            print(out)
            if talk:
                speak(out.split("\n\n")[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glasses", default="http://agent-eyes.local", help="the glasses' address")
    ap.add_argument("--stt", help="speech-to-text command, {wav} for the recording's file; prints the text")
    ap.add_argument("--drive", help="run this agent command per utterance ({prompt}, {image}) instead of serving MCP")
    ap.add_argument("--speak", action="store_true", help="with --drive: read the answers aloud")
    ap.add_argument("--stream", action="store_true", help="stream continuously (60 s bursts back to back) as the "
                    "first firmware did; warms the glasses. Default: stills on demand, bursts only through watch()")
    ap.add_argument("--on-demand", action="store_true", help="the default now; kept so old commands still work")
    ap.add_argument("--orient", choices=ORIENTATIONS, default=saved_orientation(),
                    help="turn every picture this way (default: glasses.json, the camera as mounted now)")
    ap.add_argument("--selftest", action="store_true", help="call each tool once and print what comes back")
    a = ap.parse_args()
    g = Glasses(a.glasses, stt=a.stt, stream=a.stream and not a.on_demand, orient=a.orient)
    if a.selftest:
        return 1 if selftest(g) else 0
    if a.drive:
        drive(g, a.drive, a.speak)
        return 0
    serve(g)
    return 0


if __name__ == "__main__":
    sys.exit(main())
