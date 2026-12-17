"""Agent Eyes realtime: a spoken conversation with OpenAI's Realtime model that sees through the glasses and hands
bigger jobs to Claude Code or Codex. The design and its numbers are in docs/realtime.md.

    glasses' mic (/audio, port 82) --Wi-Fi--> this process (laptop) --WebSocket--> gpt-realtime-2.1
    gpt-realtime-2.1 --audio--> this process --LAN--> a page in the phone's Safari --> AirPods   (no speaker in the
                                                       (or this Mac's own output: --player laptop) glasses)
    gpt-realtime-2.1 --tool calls--> look, clip, recent, watch, save, delegate, jobs, cancel_job, status
    the camera sleeps until a tool asks: stills on demand, short bursts (clip, watch) only when motion matters
    the look button --> the frame goes to the model at once ("look at this")
    delegate --> `claude -p` / `codex exec` in the background; its answer comes back into the conversation

The glasses side reuses agent_eyes_bridge.Glasses (stills, bursts, pins, utterances), so the MCP server mode of the
bridge is untouched. Run it with the repository's .venv (it needs `websockets` and `numpy`, both there; Pillow for the
contact sheets); --player laptop and --mic laptop go through ffmpeg (Homebrew): audiotoolbox out, avfoundation in.

    export OPENAI_API_KEY=...            (never in the repository)
    ../../.venv/bin/python software/agent_eyes_realtime.py --glasses http://192.168.1.50      (prints the phone URL)
    ../../.venv/bin/python software/agent_eyes_realtime.py --mic laptop --player laptop       (all on the laptop)
    ../../.venv/bin/python software/agent_eyes_realtime.py --selftest      (no key, no hardware, no network)

Mic (--mic): `glasses` (the glasses' live /audio; the default), `laptop` (this Mac's input device: built-in or earbuds
paired with it), `glasses-ptt` (hold the look button to talk; adds the utterance's length to the latency), `none` (type).
Output (--player): `phone` (default: open the printed URL on the phone, tap Start), `laptop`, `null`.
Typed lines (terminal or the phone page) always work too; `/quit` in the terminal ends.
"""

from __future__ import annotations

import argparse
import base64
import collections
import datetime as dt
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_eyes_bridge import ORIENTATIONS, Glasses, saved_orientation  # noqa: E402

MODEL = "gpt-realtime-2.1"
URL = "wss://api.openai.com/v1/realtime?model={model}"
RATE = 24000                         # the Realtime API's PCM: 24 kHz, 16-bit, mono, little-endian
GLASSES_RATE = 16000                 # the glasses' PDM microphone
LEAD_S = 0.12                        # audio handed to the player ahead of real time (what plays on after a barge-in)
MAX_IMAGES_PER_CALL = 4
SAVE_ROOT = Path.home() / "agent-eyes"

# USD per 1M tokens, from OpenAI's pricing page, checked 2026-11-13 (docs/realtime.md). For the running estimate only.
PRICES = {
    "gpt-realtime-2.1": {"text_in": 4.0, "text_cached": 0.4, "text_out": 24.0, "audio_in": 32.0, "audio_cached": 0.4,
                         "audio_out": 64.0, "image_in": 5.0, "image_cached": 0.5},
    "gpt-realtime-2.1-mini": {"text_in": 0.6, "text_cached": 0.06, "text_out": 2.4, "audio_in": 10.0,
                              "audio_cached": 0.3, "audio_out": 20.0, "image_in": 0.8, "image_cached": 0.08},
}

INSTRUCTIONS = """You are the voice of an assistant that sees through camera glasses the user wears. You speak into \
their earbuds while their hands are busy, so keep every answer to one or two short sentences unless they ask for more.

Seeing is a tool you use on purpose, as a developer uses screenshots in a game's feedback loop:
- look(fast) before you claim anything about what they see now; look(full) to read small text, part numbers, a \
display or fine detail (it takes about two seconds).
- clip() when motion matters now (what they are doing, whether something moves): a few seconds filmed, as one sheet.
- watch() while they do a step you should follow ("tell me when it's aligned"): frames arrive every few seconds; \
speak only when you have something useful (with speak=true you will be asked after each frame). Stop it \
(seconds=0) when the step is done: streaming warms the glasses.
- recent() for frames from the clips and watches of the last 30 seconds.
- save() any frame you or a worker will need later; it returns a path.
- When they press the look button, the frame arrives by itself: they want you to look at that.
Never guess what is in front of them: look.

Bigger jobs go to a worker: delegate(agent="claude" or "codex", task=...) for code, CAD, files, research or anything \
over a minute. Put everything the worker needs in the task, with the saved image paths. Tell the user in a few words \
that it is under way, then keep talking with them; the result comes back as a message and you summarise it in a \
sentence or two. jobs() lists jobs; cancel_job() stops one.

If the user interrupts, stop and listen. If you did not understand, ask briefly."""

TOOLS = [
    {"type": "function", "name": "look",
     "description": "See what the wearer sees now. detail='fast': a 1280 x 720 still (about 0.2-0.4 s; the camera "
                    "wakes for it). detail='full': a fresh autofocused 2560 x 1920 still (about 1.7 s) for small text "
                    "and fine detail.",
     "parameters": {"type": "object", "properties": {"detail": {"type": "string", "enum": ["fast", "full"]}},
                    "required": ["detail"]}},
    {"type": "function", "name": "clip",
     "description": "Film `seconds` (1-10) now and get up to 4 frames spread over them, oldest first, as one contact "
                    "sheet: for motion. Blocks for `seconds`.",
     "parameters": {"type": "object", "properties": {"seconds": {"type": "number"}, "count": {"type": "integer"}},
                    "required": ["seconds"]}},
    {"type": "function", "name": "recent",
     "description": "Up to 4 frames from the clips and watches of the last `seconds` (at most 30), oldest first, as "
                    "one contact sheet. Empty when none ran lately (the camera only films on request).",
     "parameters": {"type": "object", "properties": {"seconds": {"type": "number"}, "count": {"type": "integer"}},
                    "required": ["seconds"]}},
    {"type": "function", "name": "watch",
     "description": "Follow what the wearer does: the camera films for `seconds` (at most 60) and you get a frame "
                    "every `every_s` seconds (at least 1). speak=false: frames are added quietly and you see them at the next turn; speak=true: you "
                    "are asked to respond after each frame (stay silent unless something matters). Starting a watch "
                    "replaces the one running; seconds=0 stops it.",
     "parameters": {"type": "object", "properties": {"seconds": {"type": "number"}, "every_s": {"type": "number"},
                                                     "speak": {"type": "boolean"}},
                    "required": ["seconds"]}},
    {"type": "function", "name": "save",
     "description": "Save the current frame (detail='fast') or a fresh full still (detail='full') to disk with a "
                    "note, for later or for a worker. Returns the file's path.",
     "parameters": {"type": "object", "properties": {"note": {"type": "string"},
                                                     "detail": {"type": "string", "enum": ["fast", "full"]}},
                    "required": ["note"]}},
    {"type": "function", "name": "delegate",
     "description": "Hand a bigger job to a coding agent on the laptop (agent='claude' for Claude Code, 'codex' for "
                    "Codex). Returns a job id at once; the result arrives later as a message. The worker cannot see "
                    "this conversation: write the whole task, and pass saved image paths in `images`.",
     "parameters": {"type": "object", "properties": {"agent": {"type": "string", "enum": ["claude", "codex"]},
                                                     "task": {"type": "string"},
                                                     "images": {"type": "array", "items": {"type": "string"}}},
                    "required": ["agent", "task"]}},
    {"type": "function", "name": "jobs", "description": "The delegated jobs: running or finished, with their age.",
     "parameters": {"type": "object", "properties": {}}},
    {"type": "function", "name": "cancel_job", "description": "Stop a running delegated job.",
     "parameters": {"type": "object", "properties": {"job": {"type": "string"}}, "required": ["job"]}},
    {"type": "function", "name": "status",
     "description": "The glasses' battery, chip temperature, Wi-Fi signal and stream rate.",
     "parameters": {"type": "object", "properties": {}}},
]


def log(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------- audio
class Resampler:
    """Streaming linear resampler for 16-bit mono PCM (the glasses' 16 kHz to the API's 24 kHz). Speech only needs
    this; the phase is carried between chunks so there is no click at their joins."""

    def __init__(self, src: int, dst: int):
        self.step, self.pos, self.prev = src / dst, 0.0, None

    def __call__(self, pcm: bytes) -> bytes:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        if self.prev is not None:
            x = np.concatenate(([self.prev], x))
        if len(x) < 2:
            self.prev = x[-1] if len(x) else self.prev
            return b""
        t = np.arange(self.pos, len(x) - 1, self.step)
        y = np.interp(t, np.arange(len(x)), x)
        self.pos = (t[-1] + self.step) - (len(x) - 1) if len(t) else self.pos - (len(x) - 1)
        self.prev = x[-1]
        return np.clip(np.round(y), -32768, 32767).astype("<i2").tobytes()


class FfmpegSink:
    """The Mac's default output device (its speaker, or earbuds paired with it) through ffplay, which comes with
    ffmpeg. stop() kills it, which silences what the device had queued, and starts a new one.

    ffplay, not `ffmpeg -f audiotoolbox`: that one played nothing after a pause in its input and, fed silence through
    the pauses, stopped reading after some seconds, which jammed the player (2026-11-16: the demo's first two takes
    had no voice in the room). ffplay plays what arrives and stays quiet in between."""

    def __init__(self):
        if not shutil.which("ffplay"):
            raise SystemExit("ffplay is not installed (brew install ffmpeg), or use --player phone / null")
        self.lock = threading.Lock()
        self.fed_until = 0.0                                     # monotonic time up to which ffplay has audio
        self._open()
        threading.Thread(target=self._fill, daemon=True).start()

    def _open(self) -> None:
        self.proc = subprocess.Popen(
            ["ffplay", "-hide_banner", "-loglevel", "error", "-nodisp", "-fflags", "nobuffer", "-flags", "low_delay",
             "-probesize", "32", "-analyzeduration", "0", "-f", "s16le", "-ar", str(RATE),
             "-ch_layout", "mono", "-i", "-"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        os.set_blocking(self.proc.stdin.fileno(), False)         # a stalled player must never jam the session

    def _put(self, pcm: bytes) -> None:
        try:
            os.write(self.proc.stdin.fileno(), pcm)
        except BlockingIOError:
            pass                                                 # its pipe is full: drop rather than wait
        except (BrokenPipeError, ValueError, OSError):
            if self.proc.poll() is not None:
                self._open()
        self.fed_until = max(self.fed_until, time.monotonic()) + len(pcm) / 2 / RATE

    def _fill(self) -> None:
        """Silence through the pauses, never more than 40 ms ahead: the stream ffplay reads has no gaps."""
        while True:
            time.sleep(0.01)
            with self.lock:
                short = time.monotonic() + 0.04 - self.fed_until
                if short > 0.02:
                    self._put(bytes(int(short * RATE) * 2))

    def write(self, pcm: bytes) -> None:
        with self.lock:
            self._put(pcm)

    def stop(self) -> None:
        with self.lock:
            self.proc.kill()
            self._open()
            self.fed_until = 0.0


class NullSink:
    """Timed but silent (tests)."""

    def write(self, pcm: bytes) -> None:
        pass

    def stop(self) -> None:
        pass


class Player:
    """Plays the model's 24 kHz PCM in order, never more than LEAD_S ahead of real time, so that a barge-in stops it
    almost at once (flush) and we know how much of each item the wearer heard (for conversation.item.truncate). The
    sink is where the sound goes: FfmpegSink (this laptop's output), phone_out.PhoneOut (a phone's browser over the
    LAN), NullSink (tests). Player("ffmpeg") / Player("null") build those two."""

    def __init__(self, sink="ffmpeg"):
        self.sink = FfmpegSink() if sink == "ffmpeg" else NullSink() if sink == "null" else sink
        self.q: collections.deque = collections.deque()          # (item_id, pcm)
        self.cv = threading.Condition()
        self.until = 0.0                                         # monotonic time the written audio ends
        self.item: str | None = None                             # the item now playing
        self.item_written_s = 0.0
        self.played_bytes = 0
        threading.Thread(target=self._run, daemon=True).start()

    def play(self, item_id: str, pcm: bytes) -> None:
        """Queue audio, in 40 ms slices: the API sends deltas faster than real time and of any length, and pacing
        whole deltas would hand a long one over at once."""
        step = RATE * 2 * 40 // 1000
        with self.cv:
            for i in range(0, len(pcm), step):
                self.q.append((item_id, pcm[i:i + step]))
            self.cv.notify()

    def busy(self, tail_s: float = 0.0) -> bool:
        return bool(self.q) or time.monotonic() < self.until + tail_s

    def flush(self) -> tuple[str | None, int, bool]:
        """Stop now. Returns (item, milliseconds of it the wearer heard, whether anything was cut)."""
        with self.cv:
            now = time.monotonic()
            cut = bool(self.q) or now < self.until
            self.q.clear()
            item = self.item
            heard = self.item_written_s - max(0.0, self.until - now)
            if now < self.until:                                 # audio already handed over: the sink drops it
                self.sink.stop()
            self.until = min(self.until, now)
        return item, max(0, int(heard * 1000)), cut

    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.q:
                    self.cv.wait()
                item, pcm = self.q[0]
                wait = self.until - time.monotonic() - LEAD_S
            if wait > 0:
                time.sleep(min(wait, 0.05))
                continue
            with self.cv:
                if not self.q or self.q[0][1] is not pcm:        # flushed meanwhile
                    continue
                self.q.popleft()
                now = time.monotonic()
                if item != self.item:
                    self.item, self.item_written_s = item, 0.0
                d = len(pcm) / 2 / RATE
                self.until = max(self.until, now) + d
                self.item_written_s += d
                self.played_bytes += len(pcm)
            self.sink.write(pcm)


def mic_laptop(device: str, on_pcm) -> None:
    """The macOS input device (laptop or paired earbuds) through ffmpeg's avfoundation, as 24 kHz PCM in 20 ms chunks.
    List devices: ffmpeg -f avfoundation -list_devices true -i ''"""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-fflags", "nobuffer", "-flags", "low_delay",
           "-f", "avfoundation", "-i", device, "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    chunk = RATE * 2 // 50
    while True:
        b = proc.stdout.read(chunk) if proc.stdout else b""
        if not b:
            log("microphone: ffmpeg ended (macOS may need to allow the terminal to use the microphone)")
            return
        on_pcm(b)


def mic_glasses(base: str, on_pcm, renew_s: int = 300, gain: int = 16, muted=lambda: False, stop=None,
                chunk_ms: int = 100) -> None:
    """The glasses' microphone, live: GET /audio?s=&gain= (the glasses send it on to port 82): raw 16 kHz 16-bit mono
    PCM in 20 ms chunks, DC offset removed and amplified `gain` times on the glasses. A stream ends by itself after
    `renew_s` seconds and is renewed at once; resampled here to 24 kHz. A 409 means the look button's hold-to-talk has
    the mic: try again shortly."""
    # chunk: how much the glasses collect before each send. The firmware's default since 2026-11-20 is 250 ms (cool:
    # 42 C after 2 min; 100 ms 46 C; 20 ms 51 C, bench session's out/heat). A piece is heard only once it is complete,
    # so its length is added to the conversation's delay: 100 ms here, as the middle.
    url = (f"{base.rstrip('/')}/audio?s={int(min(max(renew_s, 1), 300))}&gain={int(min(max(gain, 1), 64))}"
           f"&chunk={int(min(max(chunk_ms, 20), 1000))}")
    rs = Resampler(GLASSES_RATE, RATE)
    while not (stop and stop.is_set()):
        try:
            with urllib.request.urlopen(url, timeout=4) as r:
                odd = b""
                while True:
                    if stop and stop.is_set():                         # the session ended: the glasses' mic closes
                        return
                    b = r.read(GLASSES_RATE * 2 // 50)
                    if not b:
                        break                                          # the stream's time is up: renew it now
                    b, odd = (odd + b), b""
                    if len(b) % 2:
                        b, odd = b[:-1], b[-1:]
                    out = rs(b)
                    if out and not muted():
                        on_pcm(out)
        except urllib.error.HTTPError as e:
            if e.code == 409:                                          # a held button is recording
                time.sleep(0.5)
                continue
            log(f"glasses microphone: {e}; retrying")
            time.sleep(0.5)
        except Exception as e:                                         # noqa: BLE001: the glasses come and go
            log(f"glasses microphone: {e}; retrying")
            time.sleep(0.5)


def wav_to_pcm24(wav: bytes) -> bytes:
    """A RIFF WAV (the glasses' /voice.wav: 16 kHz 16-bit mono) as raw 24 kHz PCM."""
    i = wav.find(b"fmt ")
    rate = int.from_bytes(wav[i + 12:i + 16], "little") if i >= 0 else GLASSES_RATE
    j = wav.find(b"data")
    pcm = wav[j + 8:] if j >= 0 else wav[44:]
    return pcm if rate == RATE else Resampler(rate, RATE)(pcm[: len(pcm) // 2 * 2])


# ---------------------------------------------------------------------------------------------------- images
def contact_sheet(frames: list[tuple[float, bytes]], now: float) -> list[bytes]:
    """Several frames as one 1280-wide JPEG (2 x 2), each labelled with its age: one image costs the model fewer
    tokens than four. Without Pillow, the frames themselves."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return [j for _, j in frames]
    if len(frames) == 1:
        return [frames[0][1]]
    cols = 2
    rows = (len(frames) + 1) // 2
    w, h = 640, 360
    sheet = Image.new("RGB", (w * cols, h * rows), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for k, (t, j) in enumerate(frames):
        im = Image.open(io.BytesIO(j)).convert("RGB").resize((w, h))
        x, y = (k % cols) * w, (k // cols) * h
        sheet.paste(im, (x, y))
        d.rectangle([x, y, x + 150, y + 22], fill=(0, 0, 0))
        d.text((x + 6, y + 5), f"{k + 1}: {now - t:.1f} s ago", fill=(255, 255, 0))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    return [buf.getvalue()]


def image_item(text: str, jpegs: list[bytes]) -> dict:
    content = [{"type": "input_text", "text": text}]
    content += [{"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(j).decode()}
                for j in jpegs[:MAX_IMAGES_PER_CALL]]
    return {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": content}}


def text_item(text: str) -> dict:
    return {"type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}}


# ---------------------------------------------------------------------------------------------------- glasses
class EyesGlasses(Glasses):
    """The bridge's Glasses with the utterances (hold-to-talk) passed on as audio instead of turned into text."""

    def __init__(self, *a, on_utterance=None, **kw):
        self.on_utterance = on_utterance
        super().__init__(*a, **kw)

    def _fetch_voice(self) -> None:
        if self.on_utterance is None:
            return
        try:
            wav = self.get("/voice.wav", timeout=15)
            try:
                jpeg = self.image("/voice.jpg", timeout=8)
            except Exception:                                          # noqa: BLE001
                jpeg = self.newest[1] if self.newest else None
            self.on_utterance(wav, jpeg)
        except Exception as e:                                         # noqa: BLE001
            log(f"utterance could not be fetched: {e}")


# ---------------------------------------------------------------------------------------------------- workers
class Jobs:
    """Delegated jobs: one subprocess each (`claude -p {prompt}`, `codex exec {prompt}`), in the background; output
    saved to <session>/jobs/<id>.txt; on_done(job) when one ends."""

    def __init__(self, templates: dict[str, str], cwd: Path, folder: Path, on_done):
        self.templates, self.cwd, self.folder, self.on_done = templates, cwd, folder, on_done
        self.jobs: dict[str, dict] = {}
        self.n = 0
        self.lock = threading.Lock()

    def start(self, agent: str, task: str, images: list[str] | None = None) -> dict:
        tpl = self.templates.get(agent)
        if not tpl:
            return {"error": f"no worker '{agent}' (have: {', '.join(self.templates)})"}
        with self.lock:
            self.n += 1
            jid = f"j{self.n}"
        images = [p for p in (images or []) if Path(p).exists()]
        prompt = task + ("\n\nImages from the user's camera glasses (read them): " + ", ".join(images) if images else "")
        cmd = [a.replace("{prompt}", prompt).replace("{images}", ",".join(images)) for a in shlex.split(tpl)]
        job = {"id": jid, "agent": agent, "task": task, "started": time.time(), "state": "running", "proc": None,
               "output": "", "file": str(self.folder / f"{jid}.txt")}
        try:
            job["proc"] = subprocess.Popen(cmd, cwd=self.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, text=True)
        except OSError as e:
            return {"error": f"could not start {cmd[0]}: {e}"}
        self.jobs[jid] = job
        threading.Thread(target=self._wait, args=(job,), daemon=True).start()
        log(f"[job {jid}] {agent}: {task[:120]}")
        return {"job": jid, "state": "running"}

    def _wait(self, job: dict) -> None:
        out, _ = job["proc"].communicate()
        job["output"] = (out or "").strip()
        if job["state"] == "running":
            job["state"] = "done" if job["proc"].returncode == 0 else f"failed (exit {job['proc'].returncode})"
        job["ended"] = time.time()
        Path(job["file"]).write_text(job["output"] + "\n")
        log(f"[job {job['id']}] {job['state']} after {job['ended'] - job['started']:.0f} s")
        self.on_done(job)

    def list(self) -> list[dict]:
        now = time.time()
        return [{"job": j["id"], "agent": j["agent"], "task": j["task"][:200], "state": j["state"],
                 "age_s": round(now - j["started"])} for j in self.jobs.values()]

    def cancel(self, jid: str) -> dict:
        j = self.jobs.get(jid)
        if not j or j["state"] != "running":
            return {"error": f"no running job {jid}"}
        j["state"] = "cancelled"
        j["proc"].terminate()
        return {"job": jid, "state": "cancelled"}


# ---------------------------------------------------------------------------------------------------- the session
class Realtime:
    """One Realtime session over a WebSocket: audio in and out, barge-in, the tools, the button, the workers."""

    def __init__(self, a: argparse.Namespace, connect, player: Player, folder: Path):
        self.a, self.player, self.folder = a, player, folder
        (folder / "frames").mkdir(parents=True, exist_ok=True)
        (folder / "jobs").mkdir(exist_ok=True)
        self.ws = connect()
        self.send_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.responding = False                 # a response is in progress (one at a time)
        self.created_seen = False               # the server confirmed it (response.created)
        self.want_response = False              # someone asked for one while busy
        self.calls_pending = 0                  # tool calls of the last response still running
        self.usage = collections.Counter()
        self.watch_gen = 0
        self.closed = threading.Event()
        self.mic_muted = False                  # the phone page's mute button
        self.ui = getattr(player.sink, "event", None)   # the phone page: transcript and notes
        self.transcript = open(folder / "transcript.jsonl", "a")
        self.glasses = getattr(a, "glasses_obj", None) or EyesGlasses(      # one connection for several sessions
            a.glasses, stream=a.stream, orient=a.orient,
            on_utterance=self.on_utterance if a.mic == "glasses-ptt" else None)
        self._pins_seen = 0
        self.jobs = Jobs({"claude": a.claude, "codex": a.codex}, Path(a.workdir).expanduser(), folder / "jobs",
                         self.on_job_done)

    # ------------------------------------------------------------------------------------------------ sending
    def send(self, evt: dict) -> None:
        with self.send_lock:
            self.ws.send(json.dumps(evt))

    def session_update(self) -> dict:
        vad = ({"type": "semantic_vad", "eagerness": self.a.eagerness} if self.a.vad == "semantic"
               else {"type": "server_vad", "silence_duration_ms": 400, "prefix_padding_ms": 300})
        if self.a.mic == "glasses-ptt" or self.a.mic == "none":
            vad = None                                             # turns are given by the button or typed lines
        s = {"type": "realtime", "model": self.a.model, "instructions": INSTRUCTIONS, "output_modalities": ["audio"],
             "audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": vad},
                       "output": {"format": {"type": "audio/pcm", "rate": RATE}, "voice": self.a.voice}},
             "tools": TOOLS, "tool_choice": "auto",
             "reasoning": {"effort": self.a.reasoning},
             # keep the re-read context small: a long session would otherwise re-read every old frame each turn
             "truncation": {"type": "retention_ratio", "retention_ratio": 0.8,
                            "token_limits": {"post_instructions": self.a.max_context}}}
        return {"type": "session.update", "session": s}

    def request_response(self) -> None:
        with self.state_lock:
            if self.responding or self.calls_pending:
                self.want_response = True
                return
            self.responding, self.created_seen = True, False
        self.send({"type": "response.create"})

    def add(self, evts: list[dict], respond: bool) -> None:
        for e in evts:
            self.send(e)
        if respond:
            self.request_response()

    def audio_in(self, pcm: bytes) -> None:
        """Microphone audio. With --duplex half (laptop speaker, no earbuds) the mic is muted while the model talks,
        or it would hear itself and interrupt; with earbuds (full) the wearer can talk over it."""
        if self.mic_muted or (self.a.duplex == "half" and self.player.busy(tail_s=0.3)):
            return
        self.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})

    # ------------------------------------------------------------------------------------------------ receiving
    def run(self) -> None:
        self.send(self.session_update())
        threading.Thread(target=self._watch_pins, daemon=True).start()
        try:
            for msg in self.ws:
                self.handle(json.loads(msg))
        except Exception as e:                                         # noqa: BLE001: report and end
            if not self.closed.is_set():
                log(f"connection ended: {e}")
        self.closed.set()

    def handle(self, e: dict) -> None:
        t = e.get("type", "")
        if t == "response.output_audio.delta":
            self.player.play(e.get("item_id", ""), base64.b64decode(e["delta"]))
        elif t == "input_audio_buffer.speech_started":
            item, heard, cut = self.player.flush()                     # barge-in: silence at once
            if cut and item:
                self.send({"type": "conversation.item.truncate", "item_id": item, "content_index": 0,
                           "audio_end_ms": heard})
                log(f"(interrupted after {heard} ms)")
        elif t == "response.created":
            with self.state_lock:
                self.responding, self.created_seen = True, True
        elif t == "response.output_audio_transcript.done":
            log(f"eyes: {e.get('transcript', '')}")
            self.record("assistant", e.get("transcript", ""))
            self.show("say", e.get("transcript", ""))
        elif t == "conversation.item.input_audio_transcription.completed":
            log(f"you: {e.get('transcript', '')}")
            self.record("user", e.get("transcript", ""))
            self.show("you", e.get("transcript", ""))
        elif t == "response.done":
            self.on_response_done(e.get("response", {}))
        elif t == "error":
            err = e.get("error", {})
            log(f"API error: {err.get('message', err)}")
            with self.state_lock:
                if err.get("code") == "conversation_already_has_active_response":
                    self.want_response = True
                elif self.responding and not self.created_seen:   # our response.create was refused
                    self.responding = False
        elif t in ("session.created", "session.updated"):
            log(f"{t}: {e.get('session', {}).get('model', '')}")

    def on_response_done(self, r: dict) -> None:
        u = r.get("usage") or {}
        self.count_usage(u)
        calls = [o for o in r.get("output", []) if o.get("type") == "function_call"]
        with self.state_lock:
            self.responding = False
            self.calls_pending += len(calls)
            again = self.want_response and not calls and not self.calls_pending
            if again:
                self.want_response = False
        for c in calls:
            threading.Thread(target=self.run_call, args=(c,), daemon=True).start()
        if again:
            self.request_response()

    def run_call(self, c: dict) -> None:
        name = c.get("name", "")
        try:
            args = json.loads(c.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        log(f"[tool] {name} {args}")
        self.show("note", {"look": "looking", "clip": "filming a clip", "watch": "watching", "save": "saving a frame",
                           "delegate": f"handing a job to {args.get('agent', 'a worker')}"}.get(name, name))
        try:
            out, extra = self.tool(name, args)
        except Exception as e:                                         # noqa: BLE001: the model hears the failure
            out, extra = {"error": f"{name} failed: {e}"}, []
        self.send({"type": "conversation.item.create",
                   "item": {"type": "function_call_output", "call_id": c.get("call_id"), "output": json.dumps(out)}})
        for x in extra:                                                # images follow their call's output
            self.send(x)
        with self.state_lock:
            self.calls_pending -= 1
            last = self.calls_pending == 0
            if last:
                self.want_response = False
        if last:
            self.request_response()

    # ------------------------------------------------------------------------------------------------ tools
    def tool(self, name: str, a: dict) -> tuple[dict, list[dict]]:
        g = self.glasses
        if name == "look":
            imgs, text = g.look(a.get("detail", "fast"))
            path = self.keep(imgs[0], "look")
            return {"ok": True, "about": text, "saved": str(path), "image": "attached next"}, [image_item(
                f"The glasses' view ({text}).", imgs)]
        if name in ("recent", "clip"):
            count = min(max(int(a.get("count", 4)), 1), 4)
            if name == "clip":
                secs = min(max(float(a.get("seconds", 3)), 1.0), 10.0)
                t0 = time.time()
                g.burst(secs, fps=5)
                secs = time.time() - t0 + 0.3
            else:
                secs = min(max(float(a.get("seconds", 10)), 1.0), 30.0)
            now = time.time()
            with g.lock:
                frames = [f for f in g.ring if now - f[0] <= secs]
            if not frames:
                return {"error": "no frames from the last seconds: the camera films only on request (clip, watch)"}, []
            idx = sorted({round(i * (len(frames) - 1) / max(count - 1, 1)) for i in range(count)})
            picked = [frames[i] for i in idx]
            return {"ok": True, "frames": len(picked), "image": "attached next, numbered oldest first"}, [image_item(
                f"The last {secs:.0f} s, {len(picked)} frames, oldest first.", contact_sheet(picked, now))]
        if name == "watch":
            return self.start_watch(float(a.get("seconds", 30)), float(a.get("every_s", 3)), bool(a.get("speak"))), []
        if name == "save":
            imgs, text = g.look(a.get("detail", "fast"))
            path = self.keep(imgs[0], a.get("note", "saved"))
            return {"ok": True, "path": str(path), "about": text}, []
        if name == "delegate":
            return self.jobs.start(a.get("agent", "claude"), a.get("task", ""), a.get("images")), []
        if name == "jobs":
            return {"jobs": self.jobs.list()}, []
        if name == "cancel_job":
            return self.jobs.cancel(a.get("job", "")), []
        if name == "status":
            text = g.status()[1]
            return (json.loads(text) if text.startswith("{") else {"error": text}), []
        return {"error": f"no tool {name}"}, []

    def keep(self, jpeg: bytes, note: str) -> Path:
        slug = "".join(ch if ch.isalnum() else "-" for ch in note.lower())[:40].strip("-") or "frame"
        path = self.folder / "frames" / f"{dt.datetime.now():%H%M%S}-{slug}.jpg"
        path.write_bytes(jpeg)
        return path

    def start_watch(self, seconds: float, every: float, speak: bool) -> dict:
        self.watch_gen += 1
        gen = self.watch_gen
        g = self.glasses
        g.stop_burst()                                                 # a watch running: its burst ends
        if seconds <= 0:
            return {"ok": True, "watching": False}
        seconds, every = min(seconds, 60.0), max(every, 1.0)

        def film() -> None:
            try:
                g.burst(seconds + 0.5, fps=max(2, int(1.0 / every + 0.99)))
            except Exception as e:                                     # noqa: BLE001
                log(f"watch: the burst failed: {e}")

        def loop() -> None:
            t_end = time.time() + seconds
            k, sent = 0, 0.0
            while time.time() + every <= t_end + 0.05 and gen == self.watch_gen and not self.closed.is_set():
                time.sleep(every)
                if gen != self.watch_gen:
                    return
                with g.lock:
                    newest = g.newest
                if newest is None or newest[0] <= sent or time.time() - newest[0] > 1.5:
                    continue                                           # no fresh burst frame yet
                sent = newest[0]
                k += 1
                self.add([image_item(f"Watch frame {k} ({time.time() - t_end + seconds:.0f} s into the watch)"
                                     + (". Speak only if something matters." if speak else "."), [newest[1]])],
                         respond=speak)
            if gen == self.watch_gen:
                self.add([text_item(f"(The watch ended after {k} frames.)")], respond=False)

        threading.Thread(target=film, daemon=True).start()
        threading.Thread(target=loop, daemon=True).start()
        return {"ok": True, "watching": True, "seconds": seconds, "every_s": every, "speak": speak,
                "frames_expected": int(seconds // every)}

    # ------------------------------------------------------------------------------------------------ events
    def _watch_pins(self) -> None:
        """The look button: each pin goes to the model at once, with a request to respond."""
        while not self.closed.is_set():
            if self.glasses.pin_event.wait(0.5):
                with self.glasses.lock:
                    pins, self.glasses.pins = self.glasses.pins, []
                    self.glasses.pin_event.clear()
                for t, jpeg in pins:
                    path = self.keep(jpeg, "pin")
                    log(f"[pin] {path.name}")
                    self.add([image_item(f"The wearer pressed the look button: this is what they point at (full "
                                         f"still, saved as {path}). Look at it and respond.", [jpeg])], respond=True)

    def on_utterance(self, wav: bytes, jpeg: bytes | None) -> None:
        """Hold-to-talk on the glasses (today's firmware): the recording goes in as one audio message, with the
        frame from the moment speaking began."""
        self.player.flush()
        pcm = wav_to_pcm24(wav)
        content = [{"type": "input_audio", "audio": base64.b64encode(pcm).decode()}]
        if jpeg:
            content.append({"type": "input_image", "image_url": "data:image/jpeg;base64,"
                            + base64.b64encode(jpeg).decode()})
        log(f"[ptt] {len(pcm) / 2 / RATE:.1f} s of speech")
        self.add([{"type": "conversation.item.create",
                   "item": {"type": "message", "role": "user", "content": content}}], respond=True)

    def on_job_done(self, job: dict) -> None:
        self.show("note", f"job {job['id']} {job['state']}")
        out = job["output"]
        short = out if len(out) <= 1500 else out[:700] + "\n...\n" + out[-700:]
        self.add([text_item(f"(Worker job {job['id']} ({job['agent']}) {job['state']}. Its answer, full text in "
                            f"{job['file']}:)\n{short}\nTell the user the result in one or two sentences.")],
                 respond=True)

    def show(self, kind: str, text: str) -> None:
        if self.ui and text:
            self.ui(kind, text)

    def interrupt(self) -> None:
        """Stop the model now (the phone's Stop button): silence, cut the item where it was heard, cancel."""
        item, heard, cut = self.player.flush()
        if cut and item:
            self.send({"type": "conversation.item.truncate", "item_id": item, "content_index": 0,
                       "audio_end_ms": heard})
        with self.state_lock:
            responding = self.responding
        if responding:
            self.send({"type": "response.cancel"})

    def control(self, m: dict) -> None:
        """Messages from the phone page."""
        t = m.get("type")
        if t == "stop":
            self.interrupt()
        elif t == "mute":
            self.mic_muted = bool(m.get("on"))
            log(f"(mic {'muted' if self.mic_muted else 'on'} from the phone)")
        elif t == "text" and str(m.get("text", "")).strip():
            self.typed(str(m["text"]).strip()[:2000])

    def typed(self, line: str) -> None:
        self.player.flush()
        self.add([text_item(line)], respond=True)

    # ------------------------------------------------------------------------------------------------ bookkeeping
    def record(self, role: str, text: str) -> None:
        self.transcript.write(json.dumps({"t": time.time(), "role": role, "text": text}) + "\n")
        self.transcript.flush()

    def count_usage(self, u: dict) -> None:
        i, o = u.get("input_token_details") or {}, u.get("output_token_details") or {}
        c = i.get("cached_tokens_details") or {}
        for k, v in (("text_cached", c.get("text_tokens", 0)), ("audio_cached", c.get("audio_tokens", 0)),
                     ("image_cached", c.get("image_tokens", 0)),
                     ("text_in", i.get("text_tokens", 0) - c.get("text_tokens", 0)),
                     ("audio_in", i.get("audio_tokens", 0) - c.get("audio_tokens", 0)),
                     ("image_in", i.get("image_tokens", 0) - c.get("image_tokens", 0)),
                     ("text_out", o.get("text_tokens", 0)), ("audio_out", o.get("audio_tokens", 0))):
            self.usage[k] += max(0, int(v or 0))

    def cost(self) -> float:
        p = PRICES.get(self.a.model, PRICES[MODEL])
        return sum(n * p.get(k, 0.0) for k, n in self.usage.items()) / 1e6

    def close(self) -> None:
        self.closed.set()
        try:
            self.ws.close()
        except Exception:                                              # noqa: BLE001
            pass
        log(f"tokens {dict(self.usage)}; estimated ${self.cost():.3f} (list prices of 2026-11-13)")


# ---------------------------------------------------------------------------------------------------- main
def connect_openai(model: str):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("set OPENAI_API_KEY in the environment (never in the repository); --selftest needs none")
    from websockets.sync.client import connect
    return lambda: connect(URL.format(model=model), additional_headers={"Authorization": f"Bearer {key}"},
                           max_size=None, open_timeout=15)


def start_mic(rt: Realtime, a: argparse.Namespace) -> None:
    if a.mic == "laptop":
        threading.Thread(target=mic_laptop, args=(a.mic_device, rt.audio_in), daemon=True).start()
    elif a.mic == "glasses":
        threading.Thread(target=mic_glasses, args=(a.glasses, rt.audio_in, a.mic_renew, a.mic_gain),
                         kwargs={"stop": rt.closed, "chunk_ms": a.mic_chunk}, daemon=True).start()


def options(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glasses", default="http://agent-eyes.local",
                    help="the glasses' address; an IP (http://192.168.1.50) where mDNS does not resolve")
    ap.add_argument("--model", default=MODEL, help="gpt-realtime-2.1 (default) or gpt-realtime-2.1-mini (cheaper)")
    ap.add_argument("--voice", default="marin")
    ap.add_argument("--mic", default="glasses", choices=["glasses", "laptop", "glasses-ptt", "none"],
                    help="glasses: the glasses' live /audio (default); laptop: this Mac's input device")
    ap.add_argument("--mic-gain", type=int, default=16, help="the glasses' /audio gain (1-64)")
    ap.add_argument("--mic-chunk", type=int, default=100, help="ms of sound the glasses collect per send (20-1000): "
                    "shorter answers sooner, longer keeps the glasses cooler (firmware default 250)")
    ap.add_argument("--mic-renew", type=int, default=300, help="seconds per /audio request before it is renewed")
    ap.add_argument("--mic-device", default=":default",
                    help="avfoundation input, e.g. ':0' (list: ffmpeg -f avfoundation -list_devices true -i '')")
    ap.add_argument("--duplex", default="full", choices=["full", "half", "talkover"],
                    help="full: earbuds, talk over the model (barge-in); half: loudspeaker, mic shut while it talks; "
                         "talkover (with the page): speaker mode that reopens the mic when you speak")
    ap.add_argument("--web-search", action="store_true", help="Realtime with the page: a look_up tool that searches "
                    "the web through the Responses API (billed per search to the same key)")
    ap.add_argument("--codex-on", action="store_true", help="with the page: give the agent Codex, a coding agent on "
                    "this Mac, for work tasks (codex_worker.py); it works in --workdir")
    ap.add_argument("--codex-bin", help="the Codex binary (default: the ChatGPT app's, else the one on PATH)")
    ap.add_argument("--codex-model", help="Codex's model (default: ~/.codex/config.toml's)")
    ap.add_argument("--codex-sandbox", choices=["read-only", "workspace-write", "danger-full-access"],
                    help="Codex's sandbox (default: ~/.codex/config.toml's)")
    ap.add_argument("--workers", action="store_true", help="Realtime with the page: keep the delegate tools (Claude "
                    "Code / Codex jobs); off there by default")
    ap.add_argument("--vad", default="semantic", choices=["semantic", "server"])
    ap.add_argument("--eagerness", default="high", choices=["low", "medium", "high", "auto"],
                    help="semantic VAD: how soon it decides you have finished (high: lowest latency)")
    ap.add_argument("--reasoning", default="low", choices=["minimal", "low", "medium", "high"])
    ap.add_argument("--max-context", type=int, default=16000,
                    help="tokens of conversation re-read per response (cost; older items are dropped)")
    ap.add_argument("--player", default="phone", choices=["phone", "laptop", "ffmpeg", "null"],
                    help="phone: a page a phone opens over the LAN (AirPods on an iPhone; default); laptop: this "
                         "Mac's output device")
    ap.add_argument("--phone-port", type=int, default=8765, help="the phone page's port (the LAN can reach it)")
    ap.add_argument("--orient", choices=ORIENTATIONS, default=saved_orientation(),
                    help="turn every picture this way (default: glasses.json, the camera as mounted now)")
    ap.add_argument("--stream", action="store_true", help="stream continuously (warms the glasses); default: stills "
                    "on demand, short bursts only through clip and watch")
    ap.add_argument("--on-demand", action="store_true", help="the default now; kept so old commands still work")
    ap.add_argument("--claude", default="claude -p {prompt}", help="worker command for agent='claude'")
    ap.add_argument("--codex", default="codex exec {prompt}", help="worker command for agent='codex'")
    ap.add_argument("--workdir", default=".", help="where workers run")
    ap.add_argument("--save", default=str(SAVE_ROOT), help="session folders (frames, jobs, transcript)")
    ap.add_argument("--api", default="realtime", choices=["realtime", "live"],
                    help="realtime: gpt-realtime (sees images itself); live: GPT-Live, which sees through a backend "
                         "model (agent_eyes_live.py)")
    ap.add_argument("--backend", default="gpt-6-luna", help="--api live: the backend model that sees and uses tools")
    ap.add_argument("--live-delegation", choices=["client", "responses"], default="client",
                    help="GPT-Live: run background tasks in Agent Eyes (default), or use server-managed Responses")
    ap.add_argument("--backend-reasoning", default="none", choices=["none", "low", "medium", "high"],
                    help="--api live: the backend's reasoning effort (none: about 1.2 s quicker per step than low, "
                         "measured 2026-11-16 on a calipers still, the reading still right)")
    ap.add_argument("--env-file", help="a .env outside the repository holding OPENAI_API_KEY (else the environment's)")
    ap.add_argument("--record", action="store_true", help="film the session (the glasses' view, the mic, "
                    "the voice, the captures) into demo.mp4 and demo_overlay.mp4 in the session folder")
    ap.add_argument("--webcam", nargs="?", const="default", metavar="DEVICE",
                    help="record the session with this Mac's webcam as the main view and the glasses in the corner "
                    "(optionally give an AVFoundation device name or index)")
    ap.add_argument("--record-fps", type=int, default=10, help="the recording's frame rate (the glasses: 15 at most)")
    ap.add_argument("--half-tail", type=float, default=0.6,
                    help="--duplex half: seconds the mic stays shut after the model's last sound (echo, AirPlay lag)")
    ap.add_argument("--selftest", action="store_true", help="against a fake Realtime server and fake glasses")
    args = ap.parse_args(argv)
    if args.webcam is not None:
        args.record = True
    return args


def main() -> int:
    a = options()
    if a.selftest:
        from realtime_selftest import selftest
        return selftest()
    if a.api == "live" or a.record or a.player in ("phone", "laptop"):
        from agent_eyes_live import main_live                         # sessions run from the page; recorder
        return main_live(a)
    folder = Path(a.save).expanduser() / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    connect = connect_openai(a.model)
    holder: dict = {}
    if a.player == "phone":
        from phone_out import PhoneOut
        sink = PhoneOut(a.phone_port, on_control=lambda m: holder["rt"].control(m) if "rt" in holder else None,
                        log=log)
        log(f"open this on the phone (same Wi-Fi), tap Start:  {sink.url}")
    else:
        sink = "ffmpeg" if a.player in ("laptop", "ffmpeg") else "null"
    rt = holder["rt"] = Realtime(a, connect, Player(sink), folder)
    threading.Thread(target=rt.run, daemon=True).start()
    start_mic(rt, a)
    log(f"talking to {a.model}; mic {a.mic}; session folder {folder}; type a line to send text, /quit to end")
    try:
        for line in sys.stdin:
            line = line.strip()
            if line == "/quit" or rt.closed.is_set():
                break
            if line:
                rt.typed(line)
        else:
            rt.closed.wait()
    except KeyboardInterrupt:
        pass
    finally:
        rt.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
