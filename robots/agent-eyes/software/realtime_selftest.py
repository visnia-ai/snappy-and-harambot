"""Selftest of agent_eyes_realtime.py with no API key, no network and no hardware: a scripted stand-in for OpenAI's
Realtime server (a local WebSocket speaking the event names in docs/realtime.md) and software/fake_glasses.py in the
same process. It checks what the client sends, stage by stage:

  1 session.update: model, 24 kHz PCM both ways, the tools, VAD, truncation
  2 the glasses' live mic: /audio through its port's redirect, renewed every second without a gap, resampled to 24 kHz
  3 the camera does not stream by default; look(): the call's output, then the still as an input_image, then one
    response.create
  4 barge-in: speech during the model's audio flushes the player and truncates the item where it was cut
  5 three tool calls in one response (clip: a 2 s burst through the stream port's redirect, save, delegate): three
    outputs, one contact sheet, one response.create
  6 the delegated worker's answer comes back as a message, with a response.create
  7 the look button: the pinned still goes in at once, with a response.create
  8 hold-to-talk on the glasses (today's firmware): the recording as one 24 kHz input_audio message plus its frame
  9 watch(): a burst films, frames arrive quietly every second, then a closing note
 11 GPT-Live (--api live): session.start with Responses delegation, half duplex, a backend tool call answered
    with the still as an image item, record_measurement, and the demo and webcam exports (needs ffmpeg)
 12 Codex (codex_worker.py) against a stand-in binary: tasks return at once, run in order, resume one conversation
 10 the phone page: served only with its key, the voice paced to it over a WebSocket, a barge-in's flush reaches it,
    its Stop button reaches the session

    ../../.venv/bin/python software/agent_eyes_realtime.py --selftest
"""

from __future__ import annotations

import base64
import json
import shlex
import sys
import tempfile
import threading
import time
from pathlib import Path

from websockets.sync.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_eyes_realtime as ae  # noqa: E402
import fake_glasses  # noqa: E402

RESULTS: list[tuple[bool, str]] = []
HOLDER: dict = {}


def check(ok: bool, label: str) -> None:
    RESULTS.append((bool(ok), label))
    print(f"{'ok ' if ok else 'BAD'} {label}", flush=True)


class Script:
    """The fake server's side of one connection: read the client's events, skipping microphone audio unless asked."""

    def __init__(self, ws):
        self.ws = ws
        self.appends = 0
        self.append_bytes = 0

    def send(self, e: dict) -> None:
        self.ws.send(json.dumps(e))

    def next(self, timeout: float = 10.0) -> dict | None:
        t_end = time.time() + timeout
        while time.time() < t_end:
            try:
                e = json.loads(self.ws.recv(timeout=max(0.01, t_end - time.time())))
            except TimeoutError:
                return None
            if e.get("type") == "input_audio_buffer.append":
                self.appends += 1
                self.append_bytes += len(base64.b64decode(e["audio"]))
                continue
            return e
        return None

    def take(self, n: int, timeout: float = 10.0) -> list[dict]:
        out: list[dict] = []
        t_end = time.time() + timeout
        while len(out) < n:
            e = self.next(max(0.01, t_end - time.time()))
            if e is None:
                break
            out.append(e)
        return out

    def respond(self, rid: str, output: list | None = None, status: str = "completed") -> None:
        self.send({"type": "response.created", "response": {"id": rid}})
        self.send({"type": "response.done", "response": {"id": rid, "status": status, "output": output or [],
                                                         "usage": {"input_token_details": {"text_tokens": 100,
                                                                                           "audio_tokens": 20},
                                                                   "output_token_details": {"audio_tokens": 40}}}})


def call(name: str, cid: str, args: dict) -> dict:
    return {"type": "function_call", "name": name, "call_id": cid, "arguments": json.dumps(args)}


def kinds(evts: list[dict]) -> list[str]:
    out = []
    for e in evts:
        t = e.get("type", "")
        if t == "conversation.item.create":
            it = e["item"]
            if it["type"] == "function_call_output":
                t = "output"
            else:
                t = "+".join(c["type"] for c in it["content"])
        out.append(t)
    return out


def server(ws) -> None:
    s = Script(ws)
    s.send({"type": "session.created", "session": {"model": ae.MODEL}})
    e = s.next()
    sess = (e or {}).get("session", {})
    names = {t["name"] for t in sess.get("tools", [])}
    check(e and e["type"] == "session.update" and sess.get("type") == "realtime" and sess.get("model") == ae.MODEL
          and sess["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
          and sess["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
          and names == {"look", "clip", "recent", "watch", "save", "delegate", "jobs", "cancel_job", "status"}
          and sess["audio"]["input"]["turn_detection"]["type"] == "semantic_vad"
          and sess["truncation"]["type"] == "retention_ratio",
          "1 session.update: gpt-realtime-2.1, 24 kHz PCM in and out, 9 tools, semantic VAD, truncation")
    s.send({"type": "session.updated", "session": sess})

    s.next(0.5)                                                      # let the mic settle in
    n0, b0, t0 = s.appends, s.append_bytes, time.time()
    while time.time() - t0 < 3.0:                                    # 3 s: two renewals of a 1 s /audio
        s.next(0.2)
    rate = (s.append_bytes - b0) / 2 / (time.time() - t0)
    check(s.appends - n0 >= 100 and 22000 < rate < 26000,
          f"2 glasses mic over 3 renewals: {s.appends - n0} appends, {rate / 1000:.1f} k samples/s (24 k expected)")

    # 3 look
    idle = HOLDER["rt"].glasses.frames == 0 and fake_glasses.STATE["streaming"] == 0
    s.send({"type": "input_audio_buffer.speech_started"})
    s.send({"type": "input_audio_buffer.speech_stopped"})
    s.respond("r1", [call("look", "c1", {"detail": "fast"})])
    ev = s.take(3)
    k = kinds(ev)
    out = json.loads(ev[0]["item"]["output"]) if k[:1] == ["output"] else {}
    check(idle and k == ["output", "input_text+input_image", "response.create"] and ev[0]["item"]["call_id"] == "c1"
          and out.get("ok") and Path(out.get("saved", "/nonexistent")).exists() and "still" in out.get("about", ""),
          f"3 no stream before; look(fast): a still, output, frame, response.create ({k}; {out.get('about')})")

    # 4 the answer as audio, then barge-in half a second into it
    s.send({"type": "response.created", "response": {"id": "r2"}})
    pcm = b"\x00\x10" * (ae.RATE // 10)
    for _ in range(20):                                              # 2 s of audio, sent at once as the API does
        s.send({"type": "response.output_audio.delta", "item_id": "item_a", "content_index": 0,
                "delta": base64.b64encode(pcm).decode()})
    time.sleep(0.5)
    s.send({"type": "input_audio_buffer.speech_started"})
    e = s.next(3)
    ms = (e or {}).get("audio_end_ms", -1)
    player = HOLDER["rt"].player
    check(e and e["type"] == "conversation.item.truncate" and e["item_id"] == "item_a" and 300 <= ms <= 800
          and not player.busy() and player.played_bytes < len(pcm) * 20,
          f"4 barge-in: truncate item_a at {ms} ms (0.5 s played, 2 s sent), player silent")
    s.respond("r2", status="cancelled")

    # 5 three calls in one response
    s.respond("r3", [call("clip", "c2", {"seconds": 2, "count": 4}), call("save", "c3", {"note": "the gear"}),
                     call("delegate", "c4", {"agent": "claude", "task": "Say the word done.",
                                             "images": []})])
    ev = []
    while not ev or ev[-1].get("type") != "response.create":         # up to the response the calls end with
        e = s.next(12)
        if e is None:
            break
        ev.append(e)
    k = kinds(ev)
    outs = {e["item"]["call_id"]: json.loads(e["item"]["output"]) for e in ev
            if e.get("type") == "conversation.item.create" and e["item"]["type"] == "function_call_output"}
    job_texts = [e["item"]["content"][0]["text"] for e, kk in zip(ev, k) if kk == "input_text"]
    check(sorted(kk for kk in k if kk != "input_text")
          == sorted(["output", "output", "output", "input_text+input_image", "response.create"])
          and k[-1] == "response.create" and outs.get("c4", {}).get("job") == "j1"
          and Path(outs.get("c3", {}).get("path", "/nonexistent")).exists() and outs.get("c2", {}).get("frames") == 4,
          f"5 clip(2 s) + save + delegate: 3 outputs, a contact sheet, one response.create last ({k})")
    s.respond("r4")

    # 6 the worker's answer (a fast worker's may already have joined the response above)
    if not job_texts:
        ev = s.take(2, timeout=15)
        k = kinds(ev)
        job_texts = [ev[0]["item"]["content"][0]["text"]] if k == ["input_text", "response.create"] else []
        s.respond("r5")
    text = job_texts[0] if job_texts else ""
    check("WORKER-OK" in text and "j1" in text, f"6 worker j1 finished; its answer came back ({text[:60]!r}...)")

    # 7 the look button
    fake_glasses.PIN_S = 3.0                                         # the fake's pin counter jumps: one new pin
    ev = s.take(2, timeout=5)
    k = kinds(ev)
    check(k == ["input_text+input_image", "response.create"] and "look button" in ev[0]["item"]["content"][0]["text"],
          f"7 look button: pinned still sent, response asked for ({k})")
    fake_glasses.PIN_S = 1e9
    s.respond("r6")

    # 8 hold-to-talk with today's firmware
    wav = fake_glasses.tone_wav(1.0)
    jpeg = fake_glasses.frame(1280, 720, "ptt")
    threading.Thread(target=HOLDER["rt"].on_utterance, args=(wav, jpeg), daemon=True).start()
    ev = s.take(2, timeout=5)
    k = kinds(ev)
    n = len(base64.b64decode(ev[0]["item"]["content"][0]["audio"])) if k[:1] == ["input_audio+input_image"] else 0
    check(k == ["input_audio+input_image", "response.create"] and abs(n - ae.RATE * 2) < 100,
          f"8 hold-to-talk: 1 s at 16 kHz arrived as {n / 2 / ae.RATE:.2f} s at 24 kHz with its frame")
    s.respond("r7")

    # 9 watch, quietly
    frames_before = HOLDER["rt"].glasses.frames
    s.respond("r8", [call("watch", "c5", {"seconds": 2.5, "every_s": 1, "speak": False})])
    ev = s.take(2)
    s.respond("r9")
    ev = s.take(3, timeout=6)
    k = kinds(ev)
    check(k == ["input_text+input_image", "input_text+input_image", "input_text"]
          and "watch ended" in ev[-1]["item"]["content"][0]["text"] and HOLDER["rt"].glasses.frames > frames_before,
          f"9 watch(2.5 s, every 1 s, quiet): 2 frames then a closing note, no response asked ({k})")
    HOLDER["done"].set()


def phone_test() -> None:
    """Stage 10: the phone page and its WebSocket, with a Player feeding it, as a phone would see them."""
    import urllib.error
    import urllib.request

    from websockets.sync.client import connect

    from phone_out import PhoneOut
    controls: list[dict] = []
    phone = PhoneOut(0, host="127.0.0.1", on_control=controls.append, log=lambda *a: None)
    base = f"http://127.0.0.1:{phone.port}"
    page = urllib.request.urlopen(phone.url, timeout=5).read().decode()
    try:
        urllib.request.urlopen(base + "/", timeout=5)
        locked = False
    except urllib.error.HTTPError as e:
        locked = e.code == 403
    check("AudioContext" in page and locked, "10a phone page: served with its key, 403 without it")

    ws = connect(f"ws://127.0.0.1:{phone.port}/ws?k={phone.token}", max_size=None)
    ws.send(json.dumps({"type": "hello", "rate": 48000}))
    player = ae.Player(phone)
    time.sleep(0.2)
    player.play("item_p", b"\x00\x01" * int(ae.RATE * 0.6))      # 0.6 s, handed over at once as the API does
    got, first, last = 0, None, None
    t_end = time.time() + 1.5
    while time.time() < t_end:
        try:
            m = ws.recv(timeout=0.1)
        except TimeoutError:
            continue
        if isinstance(m, bytes):
            got += len(m)
            first = first or time.time()
            last = time.time()
    spread = (last or 0) - (first or 0)
    check(got == int(ae.RATE * 0.6) * 2 and spread > 0.35,
          f"10b voice to the phone: {got / 2 / ae.RATE:.2f} s of 0.6 s, paced over {spread:.2f} s (not all at once)")

    player.play("item_q", b"\x00\x01" * (ae.RATE * 2))           # 2 s, then a barge-in after 0.4 s
    time.sleep(0.4)
    item, heard, cut = player.flush()
    got, flushed = 0, False
    t_end = time.time() + 0.8
    while time.time() < t_end:
        try:
            m = ws.recv(timeout=0.1)
        except TimeoutError:
            continue
        if isinstance(m, bytes):
            got += len(m)
        elif json.loads(m).get("type") == "flush":
            flushed = True
    check(cut and item == "item_q" and flushed and 300 <= heard <= 600 and got / 2 / ae.RATE < 0.7,
          f"10c barge-in: the phone got 'flush'; {heard} ms heard, {got / 2 / ae.RATE:.2f} s sent of 2 s")

    ws.send(json.dumps({"type": "stop"}))
    ws.send(json.dumps({"type": "mute", "on": True}))
    time.sleep(0.3)
    check([c.get("type") for c in controls] == ["stop", "mute"], f"10d the phone's Stop and Mute reach the session")
    ws.close()
    phone.close()


def live_test() -> None:
    """GPT-Live (agent_eyes_live.py) against a scripted stand-in for /v1/live/sessions and the fake glasses, recorded."""
    import shutil
    import subprocess

    import numpy as np

    import agent_eyes_live as al
    httpd, stream_httpd, audio_httpd = fake_glasses.start(0)
    glasses = f"http://127.0.0.1:{httpd.server_address[1]}"
    got: dict = {"done": threading.Event()}

    def mic_levels(ws, seconds: float) -> list[int]:
        peaks, t_end = [], time.time() + seconds
        while time.time() < t_end:
            try:
                e = json.loads(ws.recv(timeout=0.5))
            except TimeoutError:
                continue
            if e.get("type") == "session.input_audio.append":
                x = np.frombuffer(base64.b64decode(e["audio"]), dtype="<i2")
                peaks.append(int(np.abs(x).max()) if x.size else 0)
            else:
                got.setdefault("other", []).append(e)
        return peaks

    def live_server(ws) -> None:
        e = json.loads(ws.recv(timeout=10))
        sess = e.get("session", {})
        resp = (sess.get("delegation") or {}).get("responses") or {}
        names = [t["name"] for t in resp.get("tools", [])]
        try:
            early = ws.recv(timeout=0.5)
        except TimeoutError:
            early = None
        check(e.get("type") == "session.start" and sess.get("model") == "gpt-live-1"
              and sess.get("audio", {}).get("format") == {"type": "audio/pcm", "rate": 24000}
              and sess.get("delegation", {}).get("type") == "responses" and "look" in names
              and "record_measurement" in names and early is None,
              f"11a GPT-Live: session.start with Responses delegation and {len(names)} tools; no audio before "
              "session.started")
        ws.send(json.dumps({"type": "session.started", "session": sess}))
        open_mic = mic_levels(ws, 1.0)
        tone = (np.sin(np.arange(2400) * 0.2) * 8000).astype("<i2").tobytes()          # 0.1 s of "speech"
        for _ in range(12):
            ws.send(json.dumps({"type": "session.output_audio.delta", "delta": base64.b64encode(tone).decode()}))
            time.sleep(0.1)
        shut = mic_levels(ws, 0.6)[10:]          # the first are from before the voice began (one 100 ms piece + a few)
        check(len(open_mic) > 20 and max(open_mic) > 0 and shut and max(shut) == 0,
              f"11b half duplex: the mic reaches the model when it is quiet ({len(open_mic)} chunks/s) and is "
              f"silence while it speaks ({len(shut)} chunks, peak {max(shut) if shut else None})")
        time.sleep(1.0)
        got["other"] = []
        m = {"what": "test part, length", "value": 21.5, "unit": "mm"}
        for cid, name, args in (("L1", "look", {}), ("L0", "record_measurement", m),
                                ("L2", "record_measurement", {**m, "confirmed": True})):
            ws.send(json.dumps({"type": "response.event", "delegation_id": "d1", "event": {
                "type": "response.output_item.done",
                "item": {"type": "function_call", "call_id": cid, "name": name, "arguments": json.dumps(args)}}}))
            t_end = time.time() + 10
            while time.time() < t_end and not any(x.get("type") == "response.create" for x in got["other"]):
                mic_levels(ws, 0.2)
            got[cid], got["other"] = got["other"], []
        k1 = [(x["type"], x.get("item", {}).get("type")) for x in got["L1"]]
        img = [c["type"] for x in got["L1"] if x.get("item", {}).get("type") == "message" for c in x["item"]["content"]]
        check(k1 == [("response.item.create", "function_call_output"), ("response.item.create", "message"),
                     ("response.create", None)] and got["L1"][0]["item"]["call_id"] == "L1"
              and img == ["input_text"] + ["input_image"] * 5 and all("event_id" in x for x in got["L1"]),
              f"11c the backend's look(full): its output, the still whole and in four quarters as one image item, "
              f"then response.create ({k1})")
        first = json.loads(got["L0"][0]["item"]["output"]) if got["L0"] else {}
        out = json.loads(got["L2"][0]["item"]["output"]) if got["L2"] else {}
        check(first.get("saved") is False and out.get("ok") and Path(out.get("log", "/nonexistent")).exists()
              and "21.5,mm" in Path(out["log"]).read_text(),
              "11d record_measurement: nothing saved until confirmed, then the reading is in measurements.csv with its picture")
        ws.send(json.dumps({"type": "session.usage.updated", "usage": {"seconds": 5}}))
        got["done"].set()
        try:
            while True:
                e = json.loads(ws.recv(timeout=5))
                if e.get("type") == "session.close":
                    ws.send(json.dumps({"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 6}}))
                    return
        except Exception:                                              # noqa: BLE001
            pass

    with serve(live_server, "127.0.0.1", 0, max_size=None) as ws_server:
        threading.Thread(target=ws_server.serve_forever, daemon=True).start()
        port = ws_server.socket.getsockname()[1]
        from websockets.sync.client import connect
        with tempfile.TemporaryDirectory() as tmp:
            a = ae.options(["--api", "live", "--glasses", glasses, "--mic", "glasses", "--duplex", "half",
                            "--player", "null", "--orient", "none", "--save", tmp, "--workdir", tmp])
            folder = Path(tmp) / "session"
            tap: list = []
            player = al.Player(al.TeeSink(ae.NullSink(), lambda pcm: tap and tap[0](pcm)))
            live = al.Live(a, lambda: connect(f"ws://127.0.0.1:{port}", max_size=None), player, folder)
            have_ffmpeg = shutil.which("ffmpeg") is not None
            if have_ffmpeg:
                live.recorder = al.Recorder(folder, live.glasses, fps=5)
                tap.append(live.recorder.voice.write)
            t0 = time.time()
            threading.Thread(target=live.run, daemon=True).start()
            ae.start_mic(live, a)
            if not got["done"].wait(40):
                check(False, "11 the GPT-Live script did not finish in 40 s")
            live.close()
            if have_ffmpeg:
                out = live.recorder.finish()
                wall = time.time() - t0
                dur = 0.0
                if out and out.exists():
                    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                                "csv=p=0", str(out)], capture_output=True, text=True).stdout or 0)
                caps = json.loads((folder / "captures.json").read_text())
                check(out is not None and out.name == "demo_overlay.mp4" and abs(dur - wall) < 2.0 and len(caps) == 2
                      and live.seconds == 6,
                      f"11e the recording: demo_overlay.mp4 of {dur:.1f} s for a {wall:.1f} s session, "
                      f"{len(caps)} captures in the corner; final usage read from session.closed")
                webcam = folder / "webcam.mkv"
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=640x360:r=10:d=2",
                                "-c:v", "libx264", "-output_ts_offset", "0.5", str(webcam)], check=True, timeout=15)
                video = al.compose(folder)
                mode = ae.options(["--api", "live", "--codex-on", "--webcam"])
                check(mode.record and mode.webcam == "default" and video == folder / "demo_webcam.mp4"
                      and video.is_file() and webcam.is_file() and (folder / "pov.mkv").is_file(),
                      "11f webcam mode: compose prefers the picture-in-picture export and keeps the raw tracks")
            else:
                print("--  11e the recording: skipped (no ffmpeg)", flush=True)
    for h in (httpd, stream_httpd, audio_httpd):
        h.shutdown()


def codex_test() -> None:
    """Stage 12: codex_worker.Codex with a stand-in binary that speaks `codex exec --json`."""
    import os
    import stat

    from codex_worker import Codex
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "codex"
        fake.write_text(f"""#!{sys.executable}
import json, sys, time
a = sys.argv[1:]
print(json.dumps({{"type": "thread.started", "thread_id": "T-1"}}), flush=True)
print(json.dumps({{"type": "item.started", "item": {{"type": "command_execution", "command": "ls"}}}}), flush=True)
time.sleep(0.3)
print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message",
      "text": ("RESUMED T-1 " if a[:3] == ["exec", "resume", "T-1"] else "FIRST ") + str("-i" in a)}}}}), flush=True)
print(json.dumps({{"type": "turn.completed", "usage": {{}}}}), flush=True)
""")
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        done, progress = [], []
        c = Codex(Path(tmp), Path(tmp) / "jobs", lambda job, text: progress.append(text), done.append,
                  binary=str(fake), log=lambda *a: None)
        t0 = time.time()
        r1 = c.start("count the files", [str(fake)])
        r2 = c.start("and now the folders")
        quick = time.time() - t0
        t_end = time.time() + 10
        while len(done) < 2 and time.time() < t_end:
            time.sleep(0.05)
        outs = [j["output"] for j in done]
        check(r1.get("state") == "started" and "queued" in r2.get("state", "") and quick < 0.2
              and outs == ["FIRST True", "RESUMED T-1 False"] and "runs: ls" in progress
              and all(j["state"] == "done" for j in done) and len(c.status()["jobs"]) == 2,
              f"12 Codex: two tasks return at once ({quick * 1000:.0f} ms), run in order, the second resumes the "
              f"first's conversation, progress and results come back ({outs})")


def background_live_test() -> None:
    """A slow glasses check and a Codex callback must leave microphone audio flowing."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import agent_eyes_live as al

    events = []
    ws = SimpleNamespace(send=lambda raw: events.append(json.loads(raw)))
    speech = (2200).to_bytes(2, "little", signed=True) * (ae.RATE // 50)
    silence = bytes(len(speech))
    checking, finish = threading.Event(), threading.Event()
    a = ae.options(["--api", "live", "--duplex", "talkover", "--player", "null"])
    a.glasses_obj = Mock()
    with tempfile.TemporaryDirectory() as tmp:
        live = al.BackgroundLive(a, lambda: ws, ae.Player("null"), Path(tmp))
        start = live.session_update()
        live.handle({"type": "session.started", "session": start["session"]})
        analyze_request = live._analyze

        def analyze(ident, task, conversation, content):
            if "Which way" not in conversation:
                raise AssertionError("delegation lost its transcript")
            checking.set()
            finish.wait(2)
            return "The bracket faces forward."

        live._analyze = analyze
        live.handle({"type": "session.delegation.created", "delegation": {"target": "client", "id": "d1"}})
        live.handle({"type": "session.input_transcript.delta", "delta": "Which way does the bracket face?"})
        live._dispatch_delegation(time.monotonic() + 1)
        worker = threading.Thread(target=live._work)
        worker.start()
        try:
            active = checking.wait(2)
            live.audio_in(speech)
            check(active and start["session"]["delegation"] == {"type": "client"}
                  and events[0]["type"] == "session.thinking.append" and events[-1]["audio"] == base64.b64encode(speech).decode(),
                  "13a GPT-Live keeps forwarding the microphone during a client delegation")
            finish.set()
            live.tasks.join()
            live._codex_result("d2", {"id": "c1", "state": "done", "output": "The drawing is ready."})
            live._deliver_result(time.monotonic())
            held = all(e["type"] != "session.commentary.append" for e in events)
            live._deliver_result(time.monotonic() + 1)
            live._deliver_result(time.monotonic() + 3)
            spoken = [e for e in events if e["type"] == "session.commentary.append"]
            check(held and [e["delegation_id"] for e in spoken] == ["d1", "d2"],
                  "13b Luna and Codex results wait for a pause and use their original delegation IDs")

            live.speaking_until = time.monotonic() + 3
            live.audio_in(silence)
            echo_blocked = events[-1]["audio"] == base64.b64encode(silence).decode()
            for _ in range(5):
                live.audio_in(speech)
            heard = events[-1]["audio"] == base64.b64encode(speech).decode()
            live.mic_muted = True
            live.audio_in(speech)
            check(echo_blocked and heard and events[-1]["audio"] == base64.b64encode(silence).decode(),
                  "13c speaker talk-over opens the mic for speech and respects explicit mute")

            live.codex = Mock()
            live.codex.start.return_value = {"ok": True, "job": "c2"}
            live._responses = Mock(side_effect=[
                {"output": [{"type": "function_call", "name": "codex", "call_id": "call1",
                             "arguments": '{"task": "Read the drawing"}'}]},
                {"output": [{"type": "message", "content": [{"type": "output_text", "text": "NO_UPDATE"}]}]},
            ])
            queued = analyze_request("d3", "Read the drawing", "", ())
            live.codex.start.call_args.kwargs["on_done"]({"id": "c2", "state": "done", "output": "Drawing read."})
            body = live._responses.call_args.args[0]
            check(queued == "NO_UPDATE" and body["model"] == "gpt-6-luna" and body["store"] is False
                  and body["input"][-1]["call_id"] == "call1" and live.results.get_nowait()[0] == "d3",
                  "13d Luna queues Codex without waiting and the callback keeps its delegation ID")
        finally:
            live.closed.set()
            finish.set()
            worker.join(timeout=2)
            live.transcript.close()


def selftest() -> int:
    fake_glasses.PIN_S, fake_glasses.TALK_S = 1e9, 5.0
    httpd, stream_httpd, audio_httpd = fake_glasses.start(0)         # ports "80", "81" (stream), "82" (audio)
    glasses = f"http://127.0.0.1:{httpd.server_address[1]}"
    HOLDER["done"] = threading.Event()
    with serve(server, "127.0.0.1", 0, max_size=None) as ws_server:
        threading.Thread(target=ws_server.serve_forever, daemon=True).start()
        port = ws_server.socket.getsockname()[1]
        from websockets.sync.client import connect
        worker = f"{shlex.quote(sys.executable)} -c \"import sys; print('WORKER-OK', sys.argv[1][:40])\" {{prompt}}"
        with tempfile.TemporaryDirectory() as tmp:
            a = ae.options(["--glasses", glasses, "--mic", "glasses", "--mic-renew", "1", "--player", "null",
                            "--claude", worker,
                            "--save", tmp, "--workdir", tmp])
            rt = ae.Realtime(a, lambda: connect(f"ws://127.0.0.1:{port}", max_size=None), ae.Player("null"),
                             Path(tmp) / "session")
            HOLDER["rt"] = rt
            threading.Thread(target=rt.run, daemon=True).start()
            ae.start_mic(rt, a)
            finished = HOLDER["done"].wait(90)
            if not finished:
                check(False, "the script did not finish in 90 s")
            rt.close()
    httpd.shutdown()
    stream_httpd.shutdown()
    audio_httpd.shutdown()
    phone_test()
    live_test()
    codex_test()
    background_live_test()
    bad = sum(not ok for ok, _ in RESULTS)
    print(f"{len(RESULTS) - bad}/{len(RESULTS)} passed", flush=True)
    return 1 if bad or not RESULTS else 0


if __name__ == "__main__":
    sys.exit(selftest())
