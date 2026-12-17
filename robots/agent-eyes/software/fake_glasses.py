"""A stand-in for the glasses' HTTP interface, to test the bridge without the hardware: the same endpoints as the
firmware (firmware/agent_eyes/agent_eyes.ino, as flashed 2026-11-14: stills on demand, the camera asleep 5 s after
its last frame, /stream?s=&fps= bursts on a port of their own that end by themselves, /record?s=), with drawn frames, a press of the look button every PIN_S seconds and
an utterance (a one-second tone) every TALK_S seconds. It also serves /audio, the live microphone (the glasses' port 82;
docs/realtime.md): raw 16 kHz 16-bit mono PCM for ?s= seconds (default 30), quiet noise with a voice-like burst every
TALK_S seconds. Needs Pillow (in the repository's .venv).

    ../../.venv/bin/python software/fake_glasses.py --port 8099
    python3 software/agent_eyes_bridge.py --glasses http://127.0.0.1:8099 --selftest
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageDraw

PIN_S, TALK_S = 4.0, 5.0
T0 = time.time()
STREAM_PORT: int | None = None      # like the firmware (2026-11-14): /stream lives on its own port, /stream here redirects
AUDIO_PORT: int | None = None       # and /audio on a third (the glasses' 82)
STATE = {"last_frame": 0.0, "streaming": 0, "recorded": 0}


def frame(w: int, h: int, label: str) -> bytes:
    t = time.time() - T0
    im = Image.new("RGB", (w, h), (40, 44, 52))
    d = ImageDraw.Draw(im)
    x = int((0.5 + 0.4 * math.sin(t)) * w)
    d.ellipse([x - h // 8, h // 2 - h // 8, x + h // 8, h // 2 + h // 8], fill=(240, 140, 30))
    d.text((20, 20), f"agent-eyes fake {label} t={t:6.2f}s {w}x{h}", fill=(230, 230, 230))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def mic_chunk(t0: float, n: int = 320, rate: int = 16000) -> bytes:
    """20 ms of the fake microphone from time t0: faint noise, and a buzzing 'voice' in the first 0.8 s of every
    TALK_S seconds."""
    out = []
    for i in range(n):
        t = t0 + i / rate
        a = 60.0 * math.sin(i * 12.9898 + t * 78.233)                  # faint noise, cheap
        if (t % TALK_S) < 0.8:
            a += 6000 * (0.6 + 0.4 * math.sin(2 * math.pi * 4 * t)) * (math.sin(2 * math.pi * 140 * t)
                                                                         + 0.5 * math.sin(2 * math.pi * 280 * t))
        out.append(int(max(-32768, min(32767, a))))
    return struct.pack(f"<{n}h", *out)


def tone_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    n = int(seconds * rate)
    pcm = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) for i in range(n))
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):                                       # quiet
        pass

    def send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def query(self) -> dict[str, str]:
        q = self.path.split("?", 1)[1] if "?" in self.path else ""
        return dict(kv.split("=", 1) for kv in q.split("&") if "=" in kv)

    def do_GET(self):                                                # noqa: N802
        path = self.path.split("?")[0]
        t = time.time() - T0
        if path == "/status":
            self.send(json.dumps({"battery_v": 3.92, "battery_pct": 71, "chip_temp_c": 41.0, "rssi_dbm": -54,
                                  "fps": 5.0 if STATE["streaming"] else 0.0, "streaming": STATE["streaming"] > 0,
                                  "camera_asleep": time.time() - STATE["last_frame"] > 5.0, "uptime_s": round(t),
                                  "pins": int(t // PIN_S), "utterances": int(t // TALK_S) + STATE["recorded"],
                                  "fake": True}).encode(), "application/json")
        elif path in ("/capture", "/pin.jpg", "/voice.jpg"):
            full = "res=full" in self.path or path == "/pin.jpg"
            STATE["last_frame"] = time.time()
            self.send(frame(2560, 1920, path) if full else frame(1280, 720, path), "image/jpeg")
        elif path == "/record":
            secs = min(max(int(self.query().get("s", 3)), 1), 30)
            time.sleep(secs)
            STATE["recorded"] += 1
            self.path = "/status"
            self.do_GET()
        elif path == "/voice.wav":
            self.send(tone_wav(), "audio/wav")
        elif path == "/audio" and AUDIO_PORT and self.server.server_address[1] != AUDIO_PORT:
            q = self.path.split("?", 1)
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{AUDIO_PORT}/audio" + ("?" + q[1] if len(q) > 1 else ""))
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/audio":
            secs = min(max(int(self.query().get("s", 30)), 1), 300)
            piece = min(max(int(self.query().get("chunk", 250)), 20), 1000) // 20   # the firmware: 250 ms pieces
            self.send_response(200)
            self.send_header("Content-Type", "audio/L16;rate=16000;channels=1")
            self.end_headers()
            t_next = time.time()
            t_end = t_next + secs
            try:
                while t_next < t_end:
                    data = b"".join(mic_chunk(t_next - T0 + k * 0.02) for k in range(piece))
                    t_next += 0.02 * piece                           # a piece goes out once it has been "recorded"
                    time.sleep(max(0.0, t_next - time.time()))
                    self.wfile.write(data)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
        elif path == "/stream" and STREAM_PORT and self.server.server_address[1] != STREAM_PORT:
            q = self.path.split("?", 1)
            self.send_response(307)                                  # as the firmware: the stream has its own port
            self.send_header("Location", f"http://127.0.0.1:{STREAM_PORT}/stream" + ("?" + q[1] if len(q) > 1 else ""))
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/stream":
            q = self.query()
            secs = min(max(int(q.get("s", 10)), 1), 60)
            fps = min(max(int(q.get("fps", 5)), 1), 15)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            STATE["streaming"] += 1
            t_end = time.time() + secs
            try:
                while time.time() < t_end:                           # ends by itself, like the firmware's
                    j = frame(1280, 720, "stream")
                    STATE["last_frame"] = time.time()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode()
                                     + b"\r\n\r\n" + j + b"\r\n")
                    self.wfile.flush()
                    time.sleep(1.0 / fps)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                STATE["streaming"] -= 1
        else:
            self.send_error(404)


def start(port: int = 0) -> tuple[ThreadingHTTPServer, ThreadingHTTPServer, ThreadingHTTPServer]:
    """The fake on `port`, its stream server on port + 1 and its audio server on port + 2 (as the firmware's 80, 81
    and 82; any free ports when port is 0)."""
    global STREAM_PORT, AUDIO_PORT
    stream = ThreadingHTTPServer(("127.0.0.1", port + 1 if port else 0), Handler)
    audio = ThreadingHTTPServer(("127.0.0.1", port + 2 if port else 0), Handler)
    STREAM_PORT, AUDIO_PORT = stream.server_address[1], audio.server_address[1]
    main = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    for srv in (main, stream, audio):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    return main, stream, audio


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099, help="the fake's port; stream and audio take the next two")
    srv, stream_srv, audio_srv = start(ap.parse_args().port)
    print(f"fake glasses on http://127.0.0.1:{srv.server_address[1]} (stream on {stream_srv.server_address[1]}, "
          f"audio on {audio_srv.server_address[1]})")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
