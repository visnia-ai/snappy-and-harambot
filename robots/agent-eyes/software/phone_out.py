"""The model's voice on a phone over the LAN: the realtime front end serves a page; an iPhone (or any phone or laptop)
opens it in Safari, taps Start, and plays the reply audio in the AirPods paired with it. Used by
agent_eyes_realtime.py --player phone (docs/realtime.md, "Voice to the phone").

One port carries both: a plain GET of /?k=<token> returns the page; the page opens a WebSocket to the same port.
Laptop -> page: binary messages of raw 24 kHz 16-bit mono PCM (paced by the Player, at most LEAD_S ahead of real time),
and JSON text messages: {"type": "flush"} (barge-in: drop what is queued), {"type": "say"|"you"|"note", "text": ...}
(the transcript and what the assistant is doing), {"type": "state", "running", "text", "busy", "recording"} (whether a
session runs: the page's Start/End session button). GET /frame.jpg?k= is what the glasses see now (the page's live view).
Page -> laptop: {"type": "session", "on": bool} (start or end the whole session), {"type": "stop"} (tap: interrupt the model), {"type": "mute", "on": bool} (the glasses' mic),
{"type": "text", "text": ...} (type instead of speaking), {"type": "hello", "rate": <the phone's sample rate>}.

The token (random per run, printed with the URL) keeps others on the network from listening in. Plain HTTP on the
LAN: Web Audio needs no secure context, but Safari's Wake Lock does, so keep the phone's screen on (Auto-Lock) while
it plays: iOS suspends a page's audio when the screen locks. Standard library and `websockets` (the repository's .venv).
"""

from __future__ import annotations

import json
import secrets
import socket
import threading
from http import HTTPStatus

from websockets.datastructures import Headers
from websockets.http11 import Response
from websockets.sync.server import serve

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>Agent Eyes voice</title>
<style>
:root { --bg:#f6f5f2; --fg:#1d1d1b; --muted:#6b6a66; --card:#fff; --line:#dcdad4; --accent:#c2410c; --ok:#15803d; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ecebe7; --muted:#9a9893; --card:#21211f;
  --line:#34332f; --accent:#fb923c; --ok:#4ade80; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.4 -apple-system, system-ui, sans-serif;
  padding:16px; padding-bottom:calc(16px + env(safe-area-inset-bottom)); min-height:100vh; display:flex;
  flex-direction:column; gap:12px; }
header { display:flex; align-items:center; gap:10px; }
h1 { font-size:18px; margin:0; flex:1; }
#dot { width:10px; height:10px; border-radius:50%; background:var(--muted); }
#dot.on { background:var(--ok); } #dot.talk { background:var(--accent); }
#state { color:var(--muted); font-size:14px; }
button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--fg); border-radius:12px;
  padding:14px; min-height:48px; }
#start { background:var(--accent); color:#fff; border:none; font-size:18px; padding:20px; }
.row { display:flex; gap:10px; } .row > * { flex:1; }
#log { flex:1; overflow-y:auto; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px;
  display:flex; flex-direction:column; gap:8px; min-height:200px; }
.note { color:var(--muted); font-size:13px; }
.say { } .you { color:var(--muted); } .note { color:var(--muted); font-size:13px; }
form { display:flex; gap:8px; } input { flex:1; font:inherit; padding:12px; border-radius:12px;
  border:1px solid var(--line); background:var(--card); color:var(--fg); min-width:0; }
#session { background:var(--accent); color:#fff; border:none; font-size:18px; padding:16px; }
#session.idle { background:var(--ok); }
#viewbox { display:flex; flex-direction:column; gap:8px; } #viewbox label { font-size:14px; }
#view { width:100%; max-width:640px; border-radius:12px; border:1px solid var(--line); background:#000;
  aspect-ratio:16/9; object-fit:contain; }
[hidden] { display:none !important; }
</style></head><body>
<header><div id="dot"></div><h1>Agent Eyes</h1><span id="state">not started</span></header>
<button id="start">Start</button>
<button id="session" hidden>End session</button>
<div class="row" id="controls" hidden>
  <button id="stop">Stop talking</button><button id="mute">Mute glasses mic</button>
</div>
<div id="viewbox" hidden>
  <label><input type="checkbox" id="live"> Live view from the glasses <span class="note">(warms them when no session
  is recording)</span></label>
  <img id="view" alt="What the glasses see" hidden>
</div>
<div id="log"></div>
<form id="f" hidden><input id="t" placeholder="Type instead of speaking" autocomplete="off"><button>Send</button></form>
<script>
"use strict";
const RATE = 24000, LEAD = 0.15;          // the jitter buffer: silence put in front of speech after a pause
let ctx = null, ws = null, next = 0, sources = [], muted = false, retry = 0;
const $ = id => document.getElementById(id);
function line(cls, text) {
  const d = document.createElement("div"); d.className = cls; d.textContent = text;
  $("log").appendChild(d); $("log").scrollTop = $("log").scrollHeight;
  while ($("log").children.length > 200) $("log").firstChild.remove();
}
function setState(text, cls) { $("state").textContent = text; $("dot").className = cls || ""; }
function flush() { for (const s of sources) { try { s.stop(); } catch (e) {} } sources = []; next = 0; }
function play(buf) {
  const pcm = new Int16Array(buf), n = pcm.length; if (!n) return;
  const ab = ctx.createBuffer(1, n, RATE), ch = ab.getChannelData(0);
  for (let i = 0; i < n; i++) ch[i] = pcm[i] / 32768;
  const src = ctx.createBufferSource(); src.buffer = ab; src.connect(ctx.destination);
  // Pieces follow each other without a gap while any audio is still queued; only after a real pause (or an
  // underrun) does speech start LEAD ahead. (Until 2026-11-16 a gap went in whenever less than LEAD was queued:
  // the voice stuttered and fell behind.)
  const t = next > ctx.currentTime + 0.005 ? next : ctx.currentTime + LEAD; src.start(t); next = t + ab.duration;
  sources.push(src); src.onended = () => { sources = sources.filter(s => s !== src);
    if (!sources.length) setState("listening", "on"); };
  setState("speaking", "talk");
}
let running = false, wantSession = false;
function showState(m) {
  if (m.running && !running && m.recording) $("live").checked = true;      // filming anyway: the view is free
  if (!m.running && running) $("live").checked = false;                    // idle: let the glasses cool
  running = m.running;
  $("session").hidden = false; $("session").disabled = !!m.busy;
  $("session").textContent = m.busy ? m.busy : running ? "End session" : "Start session";
  $("session").className = running ? "" : "idle";
  if (m.text) $("state").textContent = m.text;
  if (!running && !sources.length) $("dot").className = "";
  $("view").hidden = !$("live").checked;
}
function nextFrame() {
  if (!$("live").checked || document.hidden) { setTimeout(nextFrame, 500); return; }
  const im = new Image();
  im.onload = () => { $("view").src = im.src; $("view").hidden = false; setTimeout(nextFrame, 150); };
  im.onerror = () => setTimeout(nextFrame, 1000);
  im.src = "frame.jpg" + location.search + "&t=" + Date.now();
}
function connect() {
  const url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws" + location.search;
  ws = new WebSocket(url); ws.binaryType = "arraybuffer";
  ws.onopen = () => { retry = 0; setState("connected", "on");
    ws.send(JSON.stringify({type: "hello", rate: ctx.sampleRate}));
    if (wantSession) { wantSession = false; ws.send(JSON.stringify({type: "session", on: true})); } };
  ws.onmessage = ev => {
    if (typeof ev.data !== "string") { play(ev.data); return; }
    const m = JSON.parse(ev.data);
    if (m.type === "flush") flush();
    else if (m.type === "say") line("say", m.text);
    else if (m.type === "you") line("you", m.text);
    else if (m.type === "note") line("note", m.text);
    else if (m.type === "state") showState(m);
  };
  ws.onclose = () => { flush(); setState("reconnecting", ""); setTimeout(connect, Math.min(5000, 500 * ++retry)); };
}
$("start").onclick = async () => {
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.resume();
  const b = ctx.createBuffer(1, 1, RATE), s = ctx.createBufferSource(); s.buffer = b; s.connect(ctx.destination); s.start();
  $("start").hidden = true; $("controls").hidden = false; $("f").hidden = false; $("viewbox").hidden = false;
  line("note", "Audio on. Keep this page open and the screen on: iOS pauses it when the screen locks.");
  wantSession = true; connect(); nextFrame();
};
$("session").onclick = () => { if (ws && ws.readyState === 1) { $("session").disabled = true;
  ws.send(JSON.stringify({type: "session", on: !running})); } };
$("live").onchange = () => { $("view").hidden = !$("live").checked; };
document.addEventListener("visibilitychange", () => { if (ctx && !document.hidden) ctx.resume(); });
$("stop").onclick = () => { flush(); if (ws && ws.readyState === 1) ws.send(JSON.stringify({type: "stop"})); };
$("mute").onclick = () => { muted = !muted; $("mute").textContent = muted ? "Unmute glasses mic" : "Mute glasses mic";
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({type: "mute", on: muted})); };
$("f").onsubmit = e => { e.preventDefault(); const v = $("t").value.trim(); if (!v || !ws || ws.readyState !== 1) return;
  flush(); ws.send(JSON.stringify({type: "text", text: v})); line("you", v); $("t").value = ""; };
</script></body></html>
"""


def lan_ip() -> str:
    """The laptop's address on the LAN (the interface that would reach the internet; no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))                                   # TEST-NET-1: routing only
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class PhoneOut:
    """A sink for the Player: write(pcm) goes to every connected page, stop() tells them to drop what is queued.
    on_control(msg) receives the page's stop / mute / text."""

    def __init__(self, port: int = 8765, host: str = "0.0.0.0", token: str | None = None, on_control=None,
                 log=print, frame=None):
        self.frame = frame                       # () -> a JPEG of what the glasses see now, or None: /frame.jpg
        self.state: str | None = None            # the last {"type": "state"} message: sent to a page as it connects
        self.token = token or secrets.token_urlsafe(8)
        self.on_control = on_control
        self.log = log
        self.clients: set = set()
        self.lock = threading.Lock()
        self.warned = False
        self.server = serve(self._client, host, port, process_request=self._page, max_size=2 ** 20,
                            compression=None)
        self.port = self.server.socket.getsockname()[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://{lan_ip() if host == '0.0.0.0' else host}:{self.port}/?k={self.token}"

    # ------------------------------------------------------------------------------------------------ http + ws
    def _authorised(self, path: str) -> bool:
        q = path.split("?", 1)[1] if "?" in path else ""
        return any(kv == f"k={self.token}" for kv in q.split("&"))

    def _page(self, connection, request):
        if not self._authorised(request.path):
            return connection.respond(HTTPStatus.FORBIDDEN, "open the URL the front end printed (it has the key)\n")
        if request.path.startswith("/ws"):
            return None                                               # the WebSocket handshake goes ahead
        if request.path.startswith("/frame.jpg"):
            try:
                jpeg = self.frame() if self.frame else None
            except Exception:                                          # noqa: BLE001: the glasses come and go
                jpeg = None
            if not jpeg:
                return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "no picture\n")
            return Response(200, "OK", Headers([("Content-Type", "image/jpeg"), ("Content-Length", str(len(jpeg))),
                                                ("Cache-Control", "no-store")]), jpeg)
        body = PAGE.encode()
        return Response(200, "OK", Headers([("Content-Type", "text/html; charset=utf-8"),
                                            ("Content-Length", str(len(body))), ("Cache-Control", "no-store")]), body)

    def _client(self, ws) -> None:
        with self.lock:
            self.clients.add(ws)
        self.log(f"page connected ({ws.remote_address[0]})")
        self.warned = False
        try:
            for msg in ws:
                if isinstance(msg, str):
                    try:
                        m = json.loads(msg)
                    except json.JSONDecodeError:
                        continue
                    if m.get("type") == "hello":
                        self.log(f"page audio at {m.get('rate')} Hz")
                        if self.state:
                            ws.send(self.state)
                    elif self.on_control:
                        self.on_control(m)
        except Exception:                                              # noqa: BLE001: a phone that went away
            pass
        finally:
            with self.lock:
                self.clients.discard(ws)
            self.log("page disconnected")

    def _broadcast(self, data) -> None:
        with self.lock:
            clients = list(self.clients)
        if not clients and isinstance(data, bytes) and not self.warned:
            self.warned = True
            self.log(f"no phone connected: open {self.url}")
        for c in clients:
            try:
                c.send(data)
            except Exception:                                          # noqa: BLE001
                pass

    # ------------------------------------------------------------------------------------------------ the sink
    def write(self, pcm: bytes) -> None:
        self._broadcast(pcm)

    def stop(self) -> None:
        self._broadcast(json.dumps({"type": "flush"}))

    def event(self, kind: str, text: str) -> None:
        self._broadcast(json.dumps({"type": kind, "text": text}))

    def set_state(self, running: bool, text: str = "", busy: str = "", recording: bool = False) -> None:
        """Tell the pages whether a session runs (their Start/End session button), with a line for the header."""
        self.state = json.dumps({"type": "state", "running": running, "text": text, "busy": busy,
                                 "recording": recording})
        self._broadcast(self.state)

    def close(self) -> None:
        self.server.shutdown()
