"""Mac end of Harambot AI mode, on the owner's ChatGPT subscription through the Codex CLI (no API key).

Two voice modes (--voice). "dictation", the default: the iPhone transcribes the operator (Apple's speech recognition)
and sends each request's text, which the bridge hands to the Codex agent as a turn; the agent's answer goes back as text
that the phone shows and reads aloud. "realtime": the phone holds a voice call, WebRTC from the iPhone to OpenAI,
negotiated here as a Codex realtime session (v3), whose voice hands each request to the agent. The Codex agent runs on
one thread per call, whose instructions are ai_harness.md and whose only
tools are the robot's (look, camera, pose, act, note_views: run through the phone, which keeps the motion lease) and
the scratch pad's (screenshot, notes_list/read/write: a folder on the Mac, ai_notes.py). No connection to the Pi or
servo bus.

  ai_bridge.py --pair          show the pairing code (also while Robot Studio runs the bridge)
  ai_bridge.py --codex-login   sign the bridge's own Codex home in with ChatGPT (opens the browser)
  ai_bridge.py --studio-info   JSON for Robot Studio's panel: pairing QR code, Codex sign-in, scratch pad
  ai_bridge.py --open-notes    open the scratch pad in Finder
"""
import argparse
import asyncio
import base64
import errno
import hashlib
import json
import re
import secrets
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from ai_notes import Notes, NotesError
from ai_planner import (CODEX_HOME, CONFIG, MOVES, STEPS, TURNS, VIEWS, VOICE, PlannerError, codex_env,
                        codex_version, find_codex, instructions, log, planner, signed_in, too_old)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hardware"))
from phone_server import credentials, receive, send  # Same TLS framing, independent certificate and token.

PORT = 8771
TURN_LIMIT = 120  # s for one request, as before
PICTURES = (*VIEWS, "frame", "pose")  # phone actions that answer with a camera picture
ACTIONS = (*PICTURES, *MOVES)         # every name the bridge may send the phone
KEEP = 24                             # recent pictures kept for screenshot(picture=key)
# pose argument -> (the phone's key, its full-scale angle in degrees, the lowest angle): the Pi takes fractions of the
# manual controls' ranges (studio_control.StandPose.AXES).
POSE = {"left_arm_lift": ("left", 135, 0), "right_arm_lift": ("right", 135, 0),
        "head_yaw": ("yaw", 60, -60), "head_pitch": ("pitch", 30, -30),
        "left_arm_forward": ("left_forward", 60, -60), "right_arm_forward": ("right_forward", 60, -60)}
CANCEL = re.compile(r"\b(stop|cancel|freeze|halt|abort|never mind|nevermind|arrête[rz]?|annule[rz]?)\b", re.I)


def setup_problem():
    """What the Mac still lacks for an AI call. Pairing works without it."""
    codex = find_codex()
    if not codex:
        return "Paired. Install the Codex CLI on the Mac."
    if problem := too_old(codex):
        return "Paired. " + problem
    if not signed_in(codex):
        return "Paired. Sign the AI bridge in to Codex: Robot Studio's Hardware tab, or ai_bridge.py --codex-login."
    return None


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value


def text(words):
    return dict(type="inputText", text=words)


def picture(jpeg, mime="image/jpeg"):
    return dict(type="inputImage", imageUrl=f"data:{mime};base64,{jpeg}")


def done(*items):
    return dict(success=True, contentItems=[text(i) if isinstance(i, str) else i for i in items])


def fail(message):
    return dict(success=False, errorMessage=message)


class Session:
    def __init__(self, reader, writer, model=None, notes=None, run=None, voice="realtime"):
        self.reader, self.writer, self.model, self.voice = reader, writer, model, voice
        self.tasks = set()      # dictated requests being handed to Codex
        self.notes = notes or Notes()
        self.run_id = run       # the phone's current run (a new one each time torque comes on), or None
        self.pictures = {}      # picture key -> JPEG (base64), the latest KEEP, for screenshot(picture=key)
        self.frames = 0         # camera and pose pictures this call, numbered for their keys
        self.state = {}
        self.serial = 0
        self.waiting = None
        self.position = 1
        self.captures = {}      # picture key -> capture id, until note_views labels it
        self.agent = None
        self.thread = None
        self.calling = False
        self.turn = None
        self.turn_deadline = 0.
        self.words = ""
        self.last_word = 0.
        self.ended = asyncio.get_running_loop().create_future()

    async def tell(self, kind, **fields):
        await send(self.writer, dict(type=kind, **fields))

    def end(self, message):
        if not self.ended.done():
            self.ended.set_exception(PlannerError(message))

    # ------------------------------------------------------------------------------------------------ phone
    async def phone(self):
        while True:
            data = await receive(self.reader, 3)
            kind = data["type"]
            if kind == "state":
                self.state = data
                await self.tell("pong", tick=data["tick"])
            elif kind == "offer":
                await self.call(data["sdp"])
            elif kind == "say":
                if not isinstance(data.get("text"), str) or not 0 < len(data["text"].strip()) <= 2000:
                    raise ValueError("Unexpected dictation")
                task = asyncio.create_task(self.say(data["text"].strip()))  # the pongs go on meanwhile
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
            elif kind == "result" and self.waiting and self.serial == data["id"] and not self.waiting.done():
                self.waiting.set_result(data)
            elif kind == "audio":
                raise PlannerError("Update the Harambot app: AI mode now talks through Codex.")
            elif kind != "result":
                raise ValueError("Unexpected phone packet")

    async def call(self, sdp):
        if self.calling or not isinstance(sdp, str) or not 0 < len(sdp) < 65536:
            raise ValueError("Unexpected call offer")
        self.calling = True
        await self.tell("status", text="Starting the voice call…")
        await self.agent.request("thread/realtime/start", {
            "threadId": self.thread, "version": "v3", "outputModality": "audio", "prompt": VOICE,
            "includeStartupContext": False, "transport": {"type": "webrtc", "sdp": sdp}})

    async def request(self, name, **params):
        """One action on the phone, which checks it again; its result, with a checked JPEG for a picture."""
        if name not in self.state.get("available", []) or name not in ACTIONS:
            raise PlannerError(f"{name} is not available now.")
        self.serial += 1
        self.waiting = asyncio.get_running_loop().create_future()
        try:
            await self.tell("action", name=name, id=self.serial, tick=self.state["tick"], **params)
            # Walking waits up to 12 s for the tap, 3 s of motion and the return to Stand.
            result = await asyncio.wait_for(self.waiting, 6 if name in PICTURES and name != "pose" else 20)
        finally:
            self.waiting = None
        if result.get("ok") is not True:
            raise PlannerError(result.get("message") or "The phone declined the action.")
        if name in PICTURES:
            image = base64.b64decode(result.get("jpeg") or "", validate=True)
            if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
                raise PlannerError("The camera did not return a usable image.")
        return result

    async def say(self, words):
        """Dictation: one request, the phone's transcript of what the operator said."""
        await self.tell("heard", text=words)
        if CANCEL.search(words):
            await self.interrupt()
            await self.tell("status", text="Task cancelled. Use Stop to release torque.")
            return
        if self.turn:
            await self.tell("status", text="Still working on the last request. Say “stop” to cancel it.")
            return
        self.turn = "starting"
        self.turn_deadline = time.monotonic() + TURN_LIMIT
        await self.tell("status", text="Codex is working…")
        try:
            started = await self.agent.request("turn/start", {"threadId": self.thread, "input": [
                {"type": "text", "text": words, "text_elements": []}]})
        except (PlannerError, TimeoutError) as exc:
            self.turn = None
            await self.tell("status", text=f"Codex couldn’t take the request: {exc}"[:200])
            return
        if self.turn == "starting":  # turn/started may already have named it, or turn/completed ended it
            self.turn = (started.get("turn") or {}).get("id") or "starting"

    async def action(self, name, **params):
        """A picture's JPEG (base64), or the phone's message."""
        result = await self.request(name, **params)
        return result["jpeg"] if name in PICTURES else result["message"]

    def keep(self, key, jpeg):
        self.captures[key] = self.serial
        self.pictures.pop(key, None)
        self.pictures[key] = jpeg
        while len(self.pictures) > KEEP:
            del self.pictures[next(iter(self.pictures))]

    # ------------------------------------------------------------------------------------------------ tools
    def situation(self):
        names = self.state.get("available", [])
        views = [v for v in VIEWS if v in names]
        moves = [m for m in MOVES if m in names]
        return (f"Robot: {self.state.get('robot', 'unknown')}. Viewpoint {self.position}. Available now: views "
                f"{', '.join(views) or 'none'}; camera {'yes' if 'frame' in names else 'no'}; pose "
                f"{'yes' if 'pose' in names else 'no'}; act {', '.join(moves) or 'nothing'}.")

    async def tool(self, call):
        name, args = call.get("tool"), call.get("arguments") or {}
        if not isinstance(args, dict):
            return fail("Arguments must be an object.")
        try:
            if name == "look":
                return await self.look(args.get("views"))
            if name == "camera":
                return await self.camera(args.get("frames", 1), args.get("interval_s", 1))
            if name == "screenshot":
                return await self.screenshot(args.get("label", ""), args.get("picture", ""),
                                             args.get("temporary", False))
            if name == "pose":
                return await self.pose(args)
            if name == "act":
                return await self.act(args.get("action"), args.get("seconds"))
            if name == "note_views":
                return await self.note(args.get("labels"), args.get("found"))
            if name == "notes_list":
                return done("Scratch pad files:\n" + self.notes.ensure().listing(captures_shown=40))
            if name == "notes_read":
                return self.notes_read(args.get("path"))
            if name == "notes_write":
                path, size = self.notes.ensure().write(args.get("path"), args.get("text"), args.get("mode", "replace"))
                return done(f"Saved {path} ({size} bytes).")
        except NotesError as exc:
            return fail(str(exc))
        except OSError as exc:
            return fail(f"The scratch pad failed: {exc.strerror or exc}.")
        return fail(f"Unknown tool {name!r}.")

    async def look(self, views):
        if not isinstance(views, list) or not views or any(v not in VIEWS for v in views):
            return dict(success=False, errorMessage="views must list camera views: " + ", ".join(VIEWS))
        views = list(dict.fromkeys(views))
        await self.tell("status", text="Scanning…" if len(views) > 1 else "Looking…")
        items = []
        for view in views:
            key = f"{self.position} · {view.replace('_', ' ')}"
            try:
                jpeg = await self.action(view)
            except PlannerError as exc:
                items.append(dict(type="inputText", text=f"{key}: no picture ({exc})"))
                continue
            self.keep(key, jpeg)
            items += [text(f"Picture {key}"), picture(jpeg)]
        await self.tell("status", text="Codex is looking…")
        items.append(text(self.situation() + " Label these pictures with note_views."))
        return dict(success=True, contentItems=items)

    async def camera(self, frames, interval):
        if type(frames) is not int or not 1 <= frames <= 4:
            return fail("frames must be 1 to 4.")
        if not is_number(interval) or not .2 <= interval <= 5:
            return fail("interval_s must be 0.2 to 5 seconds.")
        await self.tell("status", text="Watching…")
        items = []
        for n in range(frames):
            if n:
                await asyncio.sleep(interval)
            self.frames += 1
            key = f"{self.position} · camera {self.frames}"
            try:
                jpeg = await self.action("frame")
            except PlannerError as exc:
                items.append(text(f"{key}: no picture ({exc})"))
                continue
            self.keep(key, jpeg)
            items += [text(f"Picture {key}"), picture(jpeg)]
        await self.tell("status", text="Codex is looking…")
        items.append(text(self.situation() + " Label these pictures with note_views."))
        return dict(success=True, contentItems=items)

    async def screenshot(self, label, key, temporary=False):
        if not isinstance(label, str) or not isinstance(key, str) or not isinstance(temporary, bool):
            return fail("label and picture are text; temporary is true or false.")
        if key:
            jpeg = self.pictures.get(key)
            if jpeg is None:
                return fail(f"No recent picture {key!r}. Recent: {', '.join(list(self.pictures)[-8:]) or 'none'}.")
        else:
            try:
                jpeg = await self.action("frame")
            except PlannerError as exc:
                return fail(f"{exc} {self.situation()}")
        path = self.notes.ensure().capture(base64.b64decode(jpeg), label or key, temporary)
        await self.tell("status", text="Screenshot saved")
        return done(f"Saved {path} in the scratch pad.", *([] if key else ["The picture saved:", picture(jpeg)]))

    async def pose(self, args):
        unknown = set(args) - set(POSE) - {"seconds"}
        if unknown:
            return fail(f"pose takes {', '.join(POSE)} and seconds, not {', '.join(sorted(map(str, unknown)))}.")
        levels = {}
        for name, (key, full, low) in POSE.items():
            value = args.get(name, 0)
            if not is_number(value) or not low <= value <= full:
                return fail(f"{name} must be {low} to {full} degrees.")
            levels[key] = round(value / full, 4)
        seconds = args.get("seconds", 8)
        if not is_number(seconds) or not 2 <= seconds <= 30:
            return fail("seconds must be 2 to 30.")
        await self.tell("status", text="Posing…")
        self.frames += 1
        key = f"{self.position} · pose {self.frames}"
        try:
            result = await self.request("pose", pose=levels, seconds=seconds)
        except PlannerError as exc:
            return fail(f"{exc} {self.situation()}")
        self.keep(key, result["jpeg"])
        await self.tell("status", text="Codex is looking…")
        return done(result.get("message") or "Posed.", f"Picture {key}", picture(result["jpeg"]),
                    self.situation() + " Label this picture with note_views.")

    async def act(self, action, seconds=None):
        if action not in MOVES:
            return fail("Unknown action.")
        params = {}
        if seconds is not None:
            if action not in (*TURNS, *STEPS):
                return fail("seconds applies only to turns and walking.")
            if not is_number(seconds) or not .3 <= seconds <= 3:
                return fail("seconds must be 0.3 to 3.")
            params["seconds"] = seconds
        await self.tell("status", text="Waiting for your tap…" if action not in TURNS else "Turning…")
        try:
            message = await self.action(action, **params)
        except PlannerError as exc:
            return dict(success=False, errorMessage=f"{exc} {self.situation()}")
        if action in TURNS or action in STEPS:
            self.position += 1
        hint = " Look again to see the new view." if action in TURNS else ""
        # The Pi confirms acceptance. Never infer trick completion from it.
        return dict(success=True, contentItems=[dict(type="inputText", text=f"{message}{hint} {self.situation()}")])

    async def note(self, labels, found):
        if not isinstance(labels, dict) or not isinstance(found, str):
            return dict(success=False, errorMessage="labels must map picture keys to labels; found must be a key or \"\".")
        if found and found not in labels:
            return dict(success=False, errorMessage="found must be one of the labelled picture keys.")
        noted = 0
        for key, label in labels.items():
            if key in self.captures:
                await self.tell("landmark", view=key, label=str(label).strip()[:80] or "unclear",
                                id=self.captures.pop(key), found=key == found)
                noted += 1
        return dict(success=True, contentItems=[dict(type="inputText", text=f"Noted {noted} pictures.")])

    def notes_read(self, path):
        kind, data = self.notes.ensure().read(path)
        if kind == "text":
            return done(data or "(empty file)")
        return done(f"{path}:", picture(base64.b64encode(data).decode(), kind))

    async def flush(self):
        for key, ident in list(self.captures.items()):
            await self.tell("landmark", view=key, label="unlabelled", id=ident, found=False)
        self.captures.clear()

    # ------------------------------------------------------------------------------------------------ Codex
    async def notify(self, method, params):
        if params.get("threadId", self.thread) != self.thread:
            return
        if method == "thread/realtime/sdp":
            await self.tell("answer", sdp=params["sdp"])
        elif method == "thread/realtime/started":
            await self.tell("live")
        elif method == "thread/realtime/transcript/delta":
            await self.transcript(params.get("role"), params.get("delta", ""))
        elif method == "turn/started":
            self.turn = (params.get("turn") or {}).get("id")
            self.turn_deadline = time.monotonic() + TURN_LIMIT
            await self.tell("status", text="Codex is working…")
        elif method == "item/completed" and self.voice == "dictation":
            item = params.get("item") or {}
            if item.get("type") == "agentMessage" and str(item.get("text", "")).strip():
                await self.tell("speech", text=str(item["text"]).strip()[:2000])  # shown and read aloud
        elif method == "turn/completed":
            self.turn = None
            await self.flush()
            await self.tell("status", text="Listening")
        elif method == "thread/realtime/error":
            self.end(f"Voice call failed: {str(params.get('message', ''))[:160]}")
        elif method == "thread/realtime/closed":
            self.end("The voice call ended.")
        elif method == "codex/exited":
            self.end(params.get("message") or "Codex stopped. Check the Mac’s Codex installation.")

    async def transcript(self, role, delta):
        if role == "assistant":
            await self.tell("speech", text=delta)
            return
        now = time.monotonic()
        if now - self.last_word > 3:
            self.words = ""
        self.last_word = now
        self.words = (self.words + delta)[-1200:]
        await self.tell("heard", text=self.words)
        if CANCEL.search(self.words):
            self.words = ""
            await self.interrupt()
            await self.tell("status", text="Task cancelled. Use Stop to release torque.")

    async def interrupt(self):
        await self.tell("cancel")
        if self.waiting and not self.waiting.done():
            self.waiting.set_result(dict(ok=False, message="Cancelled by the user."))
        if self.turn and self.turn != "starting":
            with suppress(PlannerError, TimeoutError):
                await self.agent.request("turn/interrupt", {"threadId": self.thread, "turnId": self.turn}, timeout=5)

    async def watchdog(self):
        while True:
            await asyncio.sleep(.5)
            if self.turn and time.monotonic() > self.turn_deadline:
                await self.interrupt()
                await self.tell("status", text="Task timed out. Please try again.")
                self.turn_deadline = time.monotonic() + TURN_LIMIT

    def opening(self):
        """The agent's instructions, after emptying run/ if torque came on since the last run the bridge saw."""
        try:
            cleared = self.notes.begin_run(self.run_id)
        except OSError as exc:
            log(f"couldn't empty the scratch pad's run/: {exc}")
            cleared = False
        return instructions(self.notes, cleared, self.voice)

    async def run(self):
        async with planner(self.notify, self.tool) as agent:
            self.agent = agent
            self.thread = await agent.start_thread(self.opening(), self.model, agent.cwd)
            await self.tell("ready", voice=self.voice)
            if self.voice == "dictation":  # no call to set up: the phone listens itself
                await self.tell("live")
            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(self.phone())
                    group.create_task(self.watchdog())
                    await self.ended
            finally:
                for task in list(self.tasks):
                    task.cancel()
                if self.calling:
                    with suppress(PlannerError, TimeoutError, OSError):
                        await agent.request("thread/realtime/stop", {"threadId": self.thread}, timeout=3)


class Bridge:
    def __init__(self, secret, model=None, notes=None, voice="dictation"):
        self.secret, self.model, self.notes, self.voice = secret, model, notes or Notes(), voice
        self.busy = False

    async def handle(self, reader, writer):
        try:
            auth = await receive(reader, 5)
            if auth.get("type") != "ai" or not secrets.compare_digest(
                    base64.b64decode(auth["token"], validate=True), self.secret):
                await send(writer, dict(type="error", text="Mac pairing refused. Pair again."))
                return
            if auth.get("notice") is True:  # the phone just turned torque on: a new run, no call
                try:
                    if self.notes.begin_run(auth.get("run")):
                        log("torque came on: the scratch pad's run/ is emptied for the new run")
                except OSError as exc:
                    log(f"couldn't empty the scratch pad's run/: {exc}")
                await send(writer, dict(type="ok"))
                return
            # Only a paired phone learns what the Mac is missing.
            if problem := setup_problem():
                await send(writer, dict(type="error", text=problem))
                return
            if self.busy:
                await send(writer, dict(type="error", text="Another AI call is active."))
                return
            self.busy = True
            try:
                await Session(reader, writer, self.model, self.notes, auth.get("run"), self.voice).run()
            finally:
                self.busy = False
        except BaseException as exc:  # noqa: BLE001  the phone hears why; the bridge keeps listening
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            errors = exc.exceptions if isinstance(exc, BaseExceptionGroup) else [exc]
            known = next((e for e in errors if isinstance(e, PlannerError)), None)
            with suppress(Exception):
                await send(writer, dict(type="error", text=str(known) if known else "AI call ended. Check the Mac and network."))
        finally:
            writer.close()


# ---------------------------------------------------------------------------------------------- pairing, Studio
def pairing_code():
    _, pin, secret = credentials(CONFIG, create=True)
    return base64.b64encode(pin + secret).decode()


def mac_host():
    return subprocess.check_output(["scutil", "--get", "LocalHostName"], text=True).strip() + ".local"


def qr_modules(code):
    """The pairing code's QR modules ("0"/"1" rows), drawn by macOS (PairingQR.swift); cached beside the secret."""
    cache = CONFIG / "pairing-qr.json"
    key = hashlib.sha256(code.encode()).hexdigest()
    with suppress(OSError, ValueError, KeyError):
        stored = json.loads(cache.read_text())
        if stored["key"] == key:
            return stored["modules"]
    out = subprocess.run(["swift", str(HERE / "PairingQR.swift"), "--modules"], input=code + "\n", text=True,
                         capture_output=True, check=True, timeout=120).stdout
    modules = json.loads(out)
    cache.write_text(json.dumps({"key": key, "modules": modules}))
    cache.chmod(0o600)
    return modules


def studio_info():
    code = pairing_code()
    host = mac_host()
    codex = find_codex()
    old = too_old(codex) if codex else None
    ready = bool(codex) and not old and signed_in(codex)
    version = ".".join(map(str, codex_version(codex) or ())) if codex else ""
    if not codex:
        account = "Codex CLI not found on this Mac."
    elif old:
        account = old
    elif ready:
        account = f"Codex {version}: signed in with ChatGPT (the bridge’s own sign-in)."
    else:
        account = f"Codex {version}: not signed in. AI calls need it."
    actions = [] if ready or not codex or old else [
        dict(id="codex-login", label="Sign in to Codex", args=["--codex-login"])]
    if ready:
        actions.append(dict(id="codex-logout", label="Sign out of Codex", args=["--codex-logout"]))
    actions.append(dict(id="open-notes", label="Open scratch pad", args=["--open-notes"]))
    notes = Notes().root
    shown = "~/" + str(notes.relative_to(Path.home())) if notes.is_relative_to(Path.home()) else str(notes)
    return {"title": "AI mode",
            "lines": [f"In the Harambot app: AI → Pair Mac, host {host}, then scan this code.", account,
                      f"Scratch pad (the agent's notes, maps and screenshots): {shown}. Its run/ folder is "
                      "temporary: emptied whenever torque comes on."],
            "qr": {"modules": qr_modules(code), "caption": "Mac pairing code. Keep it private."},
            "copy": {"label": "Copy code", "text": code},
            "actions": actions}


def codex_login(logout=False):
    codex = find_codex()
    if not codex:
        sys.exit("Install the Codex CLI first.")
    sys.exit(subprocess.run([codex, "logout" if logout else "login"], env=codex_env(codex)).returncode)


async def serve(args):
    tls, pin, secret = credentials(CONFIG, create=True)
    bridge = Bridge(secret, args.model, voice=args.voice)
    if args.pair:
        print(f"Pair the AI Mac in Harambot using {mac_host()}", flush=True)
        subprocess.run(["swift", str(HERE / "PairingQR.swift"), "ai"],
                       input=base64.b64encode(pin + secret) + b"\n", check=True)
    try:
        server = await asyncio.start_server(bridge.handle, args.bind, PORT, ssl=tls, ssl_handshake_timeout=5,
                                            limit=1 << 20)
    except OSError as exc:
        if args.pair and exc.errno == errno.EADDRINUSE:
            # Robot Studio starts the bridge ([[studio.services]] in robot.toml); it shares these credentials.
            print(f"A bridge is already listening on port {PORT} (Robot Studio starts one). Pair with the code above.",
                  flush=True)
            return
        raise
    print(f"Harambot AI listening on port {PORT}. Control-C to quit.", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--model", help="Codex model for the agent (default: Codex's own)")
    parser.add_argument("--voice", choices=("dictation", "realtime"), default="dictation",
                        help="dictation: the iPhone transcribes and reads answers aloud (default); realtime: the "
                             "Codex realtime voice over WebRTC")
    parser.add_argument("--pair", action="store_true", help="Display the private Mac pairing code locally.")
    parser.add_argument("--codex-login", action="store_true", help="Sign the bridge's Codex home in with ChatGPT.")
    parser.add_argument("--codex-logout", action="store_true", help="Sign the bridge's Codex home out.")
    parser.add_argument("--studio-info", action="store_true", help="Print Robot Studio's panel as JSON.")
    parser.add_argument("--open-notes", action="store_true", help="Open the scratch pad in Finder.")
    args = parser.parse_args()
    if args.open_notes:
        sys.exit(subprocess.run(["open", str(Notes().ensure().root)]).returncode)
    if args.codex_login or args.codex_logout:
        codex_login(logout=args.codex_logout)
    if args.studio_info:
        print(json.dumps(studio_info()))
        sys.exit()
    # Pair and listen anyway: the phone's AI call reports what is missing.
    if problem := setup_problem():
        print("Warning: " + problem.removeprefix("Paired. "), file=sys.stderr, flush=True)
    print(f"Codex home for the agent: {CODEX_HOME}. Scratch pad: {Notes().root}", flush=True)
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass
