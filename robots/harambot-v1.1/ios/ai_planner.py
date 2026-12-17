"""Harambot's Codex agent: one private, ephemeral Codex app-server thread per AI call, on the owner's ChatGPT
subscription through the Codex CLI (its own sign-in in CODEX_HOME, apart from ~/.codex). The voice call is a Codex
realtime session on the same thread: it hands each request to this agent, whose only tools are the robot's and
a scratch pad of notes (ai_notes.py). Its instructions are ai_harness.md, read at the start of every call."""
import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
from contextlib import asynccontextmanager, suppress
from pathlib import Path

VIEWS = ("front", "left", "lower_left", "down", "lower_right", "right", "up")
SCAN = VIEWS[1:6]
TURNS = ("turn_left", "turn_right")
STEPS = ("forward", "backward", "step_left", "step_right")
POLICIES = ("stand", "sit", "wave", "fours", "dance", "chest_beat", "pushup", "kick",
            "somersault", "reverse_somersault", "reverse_somersault_monkey")
MOVES = (*TURNS, *STEPS, *POLICIES)
ACTIONS = (*VIEWS, *MOVES)

CONFIG = Path.home() / ".config" / "harambot-ai"
CODEX_HOME = CONFIG / "codex"
CODEX_LOG = CONFIG / "codex-app-server.log"  # the last call's Codex errors and warnings (private, rewritten per call)
CODEX_CONFIG = """# Harambot AI bridge's own Codex home (ios/ai_bridge.py), apart from ~/.codex: its sign-in only.
# In auth.json here, not the keychain: the bridge checks for that file, and HOME points here while Codex runs.
cli_auth_credentials_store = "file"

[history]
persistence = "none"

[features]
memories = false
hooks = false
"""
FEATURES_OFF = ("shell_tool", "apps", "multi_agent", "plugins", "remote_plugin", "hooks", "memories")

HARNESS = Path(__file__).resolve().with_name("ai_harness.md")  # the agent's instructions, read at every call

VOICE = """You are Harambot, a small robot monkey, speaking through an iPhone. Reply briefly in the user's language.
Hand every request to see, watch, search, map, remember, look up notes, take a screenshot, move the head or arms, step,
turn or do a trick to Codex at once: Codex holds the camera, the robot and a scratch pad of notes on the Mac. Never guess
what can be seen or claim a movement without Codex's result. Let the user finish. Acknowledge once while Codex works and
report its result in the user's language. Head and arm poses and turns in place are automatic in Stand; steps and
tricks need a tap on the phone; you cannot enable power. If asked to stop, say the task is cancelled and hand nothing
new to Codex. Never claim torque is off: only the phone's red Stop button releases torque."""


# How the operator's words reach the agent, and its answers reach them: ai_bridge.py --voice.
VOICE_MODES = {
    "dictation": "Voice mode: dictation. The iPhone transcribes the operator's speech and sends you the text: expect "
                 "recognition mistakes, and ask when a request is unclear. The phone shows your answer and reads it "
                 "aloud with its own voice: answer in the operator's language.",
    "realtime": "Voice mode: realtime. A voice assistant on the iPhone hears the operator and hands you their requests; "
                "it speaks your answer to them in their language. Answer in English.",
}


def number(low, high, about):
    return {"type": "number", "minimum": low, "maximum": high, "description": about}


def schema(properties, required=()):
    return {"type": "object", "additionalProperties": False, "required": list(required), "properties": properties}


PATH = {"type": "string", "description": "Relative to the scratch pad, such as MEMORY.md or maps/kitchen.md."}
TOOLS = [
    {"type": "function", "name": "look",
     "description": "Point the head and take a fresh picture per view, in order. Returns the pictures with their keys.",
     "inputSchema": schema({"views": {"type": "array", "minItems": 1, "maxItems": len(VIEWS),
                                      "items": {"type": "string", "enum": list(VIEWS)}}}, ["views"])},
    {"type": "function", "name": "camera",
     "description": "The live camera now, without moving the head or arms: 1 to 4 frames, interval_s apart.",
     "inputSchema": schema({"frames": {"type": "integer", "minimum": 1, "maximum": 4},
                            "interval_s": number(.2, 5, "Seconds between frames (default 1).")})},
    {"type": "function", "name": "screenshot",
     "description": "Save a camera picture as a JPEG in the scratch pad's captures/ and return its path: an earlier "
                    "picture by its key, else a fresh frame.",
     "inputSchema": schema({"label": {"type": "string", "maxLength": 60, "description": "A few words for the name."},
                            "picture": {"type": "string", "description": "A key from look, camera or pose."},
                            "temporary": {"type": "boolean", "description": "Save in run/captures/, emptied when "
                                                                            "torque next comes on (default false)."}})},
    {"type": "function", "name": "pose",
     "description": "In Stand: move the head and arms, in degrees, hold for seconds, then back to neutral; returns a "
                    "picture once they have moved. Left out means neutral. A turn, step or trick ends it.",
     "inputSchema": schema({
         "head_yaw": number(-60, 60, "Positive turns the head to the robot's left."),
         "head_pitch": number(-30, 30, "Positive looks down."),
         "left_arm_lift": number(0, 135, "Out to the side and up; 0 hangs down."),
         "right_arm_lift": number(0, 135, "Out to the side and up; 0 hangs down."),
         "left_arm_forward": number(-60, 60, "Positive swings forward."),
         "right_arm_forward": number(-60, 60, "Positive swings forward."),
         "seconds": number(2, 30, "How long to hold (default 8).")})},
    {"type": "function", "name": "act",
     "description": "Turn in place, walk briefly, or run a trick. Walking and tricks need the operator's tap.",
     "inputSchema": schema({"action": {"type": "string", "enum": list(MOVES)},
                            "seconds": number(.3, 3, "Turns and walking only: how long (default 0.95 for a turn, "
                                                     "0.55 for walking).")}, ["action"])},
    {"type": "function", "name": "note_views",
     "description": "Label the pictures just taken for the phone's map; found names the picture showing the target.",
     "inputSchema": schema({"labels": {"type": "object", "additionalProperties": {"type": "string"}},
                            "found": {"type": "string"}}, ["labels", "found"])},
    {"type": "function", "name": "notes_list", "description": "List the files in the scratch pad.",
     "inputSchema": schema({})},
    {"type": "function", "name": "notes_read",
     "description": "Read a text file or a picture from the scratch pad.",
     "inputSchema": schema({"path": PATH}, ["path"])},
    {"type": "function", "name": "notes_write",
     "description": "Write a text file in the scratch pad (.md, .txt, .json, .csv, .yaml, .svg), replacing it or "
                    "appending to it. Folders are made as needed.",
     "inputSchema": schema({"path": PATH, "text": {"type": "string"},
                            "mode": {"type": "string", "enum": ["replace", "append"]}}, ["path", "text"])},
]


def instructions(notes, cleared=False, voice="realtime"):
    """The agent's base instructions: the harness file (comments dropped) and what the scratch pad holds now."""
    try:
        harness = HARNESS.read_text(encoding="utf-8")
    except OSError as exc:
        raise PlannerError(f"The agent harness is missing on the Mac: {HARNESS}") from exc
    return "\n\n".join([re.sub(r"<!--.*?-->\s*", "", harness, flags=re.S).strip(), VOICE_MODES[voice],
                        notes.summary(cleared)])


class PlannerError(Exception):
    pass


def log(message):
    """To the bridge's stderr: Robot Studio's log when Studio runs the bridge."""
    print(f"AI bridge: {message}", file=sys.stderr, flush=True)


def last_log_line():
    with suppress(OSError):
        lines = [line.strip() for line in CODEX_LOG.read_text(errors="replace").splitlines() if line.strip()]
        return lines[-1][-200:] if lines else ""
    return ""


MIN_CODEX = (0, 177)  # the oldest Codex CLI tried with AI mode: realtime v3 over WebRTC, dynamic tools, its flags


def codex_version(codex):
    """(major, minor, patch) from `codex --version`, or None."""
    try:
        out = subprocess.run([codex, "--version"], capture_output=True, text=True, timeout=10,
                             stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
    return tuple(map(int, found.groups())) if found else None


def find_codex(candidates=None):
    """The newest Codex CLI on this Mac. A Mac can hold several (the standalone installer's ~/.local/bin, Homebrew),
    and Robot Studio's launchd PATH puts Homebrew first, where an old copy may linger."""
    found = {}
    if candidates is None:
        candidates = (shutil.which("codex"), Path.home() / ".local/bin/codex", "/opt/homebrew/bin/codex",
                      "/usr/local/bin/codex")
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            found.setdefault(os.path.realpath(candidate), str(candidate))
    ranked = sorted(((codex_version(path) or (-1,), path) for path in found.values()), reverse=True)
    return ranked[0][1] if ranked else None


def too_old(codex):
    """Why this Codex CLI can't run AI mode, or None."""
    version = codex_version(codex)
    if version is None or version[:2] < MIN_CODEX:
        have = ".".join(map(str, version)) if version else "of unknown version"
        return (f"The Codex CLI on the Mac ({codex}, {have}) is too old for AI mode: update it to "
                f"{'.'.join(map(str, MIN_CODEX))} or newer.")
    return None


def known_features(codex):
    """The feature flags this Codex knows (`codex features list`); passing an unknown one stops it."""
    try:
        out = subprocess.run([codex, "features", "list"], capture_output=True, text=True, timeout=20,
                             env=codex_env(codex), stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {line.split()[0] for line in out.splitlines() if line.strip()}


def codex_env(codex):
    CODEX_HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = CODEX_HOME / "config.toml"
    if not config.exists():
        config.write_text(CODEX_CONFIG)
    path = os.pathsep.join(dict.fromkeys([str(Path(codex).parent), *os.environ.get("PATH", "").split(os.pathsep)]))
    # HOME too, so nothing of the owner's (~/.codex, ~/.agents) is read.
    return {"PATH": path, "HOME": str(CODEX_HOME), "CODEX_HOME": str(CODEX_HOME), "LANG": "en_US.UTF-8",
            "RUST_LOG": "warn"}


def signed_in(codex):
    """Whether the bridge's own Codex home holds a ChatGPT sign-in (`codex login status`)."""
    if not (CODEX_HOME / "auth.json").exists():
        return False
    try:
        result = subprocess.run([codex, "login", "status"], env=codex_env(codex), capture_output=True, text=True,
                                timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and "ChatGPT" in result.stdout + result.stderr


class Codex:
    """JSON-RPC with `codex app-server` over stdio. Notifications go to `notify(method, params)`; the robot tools'
    calls (item/tool/call) to `tool(params) -> result`, each in its own task. Other server requests are refused."""
    def __init__(self, process, notify, tool):
        self.process, self.notify, self.tool = process, notify, tool
        self.sequence = 0
        self.pending = {}
        self.tasks = set()
        self.reader = asyncio.create_task(self.read())

    async def write(self, event):
        self.process.stdin.write(json.dumps(event).encode() + b"\n")
        await self.process.stdin.drain()

    async def request(self, method, params, timeout=30):
        self.sequence += 1
        future = asyncio.get_running_loop().create_future()
        self.pending[self.sequence] = future
        await self.write(dict(id=self.sequence, method=method, params=params))
        reply = await asyncio.wait_for(future, timeout)
        if "error" in reply:
            message = reply["error"].get("message", "") if isinstance(reply["error"], dict) else str(reply["error"])
            raise PlannerError(f"Codex rejected {method}: {message[:160]}")
        return reply.get("result") or {}

    async def read(self):
        """Until Codex closes its output. An event the bridge fails on is logged and skipped, so one bad event never
        ends the call; "codex/exited" then says why Codex went: its exit code and last logged line."""
        reason = None
        try:
            while line := await self.process.stdout.readline():
                try:
                    event = json.loads(line)
                except ValueError:
                    log(f"Codex printed a line that is not JSON: {line[:200]!r}")
                    continue
                if "method" not in event:
                    if (future := self.pending.pop(event.get("id"), None)) and not future.done():
                        future.set_result(event)
                elif "id" in event:
                    task = asyncio.create_task(self.answer(event))
                    self.tasks.add(task)
                    task.add_done_callback(self.tasks.discard)
                else:
                    try:
                        await self.notify(event["method"], event.get("params") or {})
                    except Exception:  # noqa: BLE001  logged; the call goes on
                        log(f"failed on Codex event {event.get('method')!r}:\n{traceback.format_exc()}")
        except asyncio.CancelledError:
            reason = ""  # the bridge closed Codex: nothing to report
            raise
        except Exception as exc:  # noqa: BLE001  e.g. an event over the stream limit
            reason = f"The bridge lost Codex's output ({type(exc).__name__}: {str(exc)[:120]})."
            log(f"{reason}\n{traceback.format_exc()}")
        finally:
            if reason is None:
                code = None
                with suppress(Exception):
                    code = await asyncio.wait_for(asyncio.shield(self.process.wait()), 2)
                detail = last_log_line()
                reason = (f"Codex stopped (exit code {code})" + (f": {detail}" if detail else ".") +
                          f" Its log: {CODEX_LOG}")
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(PlannerError(reason or "Codex closed."))
            if reason:
                log(reason)
                with suppress(Exception):
                    await self.notify("codex/exited", {"message": reason})

    async def answer(self, event):
        if event["method"] != "item/tool/call":
            await self.write(dict(id=event["id"], error=dict(code=-32601, message="Not supported by Harambot")))
            return
        try:
            result = await self.tool(event["params"])
        except asyncio.CancelledError:
            result = dict(success=False, errorMessage="Cancelled.")
        except Exception as exc:  # noqa: BLE001  the agent hears why, the call goes on
            result = dict(success=False, errorMessage=str(exc) if isinstance(exc, PlannerError) else "Tool failed.")
        with suppress(OSError, RuntimeError):
            await self.write(dict(id=event["id"], result=result))

    async def start_thread(self, instructions, model=None, cwd="."):
        await self.request("initialize", {"clientInfo": {"name": "harambot", "version": "2.0"},
                                          "capabilities": {"experimentalApi": True, "requestAttestation": False}})
        await self.write({"method": "initialized"})
        params = {"cwd": cwd, "ephemeral": True, "sandbox": "read-only", "approvalPolicy": "never",
                  "environments": [], "baseInstructions": instructions, "dynamicTools": TOOLS,
                  "config": {"model_reasoning_effort": "low"}}
        if model:
            params["model"] = model
        return (await self.request("thread/start", params))["thread"]["id"]

    async def close(self):
        self.reader.cancel()
        for task in list(self.tasks):
            task.cancel()
        await asyncio.gather(self.reader, *self.tasks, return_exceptions=True)


@asynccontextmanager
async def planner(notify, tool):
    codex = find_codex()
    if not codex:
        raise PlannerError("Install the Codex CLI on the Mac.")
    if problem := too_old(codex):
        raise PlannerError(problem)
    features = known_features(codex)
    with tempfile.TemporaryDirectory(prefix="harambot-") as directory:
        CONFIG.mkdir(mode=0o700, parents=True, exist_ok=True)
        errors = os.open(CODEX_LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        args = [codex, "app-server"]
        for feature in FEATURES_OFF:
            if feature in features:
                args += ["--disable", feature]
        if "skip_host_skill_discovery" in features:  # HOME is the bridge's own Codex home either way
            args += ["--enable", "skip_host_skill_discovery"]
        try:
            process = await asyncio.create_subprocess_exec(
                *args, cwd=directory, env=codex_env(codex),
                start_new_session=True, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=errors, limit=32 << 20)
        finally:
            os.close(errors)  # Codex keeps its own copy
        client = Codex(process, notify, tool)
        client.cwd = directory
        try:
            yield client
        finally:
            await client.close()
            with suppress(OSError):
                process.stdin.close()
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 2)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
