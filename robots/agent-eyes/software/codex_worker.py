"""Codex as the voice agent's hands on this Mac: agent_eyes_realtime.py hands it work tasks (--api live or realtime
with the page; docs/realtime.md, "Codex").

One Codex conversation per program: the first task runs `codex exec`, every later one `codex exec resume <thread>`,
so a follow-up ("now also ...") has the earlier work in mind. Tasks run one at a time, in order; each returns at
once and reports through callbacks: on_progress(text) for what Codex is doing (its messages and the commands it
runs, read from `--json` events), on_done(job) with its last message. Codex keeps the user's own configuration
(model, sandbox, approvals: ~/.codex/config.toml) unless --codex-sandbox / --codex-model say otherwise, and gets
the glasses as an MCP server (agent_eyes_bridge.py), so it can look for itself.

The binary: the ChatGPT app ships a current one (found first); the `codex` on PATH may be too old for the account's
models (2026-11-19: 0.142.0 answered "requires a newer version of Codex", the app's 0.163 worked).
"""

from __future__ import annotations

import collections
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

APP_CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"

BRIEF = """You are working for a person who is talking to a voice assistant in camera glasses; their hands are busy \
and they hear your answer read aloud. Do the task below on this machine. If it is ambiguous, choose the sensible \
reading and say which. Do not ask questions unless you cannot proceed. Finish with a summary for reading aloud: at \
most three short plain sentences, no lists, no markdown, no file contents: what you did, the result (numbers, names, \
paths they need), and anything they must decide.{eyes}

Task: {task}"""
EYES = (" You can see what they see through the agent_eyes tools (look; look with detail='full' for small print), "
        "if the task needs it.")


def find_codex(explicit: str | None = None) -> str | None:
    for c in (explicit, APP_CODEX, shutil.which("codex")):
        if c and os.path.exists(c):
            return c
    return None


class Codex:
    def __init__(self, cwd: Path, folder: Path, on_progress, on_done, binary: str | None = None,
                 model: str | None = None, sandbox: str | None = None, glasses: str | None = None, log=print):
        self.bin = find_codex(binary)
        self.cwd, self.folder = Path(cwd).expanduser().resolve(), Path(folder)
        self.on_progress, self.on_done, self.log = on_progress, on_done, log
        self.model, self.sandbox, self.glasses = model, sandbox, glasses
        self.thread: str | None = None
        self.queue: collections.deque = collections.deque()
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.job: dict | None = None                 # the one running
        self.jobs: list[dict] = []
        self.n = 0

    # ------------------------------------------------------------------------------------------------ the tools
    def start(self, task: str, images: list[str] | None = None, *, on_done=None) -> dict:
        if not self.bin:
            return {"error": "Codex is not installed on this Mac (the ChatGPT app ships it; or npm i -g @openai/codex)"}
        if not task.strip():
            return {"error": "no task given"}
        with self.lock:
            self.n += 1
            job = {"id": f"c{self.n}", "task": task, "images": [i for i in (images or []) if os.path.exists(i)],
                   "state": "queued", "t0": time.time(), "last": "", "output": "", "on_done": on_done}
            self.jobs.append(job)
            self.queue.append(job)
            waiting = len(self.queue) - 1 + (1 if self.job else 0)
            if not self.job:
                self.job = self.queue.popleft()
                threading.Thread(target=self._run, args=(self.job,), daemon=True).start()
        return {"ok": True, "job": job["id"], "state": "started" if not waiting else f"queued behind {waiting}",
                "note": "the result arrives as a message when Codex has finished; say only that it is under way"}

    def status(self) -> dict:
        with self.lock:
            return {"jobs": [{"job": j["id"], "state": j["state"], "task": j["task"][:120],
                              "seconds": round((j.get("t1") or time.time()) - j["t0"]),
                              "doing": j["last"][:160]} for j in self.jobs[-5:]]}

    def cancel(self) -> dict:
        with self.lock:
            n = len(self.queue)
            self.queue.clear()
            job, proc = self.job, self.proc
        if job and proc and proc.poll() is None:
            job["state"] = "cancelled"
            proc.terminate()
            return {"ok": True, "cancelled": job["id"], "dropped_from_queue": n}
        return {"ok": True, "cancelled": None, "dropped_from_queue": n}

    # ------------------------------------------------------------------------------------------------ one task
    def command(self, job: dict) -> list[str]:
        cmd = [self.bin, "exec"] + (["resume", self.thread] if self.thread else [])
        cmd += ["--json", "--skip-git-repo-check"]
        if self.model:
            cmd += ["-m", self.model]
        if self.sandbox:
            cmd += ["-c", f'sandbox_mode="{self.sandbox}"']
        if self.glasses:                                              # the glasses, for Codex to look through
            bridge = str(Path(__file__).resolve().parent / "agent_eyes_bridge.py")
            cmd += ["-c", f'mcp_servers.agent_eyes.command="{sys.executable}"',
                    "-c", f"mcp_servers.agent_eyes.args={json.dumps([bridge, '--glasses', self.glasses])}"]
        for i in job["images"]:
            cmd += ["-i", i]
        return cmd + [BRIEF.format(task=job["task"], eyes=EYES if self.glasses else "")]

    def _run(self, job: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        out_file = self.folder / f"codex-{job['id']}.jsonl"
        job["state"], job["file"] = "running", str(out_file)
        self.log(f"[codex {job['id']}] {job['task'][:160]}")
        try:
            self.proc = subprocess.Popen(self.command(job), cwd=self.cwd, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            with open(out_file, "w") as f:
                for line in self.proc.stdout:
                    f.write(line)
                    try:
                        self._event(job, json.loads(line))
                    except ValueError:
                        pass
            self.proc.wait()
        except Exception as e:                                         # noqa: BLE001
            job["error"] = str(e)
        job["t1"] = time.time()
        if job["state"] == "running":
            job["state"] = "failed" if job.get("error") or not job["output"] else "done"
        if job["state"] == "failed" and not job["output"]:
            job["output"] = f"Codex failed: {job.get('error', 'no answer')}"
        self.log(f"[codex {job['id']}] {job['state']} after {job['t1'] - job['t0']:.0f} s: {job['output'][:300]}")
        try:
            (job.pop("on_done", None) or self.on_done)(job)
        finally:
            with self.lock:
                self.job = self.queue.popleft() if self.queue else None
                nxt = self.job
            if nxt:
                threading.Thread(target=self._run, args=(nxt,), daemon=True).start()

    def _event(self, job: dict, e: dict) -> None:
        t = e.get("type", "")
        if t == "thread.started":
            self.thread = e.get("thread_id") or self.thread
        elif t in ("item.started", "item.completed"):
            item = e.get("item") or {}
            kind = item.get("type")
            if kind == "agent_message" and t == "item.completed":
                job["output"] = item.get("text", "")                  # the last one is the summary
                self._progress(job, item.get("text", ""))
            elif kind == "command_execution" and t == "item.started":
                self._progress(job, "runs: " + str(item.get("command", ""))[:140])
            elif kind == "error" and "metadata" not in str(item.get("message", "")):
                job["error"] = item.get("message", "")
            elif kind in ("file_change", "mcp_tool_call", "web_search") and t == "item.started":
                self._progress(job, {"file_change": "edits files", "web_search": "searches the web"}.get(
                    kind, f"uses {item.get('server', '')}.{item.get('tool', '')}"))
        elif t in ("error", "turn.failed"):
            msg = e.get("message") or (e.get("error") or {}).get("message") or ""
            job["error"] = str(msg)[:400]
        elif t == "turn.completed":
            job["usage"] = e.get("usage")

    def _progress(self, job: dict, text: str) -> None:
        job["last"] = text
        try:
            self.on_progress(job, text)
        except Exception:                                              # noqa: BLE001
            pass


CODEX_TOOLS = [
    {"type": "function", "name": "codex",
     "description": "Hand a work task to Codex, a coding agent on this Mac with a shell and the user's files: write "
                    "or change code, run programs and tests, read and edit documents and data, search the project, "
                    "look things up. Returns at once; the result arrives later as a message (seconds to minutes). "
                    "Later tasks go to the same Codex conversation, which remembers the earlier ones, so a follow-up "
                    "can be short. Codex cannot hear the conversation: put what it needs in the task, and pass "
                    "saved picture paths in `images`.",
     "parameters": {"type": "object", "properties": {"task": {"type": "string"},
                                                     "images": {"type": "array", "items": {"type": "string"}}},
                    "required": ["task"]}},
    {"type": "function", "name": "codex_status",
     "description": "What Codex is doing: its tasks, running or finished, their age and latest step.",
     "parameters": {"type": "object", "properties": {}}},
    {"type": "function", "name": "codex_cancel", "description": "Stop the Codex task that is running and drop the "
     "ones waiting.", "parameters": {"type": "object", "properties": {}}},
]
