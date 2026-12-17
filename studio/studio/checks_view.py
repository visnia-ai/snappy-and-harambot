"""The Checks tab: a robot's latest design-check report (checks.run's report.json), its pictures, and re-runs.

The report lives where the design's checks write it (DesignInputs.out_dir, e.g. robots/crab-bot/out_mini/checks):
robot.toml's [studio] checks if it says, else the newest out*/checks/report.json in the design folder. Nothing here
imports the checks (they pull in OpenCascade): a re-run is `python -m checks.run <design> --quick [--only <check>]`
in its own process, whose output the tab shows live.

A run with --only rewrites report.json with those checks alone. So the results of checks a later run did not make
are kept in studio-latest.json beside the report (each with the time of its run) and returned as `earlier`.

Findings are passed on as the checks write them: check, part, message, severity (fail, warn, info), value, and where
the checks know it, a location: `link` and `point` ([x, y, z] mm in that link's frame), or `frame: "world"` with
`point` in world mm at the home pose. The browser finds the part and draws the point (web/src/checks.ts).
"""

from __future__ import annotations

import ast
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from studio.robot import REPO

PICTURE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
                 ".gif": "image/gif", ".webp": "image/webp"}
ARCHIVE = "studio-latest.json"


def check_names(run_py: Path = REPO / "checks" / "run.py") -> list[str]:
    """The checks checks.run knows (its CHECKS tuple), read from its source without importing it."""
    try:
        tree = ast.parse(run_py.read_text())
    except (OSError, SyntaxError):
        return []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CHECKS" for t in node.targets):
            try:
                return [str(x) for x in ast.literal_eval(node.value)]
            except ValueError:
                return []
    return []


class ChecksJob:
    """One `checks.run` process with its output kept in memory (the last lines)."""

    def __init__(self, cmd: list[str], cwd: Path, only: list[str] | None):
        self.cmd, self.only = cmd, only
        self.lines: deque[str] = deque(maxlen=600)
        self.started = time.time()
        self.ended: float | None = None
        self.proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     bufsize=1, start_new_session=True,
                                     env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))
        self.proc.wait()
        self.ended = time.time()

    @property
    def running(self) -> bool:
        return self.proc.poll() is None or self._reader.is_alive()

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass

    def status(self) -> dict:
        running = self.running
        rc = None if running else self.proc.returncode
        shown = ["python", *(c for c in self.cmd[1:] if c != "-u")]  # the interpreter's path says nothing
        return {"running": running, "only": self.only, "command": " ".join(shown), "started": self.started,
                "ended": self.ended, "returncode": rc, "pid": self.proc.pid,
                # checks.run exits 1 when a check it ran fails: the run itself worked
                "outcome": None if running else "passed" if rc == 0 else "failures" if rc == 1 else "error",
                "log": "\n".join(self.lines)}


class ChecksStore:
    """One robot's checks: the report, its pictures, and a re-run job (one at a time)."""

    def __init__(self, entry: dict, root: Path = REPO, runner: list[str] | None = None):
        """`entry` is the robot's registry entry (studio.robot.discover_robots). `runner` replaces
        [python, -u, -m, checks.run] (tests)."""
        self.root = root
        self.design = root / entry["design"] if entry.get("design") else None
        self.hint = root / entry["checks"] if entry.get("checks") else None
        self.runner = runner or [sys.executable, "-u", "-m", "checks.run"]
        self.job: ChecksJob | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------------------------ where
    def checks_dir(self) -> Path | None:
        """Where report.json is: robot.toml's, else the newest out*/checks with a report in the design folder."""
        if self.hint is not None:
            return self.hint
        if self.design is None:
            return None
        found = [p.parent for p in self.design.glob("out*/checks/report.json")]
        if found:
            return max(found, key=lambda d: (d / "report.json").stat().st_mtime)
        return None

    def _rel(self, p: Path | None) -> str | None:
        if p is None:
            return None
        return p.relative_to(self.root).as_posix() if p.is_relative_to(self.root) else str(p)

    # ------------------------------------------------------------------------------------------ report
    def state(self) -> dict:
        """Everything the tab shows: the report (or None), earlier results of checks it did not run, pictures, the
        re-run job, and which checks exist."""
        d = self.checks_dir()
        report, error, earlier = None, None, {}
        path = d / "report.json" if d else None
        if path is not None and path.exists():
            try:   # NaN/Infinity (reports written before checks.run wrote strict JSON) become null
                report = json.loads(path.read_text(), parse_constant=lambda _: None)
            except (OSError, ValueError) as e:  # mid-write: the next poll gets it
                error = f"could not read {self._rel(path)}: {e}"
        if report is not None:
            report = self._normalise(report)
            earlier = self._archive(d, report, path.stat().st_mtime)
        return {"available": self.design is not None, "design": self._rel(self.design), "dir": self._rel(d),
                "report": report, "error": error, "earlier": earlier, "pictures": self.pictures(),
                "job": self.job.status() if self.job else None, "names": check_names(self.root / "checks" / "run.py"),
                "mtime": path.stat().st_mtime if path is not None and path.exists() else None}

    @staticmethod
    def _normalise(report: dict) -> dict:
        """Give every finding an id ("<check>:<n>") and every result its counts by severity."""
        for check, r in (report.get("results") or {}).items():
            counts = {"fail": 0, "warn": 0, "info": 0}
            for i, f in enumerate(r.get("findings") or []):
                f.setdefault("check", check)
                f["id"] = f"{check}:{i}"
                sev = f.get("severity") or "fail"
                counts[sev] = counts.get(sev, 0) + 1
            r["counts"] = counts
        return report

    def _archive(self, d: Path, report: dict, mtime: float) -> dict:
        """Keep each check's latest result in studio-latest.json; return those of checks this report did not run."""
        f = d / ARCHIVE
        try:
            archive = json.loads(f.read_text())
        except (OSError, ValueError):
            archive = {}
        results = archive.setdefault("results", {})
        if archive.get("mtime") != mtime:
            timing = report.get("timing_s") or {}
            for check, r in (report.get("results") or {}).items():
                results[check] = {**r, "time": report.get("time"), "seconds": timing.get(check)}
            archive["mtime"] = mtime
            try:
                f.write_text(json.dumps(archive))
            except OSError:
                pass
        ran = set(report.get("results") or {})
        return {c: r for c, r in results.items() if c not in ran}

    # ------------------------------------------------------------------------------------------ pictures
    def pictures(self) -> list[dict]:
        d = self.checks_dir()
        pics = d / "pictures" if d else None
        if pics is None or not pics.is_dir():
            return []
        out = []
        for p in sorted(pics.rglob("*")):
            if p.is_file() and p.suffix.lower() in PICTURE_TYPES:
                st = p.stat()
                out.append({"path": p.relative_to(pics).as_posix(), "mtime": st.st_mtime, "bytes": st.st_size})
        return out

    def picture(self, rel: str) -> tuple[Path, str]:
        """A picture's file and media type; ValueError for anything outside the pictures folder."""
        d = self.checks_dir()
        if d is None:
            raise FileNotFoundError("no checks folder")
        pics = (d / "pictures").resolve()
        p = (pics / rel).resolve()
        if not p.is_relative_to(pics) or p.suffix.lower() not in PICTURE_TYPES:
            raise ValueError(f"not a picture of the checks: {rel!r}")
        if not p.is_file():
            raise FileNotFoundError(rel)
        return p, PICTURE_TYPES[p.suffix.lower()]

    # ------------------------------------------------------------------------------------------ re-run
    def run(self, only: list[str] | None = None, quick: bool = True, full: bool = False) -> dict:
        """Start `checks.run <design> --quick [--only a,b]` in the background (one at a time per robot)."""
        if self.design is None:
            raise RuntimeError("this robot names no design folder with a checks_config.py")
        names = check_names(self.root / "checks" / "run.py")
        only = [c for c in (only or []) if c]
        unknown = [c for c in only if names and c not in names]
        if unknown:
            raise ValueError(f"no check named {', '.join(unknown)}; the checks are {', '.join(names)}")
        with self._lock:
            if self.job is not None and self.job.running:
                raise RuntimeError("the checks are already running for this robot")
            cmd = [*self.runner, self._rel(self.design)]
            if quick and "pictures" not in only:  # --quick leaves the pictures out, even with --only pictures
                cmd.append("--quick")
            if full:
                cmd.append("--full")
            if only:
                cmd += ["--only", ",".join(only)]
            self.job = ChecksJob(cmd, self.root, only or None)
            return self.job.status()

    def stop(self) -> dict | None:
        if self.job is not None:
            self.job.stop()
            return self.job.status()
        return None
