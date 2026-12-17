"""A robot's training runs on disk (runs/<name>/), their metrics, and the training process the studio starts.
The run layout is described in studio/robot.py. One RunStore (with its Trainer) per robot (studio/registry.py)."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from studio.run_formats import CKPT_RE, TB_DIR_RE, Sb3Policy, Sb3Runs, decimate  # noqa: F401

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")


def check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise ValueError(f"bad run name {name!r}")
    return name


class RunStore:
    """The runs of one robot, read through its run format (SB3 unless the adapter brings another)."""

    def __init__(self, robot):
        self.robot = robot
        self.format = robot.run_format or Sb3Runs(robot)
        self.trainer = Trainer(self)

    @property
    def runs_dir(self) -> Path:
        return self.robot.runs_dir

    def run_dir(self, name: str) -> Path:
        return self.runs_dir / check_name(name)

    def run_task(self, name: str) -> str:
        """The task a run's policy was trained on."""
        return self.format.task(self.run_dir(name))

    def checkpoints(self, name: str) -> list[dict]:
        return self.format.checkpoints(self.run_dir(name))

    def best_checkpoint(self, name: str) -> dict | None:
        """The final model of a run, else its newest compatible checkpoint."""
        cks = [c for c in self.checkpoints(name) if c["compatible"]]
        return cks[-1] if cks else None

    def metrics(self, name: str) -> dict:
        return self.format.metrics(self.run_dir(name))

    def report(self, name: str) -> dict | None:
        return self.format.report(self.run_dir(name))

    def list_runs(self) -> list[dict]:
        runs_dir = self.runs_dir
        if not runs_dir.exists():
            return []
        fmt, robot = self.format, self.robot
        hidden = fmt.hidden(runs_dir)
        running = self.trainer.running_names()
        runs = []
        for p in runs_dir.iterdir():
            if not p.is_dir() or p.name in hidden or not NAME_RE.match(p.name):
                continue
            cks = fmt.checkpoints(p)
            has_stream = (p / "stream.json").exists()
            if not cks and not has_stream:
                continue
            steps = [c["steps"] for c in cks if c["steps"] is not None]
            compatible = any(c["compatible"] for c in cks)
            runs.append({
                "name": p.name,
                "modified": max((f.stat().st_mtime for f in p.iterdir()), default=p.stat().st_mtime),
                "checkpoints": len(cks),
                "compatible": compatible,
                "latest_steps": max(steps) if steps else None,
                "has_final": fmt.has_final(p),
                # targets that can continue it: a remote target from its own files, a local one from a compatible model
                "resumable": [t.id for t in robot.targets if (p / t.resume_file).exists() and (t.remote or compatible)],
                "task": fmt.task(p),
                "has_stream": has_stream,
                "has_metrics": fmt.has_metrics(p),
                "has_report": (p / "report.json").exists(),
                "remote": (p / "remote.json").exists(),          # trained on another machine (mirrored here)
                "has_clip": (p / "stream_clip.json").exists(),   # its trainer's last stretch of every env, to replay
                "training": p.name in running,
                "remote": (p / "remote.json").exists(),  # started on a remote GPU and mirrored here
            })
        runs.sort(key=lambda r: r["modified"], reverse=True)
        return runs


# ---------------------------------------------------------------------------------------------- training
def _etime_seconds(etime: str) -> float:
    """`ps` elapsed time, [[dd-]hh:]mm:ss, in seconds."""
    days, _, hms = etime.rpartition("-")
    secs = 0
    for part in hms.split(":"):
        secs = secs * 60 + int(part)
    return secs + int(days or 0) * 86400


def _processes() -> list[tuple[int, int, int, float, str]]:
    """(pid, ppid, pgid, elapsed seconds, command) of every process."""
    try:
        out = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,pgid=,etime=,command="],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    procs = []
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) == 5:
            try:
                procs.append((int(parts[0]), int(parts[1]), int(parts[2]), _etime_seconds(parts[3]), parts[4]))
            except ValueError:
                pass
    return procs


class Trainer:
    """Starts a training target's script (studio.robot.TrainTarget) in its own session; stdout goes to
    runs/<name>/train.log. A remote target's script follows the remote run: it appends the remote log to the same
    file and keeps the run's checkpoints, metrics and live stream up to date here.

    A training the studio did not start (run from a terminal, or started before the studio restarted) is found
    with `ps` and adopted, so it shows up as running and can be stopped the same way. One training per robot is
    driven (started, adopted, stopped); `running_names` lists every one running, e.g. several remote runs followed at
    once, so each shows up as training."""

    def __init__(self, store: RunStore):
        self.store = store
        self.robot = store.robot
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None  # adopted training, not started by this studio
        self.name: str | None = None
        self.started: float | None = None
        self.args: list[str] = []
        self.target: str | None = None
        self.dry_run = False
        self._scanned = 0.0
        self._others: set[str] = set()
        self._others_scanned = 0.0

    def _alive(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is None
        if self.pid is None:
            return False
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True

    def _adopt(self):
        """Pick up a training of this robot that is running outside the studio (checked at most once a second)."""
        if self._alive() or time.time() - self._scanned < 1.0:
            return
        self._scanned = time.time()
        for pid, _, _, elapsed, cmd in _processes():
            found = self.robot.parse_training_command(cmd.split())
            if found and NAME_RE.match(found[0]):
                self.proc, self.pid = None, pid
                self.name, self.args, self.target = found
                self.started = time.time() - elapsed
                self.dry_run = False
                return

    def running_name(self) -> str | None:
        self._adopt()
        return self.name if self._alive() else None

    def running_names(self) -> set[str]:
        """Every training of this robot running now: the one driven here, and any other found with `ps` (checked at
        most every 2 s)."""
        if time.time() - self._others_scanned >= 2.0:
            self._others_scanned = time.time()
            found = (self.robot.parse_training_command(cmd.split()) for *_, cmd in _processes())
            self._others = {f[0] for f in found if f and NAME_RE.match(f[0])}
        return self._others | ({self.running_name()} - {None})

    def _launch(self, name: str, target: str, cmd: list[str], banner: str) -> dict:
        d = self.store.run_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / "train.log", "ab")
        log.write(f"\n=== studio: {banner} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n".encode())
        log.flush()
        self.proc = subprocess.Popen(
            [sys.executable, "-u", *cmd],  # cmd: a script and its arguments, or -m module ...
            cwd=self.robot.root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        log.close()
        self.pid, self.name, self.started, self.args, self.target = None, name, time.time(), cmd[1:], target
        return self.status()

    def start(self, name: str, target: str, task: str, total_steps: float, n_envs: int, resume: bool, seed: int,
              dry_run: bool = False) -> dict:
        if self.running_name():
            raise RuntimeError(f"training {self.name!r} is already running")
        robot = self.robot
        t = robot.target(target)
        d = self.store.run_dir(name)
        if resume and not (d / t.resume_file).exists():
            raise RuntimeError(f"cannot resume {name!r} on {t.label}: it has no {t.resume_file}")
        if dry_run and not t.dry_run_flag:
            raise RuntimeError(f"{t.label} has no dry run")
        cmd = robot.train_command(t, name, task, total_steps, n_envs, seed, resume)
        if dry_run:
            cmd = [*cmd, t.dry_run_flag]
        self.dry_run = dry_run
        return self._launch(name, target, cmd, " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)))

    def follow(self, name: str, target: str) -> dict:
        """Mirror run `name`, already running on a remote target, into runs/<name> (Robot.follow_command)."""
        if self.running_name():
            raise RuntimeError(f"training {self.name!r} is already running")
        t = self.robot.target(target)
        cmd = self.robot.follow_command(t, name)
        if cmd is None:
            raise RuntimeError(f"{t.label} can't follow a run")
        self.dry_run = False
        return self._launch(name, target, cmd, "follow " + " ".join(cmd[1:]))

    def stop(self, force: bool = False) -> dict:
        """Ctrl-C to the trainer so it saves model.zip + vecnormalize.pkl; force kills it and its workers.

        For a remote run the signal goes to the local follower, which passes it on (SIGTERM: kill) and keeps
        copying the run here until it has ended."""
        if not self.running_name():
            return self.status()
        pid = self.proc.pid if self.proc is not None else self.pid
        if pid is None:
            return self.status()
        try:
            if self._remote():
                os.kill(pid, signal.SIGTERM if force else signal.SIGINT)
            elif not force:
                os.kill(pid, signal.SIGINT)
            elif os.getpgid(pid) == pid:  # own process group (started by a studio): kill the whole group
                os.killpg(pid, signal.SIGKILL)
            else:  # shares a terminal's process group: kill it and its descendants only
                procs = _processes()
                doomed, frontier = [pid], [pid]
                while frontier:
                    frontier = [p for p, ppid, *_ in procs if ppid in frontier]
                    doomed += frontier
                for p in doomed:
                    try:
                        os.kill(p, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        except ProcessLookupError:
            pass
        return self.status()

    def status(self) -> dict:
        running = self.running_name() is not None
        log_tail = ""
        if self.name:
            log = self.store.run_dir(self.name) / "train.log"
            if log.exists():
                with open(log, "rb") as f:
                    f.seek(max(0, log.stat().st_size - 12000))
                    log_tail = f.read().decode(errors="replace")
        target = next((t for t in self.robot.targets if t.id == self.target), None)
        return {
            "name": self.name,
            "running": running,
            "pid": self.proc.pid if self.proc else self.pid,
            "returncode": None if self.proc is None or running else self.proc.returncode,
            "started": self.started,
            "args": self.args,
            "log": log_tail,
            "external": self.proc is None and self.pid is not None,
            "target": self.target,
            "remote": target.where if target is not None and target.remote else None,
            "dry_run": self.dry_run,
        }

    def _remote(self) -> bool:
        return any(t.id == self.target and t.remote for t in self.robot.targets)
