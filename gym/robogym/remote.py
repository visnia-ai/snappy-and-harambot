"""Remote GPUs, per person: profiles instead of hosts, paths and GPU numbers in code.

A profile says where you train and what you may use. Yours live in ~/.config/robotics/remote.toml (another file:
$ROBOTICS_REMOTE_CONFIG; template: remote.example.toml at the repository root):

    default = "my-server"

    [profiles.my-server]
    host = "my-server"                       # an ssh alias from ~/.ssh/config
    root = "/data/me-robotics"               # where this repository is synced on the server
    gpus = [0, 1]                            # the only devices this profile may use
    env = "uv-sync"                          # "uv-sync": `uv sync` at root; "prebuilt": root/.venv is managed by hand
    uv = "uv"                                # the uv executable on the server (a path if it isn't on PATH)
    uv_cache = ""                            # UV_CACHE_DIR on the server (e.g. a big disk); "" leaves uv's default
    mem_fraction = 0.3                       # share of a GPU's memory a JAX run reserves (others use the GPU too)
    layout = "workspace"                     # "workspace": the whole repository at root; "gym": only gym/ at root

$ROBOTICS_REMOTE (or --profile) picks another profile. Every run started here writes remote.json (host, user, GPU,
pid, start, command) in its run folder on the server; `stop` acts only on runs with such a file and only on your own.

    robogym remote status                                     # your GPUs (memory, use) and your runs
    robogym remote sync                                       # copy the repository's code (no CAD, runs or vendor files)
    robogym remote setup --group train-jax                    # uv sync on the server (env = "uv-sync" only)
    robogym remote run --name mico-walk-s0 --cwd robots/mico/mico-mujoco -- {python} -u scripts/train_mjx.py ...
    robogym remote stop robots/mico/mico-mujoco/runs/mico-walk-s0 [--force]
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG = Path(os.environ.get("ROBOTICS_REMOTE_CONFIG", Path.home() / ".config" / "robotics" / "remote.toml"))

# What `sync` leaves behind: environments, generated and bulky files, CAD vendor models, other robots' histories.
SYNC_EXCLUDES = [".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", "runs/", "runs_*.log", "*.gif",
                 "studio/web", ".DS_Store", "robots/*/vendor", "robots/*/out*", "robots/*/history",
                 "robots/*/reference", "robots/*/concepts", "robots/*/viewer", "*.pkl", "*.step", "*.stp", "*.STEP",
                 "robots/mico/checks/.cache", "robots/mico/checks/out", ".claude", "docs/", "gym/bundles"]
GYM_EXCLUDES = ["runs/", "__pycache__", ".pytest_cache", ".venv", ".claude"]


@dataclass
class Profile:
    name: str
    host: str
    root: str
    gpus: list[int]
    env: str = "uv-sync"
    uv: str = "uv"
    uv_cache: str = ""
    mem_fraction: float = 0.3
    layout: str = "workspace"
    ssh_options: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.env not in ("uv-sync", "prebuilt"):
            raise ValueError(f"profile {self.name}: env must be 'uv-sync' or 'prebuilt', not {self.env!r}")
        if self.layout not in ("workspace", "gym"):
            raise ValueError(f"profile {self.name}: layout must be 'workspace' or 'gym', not {self.layout!r}")
        if not self.gpus:
            raise ValueError(f"profile {self.name}: list the GPUs you may use (gpus = [..])")

    @property
    def python(self) -> str:
        return f"{self.root}/.venv/bin/python"

    def where(self, gpu: int | None = None) -> str:
        return f"{self.host} GPU {gpu if gpu is not None else '/'.join(map(str, self.gpus))}"


def load_profile(name: str | None = None, config: Path = CONFIG) -> Profile:
    if not config.exists():
        raise SystemExit(f"no remote profiles: copy {REPO / 'remote.example.toml'} to {config} and fill in yours")
    cfg = tomllib.loads(config.read_text())
    profiles = cfg.get("profiles", {})
    name = name or os.environ.get("ROBOTICS_REMOTE") or cfg.get("default")
    if name not in profiles:
        raise SystemExit(f"no profile {name!r} in {config} (have: {', '.join(profiles) or 'none'})")
    return Profile(name=name, **profiles[name])


class Remote:
    """ssh, rsync and run control for one profile."""

    def __init__(self, profile: Profile):
        self.p = profile
        self.ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
                        "-o", "ControlMaster=auto", "-o", f"ControlPath={Path.home()}/.ssh/cm-robotics-%r@%h:%p",
                        "-o", "ControlPersist=10m", *profile.ssh_options]

    # ------------------------------------------------------------------------------------------ plumbing
    def env_prefix(self) -> str:
        parts = ["export PATH=$HOME/.local/bin:$PATH"]
        if self.p.uv_cache:
            parts.append(f"UV_CACHE_DIR={shlex.quote(self.p.uv_cache)}")
        return " ".join(parts) + f"; mkdir -p {shlex.quote(self.p.root)} && cd {shlex.quote(self.p.root)}"

    def ssh_bytes(self, cmd: str, check: bool = True, capture: bool = True, timeout: float | None = 120) -> bytes:
        r = subprocess.run([*self.ssh_cmd, self.p.host, f"{self.env_prefix()} && {cmd}"], capture_output=capture,
                           timeout=timeout)
        if check and r.returncode != 0:
            err = (r.stderr or b"").decode(errors="replace").strip()[-2000:]
            raise RuntimeError(f"ssh {self.p.host} {cmd!r} failed ({r.returncode}): {err}")
        return r.stdout or b""

    def ssh(self, cmd: str, **kw) -> str:
        return self.ssh_bytes(cmd, **kw).decode(errors="replace")

    def rsync(self, *args: str, timeout: float = 1800) -> None:
        subprocess.run(["rsync", "-az", "-e", shlex.join(self.ssh_cmd), *args], check=True, timeout=timeout)

    # ------------------------------------------------------------------------------------------ GPUs
    def gpus(self) -> list[dict]:
        """The profile's GPUs: index, name, memory used and total (MiB), utilisation (%)."""
        ids = ",".join(map(str, self.p.gpus))
        out = self.ssh(f"nvidia-smi -i {ids} --query-gpu=index,name,memory.used,memory.total,utilization.gpu "
                       "--format=csv,noheader,nounits")
        rows = []
        for line in out.strip().splitlines():
            i, name, used, total, util = [x.strip() for x in line.split(",")]
            rows.append({"index": int(i), "name": name, "used": int(used), "total": int(total), "util": int(util)})
        return rows

    def pick_gpu(self, want: str | int = "auto") -> int:
        if want != "auto":
            gpu = int(want)
            if gpu not in self.p.gpus:
                raise SystemExit(f"GPU {gpu} is not in profile {self.p.name} (allowed: {self.p.gpus})")
            return gpu
        return min(self.gpus(), key=lambda g: (g["used"], g["util"]))["index"]

    # ------------------------------------------------------------------------------------------ code and env
    def sync(self) -> None:
        """Copy the code to the server, deleting files removed here; runs and the environment are left alone."""
        self.ssh("true")
        if self.p.layout == "gym":
            self.rsync("--delete", *[f"--exclude={e}" for e in GYM_EXCLUDES], f"{REPO / 'gym'}/",
                       f"{self.p.host}:{self.p.root}/")
        else:
            self.rsync("--delete", *[f"--exclude={e}" for e in SYNC_EXCLUDES], f"{REPO}/", f"{self.p.host}:{self.p.root}/")

    def setup(self, groups: list[str] = (), extras: list[str] = ()) -> None:
        if self.p.env == "prebuilt":
            raise SystemExit(f"profile {self.p.name}: the environment at {self.p.root}/.venv is managed by hand "
                             "(env = 'prebuilt'); install into it yourself, never `uv sync` there")
        flags = " ".join([*(f"--group {g}" for g in groups), *(f"--extra {e}" for e in extras)])
        self.ssh(f"{shlex.quote(self.p.uv)} sync --frozen --no-dev {flags}", capture=False, timeout=3600)

    # ------------------------------------------------------------------------------------------ runs
    def launch(self, name: str, cwd: str, command: str, run_dir: str | None = None, gpu: str | int = "auto",
               env: dict[str, str] | None = None) -> dict:
        """Start `command` in root/cwd on one of the profile's GPUs, detached; its output goes to run_dir/train.log.
        `{python}` in the command is the server's environment's Python. Returns the run's remote.json."""
        run_dir = run_dir or f"{cwd}/runs/{name}"
        g = self.pick_gpu(gpu)
        rec = self.record(run_dir)
        if rec and self.alive(rec["pid"]):
            raise SystemExit(f"{name} is already running on {self.p.where(rec['gpu'])} (pid {rec['pid']})")
        command = command.replace("{python}", self.p.python)
        # The GPU by its UUID, not its index: CUDA numbers only the GPUs it can open, so with one of them faulted
        # (GPU 3, seen 2026-11-03) CUDA_VISIBLE_DEVICES=5 is nvidia-smi's GPU 6, someone else's.
        envs = {"CUDA_VISIBLE_DEVICES": self.gpu_uuid(g), "PYTHONUNBUFFERED": "1",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": str(self.p.mem_fraction), **(env or {})}
        env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in envs.items())
        rd = f"{self.p.root}/{run_dir}"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        out = self.ssh(
            f"mkdir -p {shlex.quote(rd)} && cd {shlex.quote(cwd)} && "
            f"(echo '=== {self.p.where(g)}: {command} ({stamp}) ===' >> {shlex.quote(rd)}/train.log; "
            f"{env_str} setsid {command} >> {shlex.quote(rd)}/train.log 2>&1 < /dev/null & echo $!)")
        pid = int(out.strip().splitlines()[-1])
        rec = {"name": name, "host": self.p.host, "profile": self.p.name, "user": self.whoami(), "gpu": g,
               "gpu_uuid": envs["CUDA_VISIBLE_DEVICES"], "pid": pid,
               "start": stamp, "cwd": cwd, "command": command, "git": _git_sha()}
        self.ssh(f"cat > {shlex.quote(rd)}/remote.json << 'EOF'\n{json.dumps(rec, indent=1)}\nEOF\n"
                 f"echo {pid} > {shlex.quote(rd)}/remote.pid")
        return rec

    def gpu_uuid(self, gpu: int) -> str:
        """nvidia-smi's GPU `gpu` as CUDA_VISIBLE_DEVICES names it whatever CUDA's own numbering: its UUID."""
        out = self.ssh(f"nvidia-smi -i {int(gpu)} --query-gpu=uuid --format=csv,noheader").strip().splitlines()
        uuid = out[-1].strip() if out else ""
        if not uuid.startswith("GPU-"):
            raise SystemExit(f"could not read GPU {gpu}'s UUID on {self.p.host}: {out}")
        return uuid

    def whoami(self) -> str:
        if not hasattr(self, "_user"):
            self._user = self.ssh("whoami").strip()
        return self._user

    def record(self, run_dir: str) -> dict | None:
        out = self.ssh(f"cat {shlex.quote(run_dir)}/remote.json 2>/dev/null || true").strip()
        return json.loads(out) if out else None

    def alive(self, pid: int) -> bool:
        return self.ssh(f"kill -0 {int(pid)} 2>/dev/null && echo yes || true").strip() == "yes"

    def stop(self, run_dir: str, force: bool = False) -> str:
        """SIGTERM the run (trainers save and exit), or SIGKILL its process group with force. Only runs started
        from here (remote.json) by you."""
        rec = self.record(run_dir)
        if rec is None:
            raise SystemExit(f"no remote.json in {run_dir}: not a run started with robogym remote, so not touched")
        if rec["user"] != self.whoami():
            raise SystemExit(f"{run_dir} was started by {rec['user']}, not you: not touched")
        if not self.alive(rec["pid"]):
            return f"{rec['name']} is not running"
        pid = int(rec["pid"])
        self.ssh(f"kill -KILL -- -{pid}" if force else f"kill -TERM {pid}", check=False)
        return f"{'killed' if force else 'asked to stop'} {rec['name']} (pid {pid}, {self.p.where(rec['gpu'])})"

    def runs(self) -> list[dict]:
        """Every run under root that robogym remote started, with whether it is alive."""
        out = self.ssh("find . -maxdepth 6 -name remote.json -path '*/runs/*' 2>/dev/null | while read f; do "
                       "echo \"@@$f\"; cat \"$f\"; done; true")
        runs = []
        for chunk in out.split("@@")[1:]:
            path, _, body = chunk.partition("\n")
            try:
                rec = json.loads(body)
            except json.JSONDecodeError:
                continue
            rec["run_dir"] = os.path.dirname(path)[2:]
            runs.append(rec)
        if runs:
            pids = " ".join(str(int(r["pid"])) for r in runs)
            live = set(self.ssh(f"for p in {pids}; do kill -0 $p 2>/dev/null && echo $p; done; true").split())
            for r in runs:
                r["alive"] = str(r["pid"]) in live
        return sorted(runs, key=lambda r: r["start"])


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# ---------------------------------------------------------------------------------------------- CLI
def add_parser(sub) -> None:
    r = sub.add_parser("remote", help="remote GPUs through your profile (~/.config/robotics/remote.toml)")
    r.add_argument("--profile", default=None, help="default: $ROBOTICS_REMOTE or the file's default")
    r.set_defaults(fn=main)
    rs = r.add_subparsers(dest="remote_cmd", required=True)
    rs.add_parser("status", help="your GPUs and your runs")
    rs.add_parser("sync", help="copy the code to the server")
    s = rs.add_parser("setup", help="uv sync on the server (env = uv-sync)")
    s.add_argument("--group", action="append", default=[])
    s.add_argument("--extra", action="append", default=[])
    run = rs.add_parser("run", help="start a command on one of your GPUs: robogym remote run --name N --cwd D -- CMD")
    run.add_argument("--name", required=True)
    run.add_argument("--cwd", default="gym", help="folder under the server's root to run in")
    run.add_argument("--run-dir", default=None, help="default: <cwd>/runs/<name>")
    run.add_argument("--gpu", default="auto", help="auto (the least used of yours) or an index from your profile")
    run.add_argument("--no-sync", action="store_true")
    run.add_argument("command", nargs="+", help="after --; {python} is the server environment's Python")
    st = rs.add_parser("stop", help="stop a run you started (its folder under root)")
    st.add_argument("run_dir")
    st.add_argument("--force", action="store_true")


def main(a) -> None:
    rem = Remote(load_profile(a.profile))
    p = rem.p
    if a.remote_cmd == "status":
        print(f"profile {p.name}: {p.host}:{p.root} ({p.env}, {p.layout}), GPUs {p.gpus}")
        for g in rem.gpus():
            print(f"  GPU {g['index']} {g['name']}: {g['used'] / 1024:5.1f} of {g['total'] / 1024:.0f} GiB, {g['util']:3d}% busy")
        for r in rem.runs():
            print(f"  {'running' if r['alive'] else 'ended  '} {r['run_dir']}  GPU {r['gpu']}  pid {r['pid']}  "
                  f"since {r['start']}  ({r['user']})")
    elif a.remote_cmd == "sync":
        rem.sync()
        print(f"synced to {p.host}:{p.root}")
    elif a.remote_cmd == "setup":
        rem.setup(a.group, a.extra)
    elif a.remote_cmd == "run":
        if not a.no_sync:
            rem.sync()
        rec = rem.launch(a.name, a.cwd, shlex.join(a.command).replace("'{python}'", "{python}"), a.run_dir, a.gpu)
        print(json.dumps(rec, indent=1))
    elif a.remote_cmd == "stop":
        print(rem.stop(a.run_dir, a.force))
