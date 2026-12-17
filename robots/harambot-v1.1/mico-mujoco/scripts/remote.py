"""Train on a remote GPU while the code stays on this machine.

    uv run python scripts/remote.py setup                       # once: copy the code, install the gpu group
    uv run python scripts/remote.py train --name walk_gpu_1     # sync, start scripts/train_mjx.py, follow it
    uv run python scripts/remote.py follow walk_gpu_1           # re-attach to a running remote run
    uv run python scripts/remote.py eval runs/NAME [--starts fallen,sit]   # scripts/eval_mjx.py on the GPU
    uv run python scripts/remote.py status | stop NAME [--force] | sync

`train` and `follow` keep runs/<name>/ here up to date while the remote run goes on: train.log, checkpoints
(SB3 format), TensorBoard curves, and stream.bin, into which the latest preview rollout of the policy
(16 envs, see train_mjx.py) is replayed in real time. So the studio shows a remote run like a local one.
Ctrl-C (or SIGINT, the studio's "Stop & save") stops the remote run, which saves; SIGTERM (the studio's
"Kill") kills it. Stopping the follower any other way leaves the remote run going: `follow` it again.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Whose server, which GPU and which folder: each person's own, from the environment, with no default here (README,
# "Training on a remote GPU"). main() refuses to run without all three.
HOST = os.environ.get("MICO_GPU_HOST", "")  # user@server, or an ssh alias
GPU = os.environ.get("MICO_GPU", "")  # the GPU's index on the server
# Share of the GPU's memory a run reserves (JAX takes it up front): 0.9 for one run, ~0.3 to run three at once.
GPU_MEM = os.environ.get("MICO_GPU_MEM", "0.9")
# Code, runs and caches on the server: a folder on a disk with room for them. Each user needs their own: sync deletes.
REMOTE_BASE = os.environ.get("MICO_REMOTE_BASE", "")
REMOTE_DIR = f"{REMOTE_BASE}/mico-mujoco"
REMOTE_ENV = (f"export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR={REMOTE_BASE}/.uv-cache "
              f"UV_PYTHON_INSTALL_DIR={REMOTE_BASE}/.uv-python; cd {REMOTE_DIR}")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
       "-o", "ControlMaster=auto", "-o", f"ControlPath={Path.home()}/.ssh/cm-mico-%r@%h:%p", "-o", "ControlPersist=10m"]
SYNC_EXCLUDES = [".venv", "runs", "runs_*.log", "__pycache__", ".pytest_cache", "node_modules", "studio/web/dist",
                 "*.gif", ".git", ".env"]
PULL_EVERY, POLL_EVERY = 15.0, 3.0


def log(msg: str):
    print(f"[remote {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ssh_bytes(cmd: str, check: bool = True, capture: bool = True, timeout: float | None = 120) -> bytes:
    r = subprocess.run([*SSH, HOST, f"{REMOTE_ENV} && {cmd}"], capture_output=capture, timeout=timeout)
    if check and r.returncode != 0:
        err = (r.stderr or b"").decode(errors="replace").strip()[-2000:]
        raise RuntimeError(f"ssh {HOST} {cmd!r} failed ({r.returncode}): {err}")
    return r.stdout or b""


def ssh(cmd: str, **kw) -> str:
    return ssh_bytes(cmd, **kw).decode(errors="replace")


def rsync(*args: str, timeout: float = 600) -> None:
    subprocess.run(["rsync", "-az", "-e", shlex.join(SSH), *args], check=True, timeout=timeout)


def sync() -> None:
    """Copy the code to the server (deleting files removed here; runs/ and the venv are left alone)."""
    subprocess.run([*SSH, HOST, f"mkdir -p {REMOTE_DIR}/runs"], check=True, timeout=60)
    rsync("--delete", *[f"--exclude={e}" for e in SYNC_EXCLUDES], f"{ROOT}/", f"{HOST}:{REMOTE_DIR}/")


def setup() -> None:
    sync()
    log("installing the gpu dependency group on the server (first time: a few minutes)")
    ssh("uv sync --group gpu", capture=False, timeout=3600)
    out = ssh(f"CUDA_VISIBLE_DEVICES={GPU} .venv/bin/python -c 'import jax; print(jax.devices())'")
    log(f"jax sees {out.strip()}")


# ---------------------------------------------------------------------------------------------- remote process
def remote_pid(name: str) -> int | None:
    out = ssh(f"cat runs/{name}/remote.pid 2>/dev/null || true").strip()
    return int(out) if out.isdigit() else None


def remote_alive(pid: int) -> bool:
    return ssh(f"kill -0 {pid} 2>/dev/null && echo yes || true").strip() == "yes"


def start(name: str, train_args: list[str]) -> int:
    if (pid := remote_pid(name)) and remote_alive(pid):
        raise RuntimeError(f"{name} is already running on {HOST} (pid {pid}): use `follow {name}`")
    sync()
    args = shlex.join(["--name", name, *train_args])
    out = ssh(f"mkdir -p runs/{name} && "
              f"(echo '=== {HOST} GPU {GPU}: train_mjx.py {args} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===' >> runs/{name}/train.log; "
              # compiled XLA programs are cached across runs: ~8 min of compilation only the first time
              f"CUDA_VISIBLE_DEVICES={GPU} XLA_PYTHON_CLIENT_MEM_FRACTION={GPU_MEM} PYTHONUNBUFFERED=1 "
              f"JAX_COMPILATION_CACHE_DIR={REMOTE_BASE}/.jax-cache "
              f"setsid .venv/bin/python -u scripts/train_mjx.py {args} >> runs/{name}/train.log 2>&1 < /dev/null & "
              f"echo $! > runs/{name}/remote.pid; echo $!)")
    pid = int(out.strip().splitlines()[-1])
    log(f"started {name} on {HOST} GPU {GPU}, pid {pid}")
    return pid


def stop(name: str, force: bool = False) -> None:
    pid = remote_pid(name)
    if pid is None or not remote_alive(pid):
        log(f"{name} is not running on {HOST}")
        return
    # SIGTERM: train_mjx.py saves model.zip + vecnormalize.pkl and exits (after the current training epoch,
    # up to a few minutes). -KILL to the session: everything, now.
    ssh(f"kill -KILL -- -{pid}" if force else f"kill -TERM {pid}", check=False)
    log(f"{'killed' if force else 'asked to stop'} {name} (pid {pid})")


def evaluate(eval_args: list[str]) -> None:
    """scripts/eval_mjx.py on the GPU, next to any training (small memory share: MICO_EVAL_MEM)."""
    sync()
    mem = os.environ.get("MICO_EVAL_MEM", "0.08")
    out = ssh(f"CUDA_VISIBLE_DEVICES={GPU} XLA_PYTHON_CLIENT_MEM_FRACTION={mem} "
              f"JAX_COMPILATION_CACHE_DIR={REMOTE_BASE}/.jax-cache "
              f".venv/bin/python -u scripts/eval_mjx.py --run {shlex.join(eval_args)} 2>&1", check=False, timeout=7200)
    noise = ("warp", "Module ", "CUDA Toolkit", "Devices:", '"cpu"', '"cuda', "Kernel cache", "/.cache/warp")
    print("\n".join(line for line in out.splitlines() if not any(n.lower() in line.lower() for n in noise)))


def status() -> None:
    out = ssh("for f in runs/*/remote.pid; do [ -f \"$f\" ] || continue; p=$(cat $f); n=$(basename $(dirname $f)); "
              "if kill -0 $p 2>/dev/null; then echo \"$n running (pid $p)\"; else echo \"$n stopped\"; fi; done; "
              f"nvidia-smi -i {GPU} --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader")
    print(out.strip())


# ---------------------------------------------------------------------------------------------- following a run
class StreamReplay(threading.Thread):
    """Replays runs/<name>/preview.npz into runs/<name>/stream.bin in real time, for the studio."""

    def __init__(self, run_dir: Path):
        super().__init__(daemon=True)
        self.run_dir = run_dir
        self.stop_event = threading.Event()

    def run(self):
        from mico.env import stream_row_size

        stamp, frames, k, last_fall = None, None, 0, None
        stream = None
        while not self.stop_event.is_set():
            path = self.run_dir / "preview.npz"
            try:
                if path.exists() and path.stat().st_mtime != stamp:
                    stamp = path.stat().st_mtime
                    with np.load(path) as z:
                        frames = {key: z[key] for key in ("qpos", "command", "time", "fell")}
                        dt = float(z["dt"])
                    n_steps, n_envs, nq = frames["qpos"].shape
                    meta = {"n_envs": n_envs, "nq": nq, "row_size": stream_row_size(nq)}
                    meta_path = self.run_dir / "stream.json"
                    if stream is None or stream.shape != (n_envs, meta["row_size"]):
                        np.memmap(self.run_dir / "stream.bin", dtype=np.float64, mode="w+",
                                  shape=(n_envs, meta["row_size"])).flush()
                        meta_path.write_text(json.dumps(meta))
                        stream = np.memmap(self.run_dir / "stream.bin", dtype=np.float64, mode="r+",
                                           shape=(n_envs, meta["row_size"]))
                        last_fall = np.zeros(n_envs)
                    k = 0
                if frames is None:
                    self.stop_event.wait(1.0)
                    continue
                now = time.time()
                last_fall[frames["fell"][k]] = now
                stream[:, :nq] = frames["qpos"][k]
                stream[:, nq : nq + 3] = frames["command"][k]
                stream[:, nq + 3] = frames["time"][k]
                stream[:, nq + 4] = last_fall
                k = (k + 1) % n_steps
                self.stop_event.wait(dt)
            except Exception as e:  # a half-copied file: try again shortly
                log(f"stream replay: {e}")
                self.stop_event.wait(2.0)


def pull(name: str) -> None:
    """Checkpoints, metrics and preview of a run (train.log is mirrored separately, see follow)."""
    d = ROOT / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    rsync("--exclude=train.log", "--exclude=*.tmp*", "--exclude=stream.*", f"{HOST}:{REMOTE_DIR}/runs/{name}/", f"{d}/")
    tb = ssh(f"cd runs && ls -d {shlex.quote(name)}_[0-9]* 2>/dev/null || true").split()
    for t in tb:
        rsync(f"{HOST}:{REMOTE_DIR}/runs/{t}/", f"{ROOT / 'runs' / t}/")


def follow(name: str, pid: int | None = None, from_start: bool = False) -> int:
    """Mirror a remote run here until it ends. Returns 0 if it finished or was stopped cleanly.

    The remote train.log is appended to the local one; how much of it was copied is kept in
    runs/<name>/remote_log_offset, so re-attaching continues where the last follower stopped."""
    pid = pid or remote_pid(name)
    if pid is None:
        raise RuntimeError(f"no run {name!r} on {HOST}")
    d = ROOT / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    log_path, offset_path = d / "train.log", d / "remote_log_offset"
    offset = 0 if from_start or not offset_path.exists() else int(offset_path.read_text() or 0)
    requested: dict[str, bool] = {}

    def on_signal(signum, _):
        requested["force" if signum == signal.SIGTERM else "stop"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    replay = StreamReplay(d)
    replay.start()
    last_pull, sent = 0.0, set()
    log(f"following {name} on {HOST} (pid {pid}); Ctrl-C stops it and saves")
    while True:
        try:
            for what in ("force", "stop"):
                if requested.get(what) and what not in sent:
                    stop(name, force=what == "force")
                    sent.add(what)
            chunk = ssh_bytes(f"tail -c +{offset + 1} runs/{name}/train.log 2>/dev/null || true")
            if chunk:
                with open(log_path, "ab") as f:
                    f.write(chunk)
                offset += len(chunk)
                offset_path.write_text(str(offset))
            alive = remote_alive(pid)
            if time.time() - last_pull > PULL_EVERY or not alive:
                pull(name)
                last_pull = time.time()
            if not alive:
                break
        except (RuntimeError, subprocess.SubprocessError) as e:
            log(f"connection problem, retrying: {e}")
        time.sleep(POLL_EVERY)
    replay.stop_event.set()
    done = (d / "model.zip").exists()
    log(f"{name} ended on {HOST}" + ("; final model copied here" if done else " without a final model"))
    return 0 if done else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("sync")
    sub.add_parser("status")
    sub.add_parser("eval", help="other arguments go to scripts/eval_mjx.py (first: the run, e.g. runs/NAME)")
    t = sub.add_parser("train", help="other arguments go to scripts/train_mjx.py")
    t.add_argument("--name", default=None, help="default: <task>_gpu_<date>_<time>")
    t.add_argument("--detach", action="store_true", help="start it and return")
    for name in ("follow", "pull"):
        sub.add_parser(name).add_argument("name")
    s = sub.add_parser("stop")
    s.add_argument("name")
    s.add_argument("--force", action="store_true")
    args, rest = p.parse_known_args()
    if rest and args.cmd not in ("train", "eval"):
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    unset = [n for n, v in (("MICO_GPU_HOST", HOST), ("MICO_GPU", GPU), ("MICO_REMOTE_BASE", REMOTE_BASE)) if not v]
    if unset:
        sys.exit(f"set {', '.join(unset)} first: your remote host, your GPU on it and your folder there "
                 "(README, 'Training on a remote GPU')")

    if args.cmd == "setup":
        setup()
    elif args.cmd == "sync":
        sync()
    elif args.cmd == "status":
        status()
    elif args.cmd == "eval":
        evaluate(rest)
    elif args.cmd == "train":
        task = rest[rest.index("--task") + 1] if "--task" in rest[:-1] else "walk"
        args.name = args.name or time.strftime(f"{task}_gpu_%Y%m%d_%H%M%S")
        pid = start(args.name, rest)
        if not args.detach:
            sys.exit(follow(args.name, pid, from_start=True))
    elif args.cmd == "follow":
        sys.exit(follow(args.name))
    elif args.cmd == "pull":
        pull(args.name)
    elif args.cmd == "stop":
        stop(args.name, args.force)


if __name__ == "__main__":
    main()
