"""Training dashboard: start runs, watch their curves and clips, read the vetting report.

The server does no training itself. Each run is a separate ``robogym train``
process writing to its own directory under ``runs/``; this only reads those
files and starts or stops processes. A run started from a terminal shows up
here just the same.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .robot import ROOT

WEB = Path(__file__).resolve().parent / "web"
RUNS = ROOT / "runs"
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,40}")


class StartRun(BaseModel):
    name: str
    robot: str
    task: str = "walk"
    iterations: int = 300
    worlds: int = 1024
    resume: str | None = None       # name of a run to continue from


def _tail(path: Path, size: int = 300) -> str:
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read().decode(errors="replace")


def create_app() -> FastAPI:
    app = FastAPI(title="robot-gym")
    jobs: dict[str, subprocess.Popen] = {}

    def run_dir(name: str) -> Path:
        if not NAME.fullmatch(name) or not (RUNS / name / "config.json").exists():
            raise HTTPException(404, "no such run")
        return RUNS / name

    cache: dict[Path, tuple[tuple[int, int], object]] = {}

    def read_json(path: Path, default):
        """A run's JSON file, parsed again only when it changes: a long run's history is megabytes, and the page asks
        for every run's every few seconds."""
        try:
            st = path.stat()
        except FileNotFoundError:
            return default
        key, hit = (st.st_mtime_ns, st.st_size), cache.get(path)
        if hit is not None and hit[0] == key:
            return hit[1]
        try:
            data = json.loads(re.sub(r"\bNaN\b", "null", path.read_text()))
        except (FileNotFoundError, json.JSONDecodeError):      # gone, or caught mid-write: the last good copy
            return hit[1] if hit is not None else default
        cache[path] = (key, data)
        return data

    def status(path: Path) -> str:
        job = jobs.get(path.name)
        if job is not None and job.poll() is None:
            return "running"
        log = path / "log.txt"
        if log.exists() and "done in" in _tail(log):
            return "finished"
        newest = max((f.stat().st_mtime for f in (path / "history.json", path / "config.json") if f.exists()),
                     default=0)
        return "running" if time.time() - newest < 90 else "stopped"   # started from a terminal

    def summary(path: Path) -> dict:
        cfg, hist = read_json(path / "config.json", {}), read_json(path / "history.json", [])
        last = hist[-1] if hist else {}
        return dict(name=path.name, robot=cfg.get("robot"), task=cfg.get("task"), status=status(path),
                    iterations=cfg.get("iterations"), done=last.get("it", 0), steps=last.get("steps", 0),
                    sps=last.get("sps"), has_model=(path / "model.pt").exists(),
                    stoppable=path.name in jobs and jobs[path.name].poll() is None,
                    started=(path / "config.json").stat().st_mtime)

    @app.get("/api/options")
    def options():
        names = lambda d: sorted(p.stem for p in (ROOT / d).glob("*.toml"))  # noqa: E731
        return dict(robots=names("robots"), tasks=names("tasks"))

    @app.get("/api/runs")
    def runs():
        found = sorted(RUNS.glob("*/config.json"), key=lambda p: -p.stat().st_mtime)
        return [summary(p.parent) for p in found]

    @app.get("/api/runs/{name}")
    def run(name: str):
        path = run_dir(name)
        log = (path / "log.txt").read_text().splitlines()[-14:] if (path / "log.txt").exists() else []

        def clips(kind: str) -> list[str]:                      # finished clips only
            return sorted(p.name for p in (path / "clips").glob(f"{kind}[0-9][0-9][0-9][0-9].mp4")
                          if p.stat().st_size > 1024)
        body = dict(summary(path), config=read_json(path / "config.json", {}),
                    history=read_json(path / "history.json", []), report=read_json(path / "report.json", None),
                    clips=clips("it"), grids=clips("grid"), log=log)
        return Response(json.dumps(body), media_type="application/json")   # skips FastAPI's slow encoder walk

    @app.get("/api/runs/{name}/clips/{clip}")
    def clip(name: str, clip: str):
        path = run_dir(name) / "clips" / clip
        if not re.fullmatch(r"(it|grid)\d{4}\.mp4", clip) or not path.exists():
            raise HTTPException(404, "no such clip")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/runs")
    def start(req: StartRun):
        if not NAME.fullmatch(req.name):
            raise HTTPException(422, "run name: lower-case letters, digits and dashes")
        if (RUNS / req.name).exists():
            raise HTTPException(422, f"runs/{req.name} already exists; pick another name")
        if any(j.poll() is None for j in jobs.values()):
            raise HTTPException(409, "a run started here is still going; stop it or wait")
        if not (ROOT / "robots" / f"{req.robot}.toml").exists() or not (ROOT / "tasks" / f"{req.task}.toml").exists():
            raise HTTPException(404, "unknown robot or task")
        if not 5 <= req.iterations <= 5000 or not 16 <= req.worlds <= 4096:
            raise HTTPException(422, "iterations 5-5000, worlds 16-4096")
        cmd = [sys.executable, "-m", "robogym.cli", "train", "--robot", req.robot, "--task", req.task,
               "--run", str(RUNS / req.name), "--iterations", str(req.iterations), "--worlds", str(req.worlds)]
        if req.resume:
            model = RUNS / req.resume / "model.pt"
            if not NAME.fullmatch(req.resume) or not model.exists():
                raise HTTPException(404, f"no checkpoint in runs/{req.resume}")
            cmd += ["--resume", str(model)]
        RUNS.mkdir(exist_ok=True)
        out = open(RUNS / f"{req.name}.out", "w")       # noqa: SIM115  the child process owns it
        jobs[req.name] = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
        return dict(name=req.name, status="running")

    @app.post("/api/runs/{name}/stop")
    def stop(name: str):
        job = jobs.get(name)
        if job is None or job.poll() is not None:
            raise HTTPException(404, "that run was not started from this page, or has already ended")
        job.terminate()
        return dict(name=name, status="stopped")

    @app.middleware("http")
    async def revalidate(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"      # no build step, so no stale scripts
        return response

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app
