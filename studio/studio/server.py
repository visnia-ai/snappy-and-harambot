"""Studio backend: FastAPI + websockets, serving every robot of the repository from one process. See README.md.

Robot-scoped routes live under /api/r/<robot>/ and /ws/r/<robot>/ (studio/registry.py loads a robot's adapter the
first time one of them is asked for). /api/robots lists the robots; the old unscoped routes (/api/robot, /api/model,
...) still answer for the robot the studio opened first.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.websockets import WebSocketState

from studio.camera import Camera
from studio.hardware_camera import camera_feed, show, stream_command
from studio.hardware_control import config_command, ownership, preparation, run_control, shutdown_requested
from studio.hardware_status import monitor, no_address
from studio.hardware_status import personal as hardware_personal
from studio.registry import Registry, RobotContext, RobotUnavailable, UnknownRobot
from studio.robot import resolve_spec
from studio.services import ENV_VAR as SERVICES_VAR
from studio.services import Services, listening
from studio.services import panel as service_panel
from studio.services import run_action as run_service_action

log = logging.getLogger("uvicorn.error")
torch.set_num_threads(1)  # leave the cores to training

REGISTRY = Registry(initial=resolve_spec())


async def _preload() -> None:
    """Open the first robot in the background, so the browser finds it ready."""
    rid = REGISTRY.initial
    if rid is None:
        return
    try:
        ctx = await run_in_threadpool(REGISTRY.get, rid)
        ctx.watch.start()
        await run_in_threadpool(lambda: (ctx.model.model_json(), ctx.model.mesh_blob(), ctx.model.parts_json()))
    except Exception as e:  # noqa: BLE001  shown when the browser asks for it
        log.warning("%s", e)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    preload = asyncio.create_task(_preload())
    background = Services()
    if os.environ.get(SERVICES_VAR) == "1":  # python -m studio: the robots' [[studio.services]] (studio/services.py)
        await run_in_threadpool(background.start, REGISTRY.entries())
    yield
    await run_in_threadpool(background.stop)
    preload.cancel()
    for ctx in REGISTRY.contexts():
        ctx.watch.stop()
    for store in REGISTRY.check_stores():  # a checks run writes to a pipe that is about to close
        if store.job is not None and store.job.running:
            store.job.stop()


app = FastAPI(title="Robot Studio", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=5)


async def robot(rid: str) -> RobotContext:
    """The robot's context, loaded (in a worker thread) if this is the first time; 404 or 503 otherwise."""
    try:
        ctx = await run_in_threadpool(REGISTRY.get, rid)
    except UnknownRobot as e:
        raise HTTPException(404, str(e))
    except RobotUnavailable as e:
        raise HTTPException(503, str(e))
    ctx.watch.start()
    return ctx


def _entry(rid: str) -> dict:
    try:
        return REGISTRY.entry(rid)
    except UnknownRobot as e:
        raise HTTPException(404, str(e))


def _run(ctx: RobotContext, name: str) -> Path:
    try:
        return ctx.runs.run_dir(name)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------------------------------------- robots
@app.get("/api/robots")
def get_robots():
    """Every robot of the repository for the robot menu (studio.robot.discover_robots): `initial` is the one the
    studio opens first, `loaded` whether its adapter is loaded, `error` why it could not be."""
    initial = REGISTRY.initial
    return [{"id": e["id"], "name": e["name"], "project": e["project"], "adapter": e["adapter"],
             "design": e["design"], "gym": e["gym"], "camera": e.get("camera"), "initial": e["id"] == initial,
             "hardware_status": bool(e.get("hardware_status")),
             "loaded": REGISTRY.loaded(e["id"]),
             "error": REGISTRY.error(e["id"])} for e in REGISTRY.entries()]


@app.get("/api/r/{rid}/robot")
async def get_robot(rid: str):
    """What the web app needs to know about the robot besides its model (studio.robot.Robot.manifest)."""
    ctx = await robot(rid)
    return await run_in_threadpool(ctx.manifest)


def _hardware(rid: str):
    """(config, monitor or None): robot.toml's [hardware_status] with the person's own settings over it (the Pi's
    address: hardware_status.PERSONAL); no monitor while no address is set."""
    entry = _entry(rid)
    config = entry.get("hardware_status")
    if not config:
        raise HTTPException(404, "no hardware status probe for this robot")
    config = {**config, **hardware_personal(rid)}
    if not config.get("ssh"):
        return config, None
    probe = (REGISTRY.root / entry["toml"]).parent / config["probe"]
    return config, monitor(config["ssh"], probe, config.get("python"))


def _local_hardware_control(request: HTTPConnection) -> bool:
    return (
        request.client is not None
        and request.client.host in ("127.0.0.1", "::1")
        and request.url.hostname in ("127.0.0.1", "::1", "localhost")
    )


def _same_origin_hardware_control(request: HTTPConnection) -> bool:
    scheme = {"ws": "http", "wss": "https"}.get(request.url.scheme, request.url.scheme)
    return (_local_hardware_control(request)
            and request.headers.get("origin") == f"{scheme}://{request.url.netloc}")


@app.get("/api/r/{rid}/hardware")
def get_hardware(rid: str, request: Request, response: Response):
    """Physical hardware telemetry, independent of the simulation model and adapter."""
    config, device = _hardware(rid)
    response.headers["Cache-Control"] = "no-store"
    if device is None:
        return {**no_address(rid), "can_shutdown": False, "can_hold_pose": False,
                "can_control": False, "can_view_camera": False}
    busy = ownership(device.target).locked()
    local = _local_hardware_control(request)
    preparing = preparation(device.target).locked()
    snapshot = device.during_motion() if busy else device.read(preparing=preparing)
    return {**snapshot,
            "preparing_pose": preparing and not busy,
            "can_shutdown": config.get("shutdown") is True and local and not busy,
            "can_hold_pose": bool(config.get("pose_planner")) and local,
            "can_control": bool(config_command(config)) and local,
            "can_view_camera": stream_command(config.get("camera")) is not None and local}


@app.post("/api/r/{rid}/hardware/shutdown", status_code=202)
def shutdown_pi(rid: str, request: Request):
    config, device = _hardware(rid)
    if config.get("shutdown") is not True or device is None:
        raise HTTPException(404, "Pi shutdown is unavailable for this robot.")
    if not _same_origin_hardware_control(request):
        raise HTTPException(403, "Request shutdown from the local Studio page.")
    owner = ownership(device.target)
    if not owner.acquire(blocking=False):
        raise HTTPException(409, "Stop Studio motion control before shutting down the Pi.")
    try:
        device.shutdown()
    except subprocess.TimeoutExpired as e:
        raise HTTPException(504, "The Pi did not confirm shutdown in time. Check its connection before retrying.") from e
    except (OSError, subprocess.SubprocessError) as e:
        raise HTTPException(502, "Studio could not confirm the Pi shutdown request.") from e
    finally:
        shutdown_requested(device.target)
        owner.release()
    return {"state": "scheduled"}


# ---------------------------------------------------------------------------------------------- services
@app.get("/api/r/{rid}/services")
def get_services(rid: str, request: Request):
    """The robot's background programs ([[studio.services]], studio/services.py): running or not, and each one's panel
    (a pairing QR code, a sign-in) for a page opened on this machine only, as a panel may hold a secret."""
    local = _local_hardware_control(request)
    out = []
    for i, service in enumerate(_entry(rid).get("services") or []):
        item = {"index": i, "name": service["name"], "port": service["port"],
                "running": listening(service["port"]) if service["port"] else None, "local": local}
        if service.get("info") and local:
            item["panel"] = service_panel(service)
        out.append(item)
    return out


@app.post("/api/r/{rid}/services/{index}/actions/{action}")
def post_service_action(rid: str, index: int, action: str, request: Request):
    services = _entry(rid).get("services") or []
    if not 0 <= index < len(services) or not services[index].get("info"):
        raise HTTPException(404, "No such service.")
    if not _same_origin_hardware_control(request):
        raise HTTPException(403, "Use the Studio page on this machine.")
    try:
        return run_service_action(services[index], action)
    except KeyError:
        raise HTTPException(409, "That action is not offered now. Reload the panel.")
    except OSError as e:
        raise HTTPException(502, f"Could not start it: {e}")


@app.websocket("/ws/r/{rid}/hardware")
async def ws_hardware_control(ws: WebSocket, rid: str):
    if not _same_origin_hardware_control(ws):
        await ws.close(code=4403)
        return
    try:
        config, device = _hardware(rid)
    except HTTPException:
        await ws.close(code=4404)
        return
    command = config_command(config)
    if device is None or command is None:
        await ws.close(code=4404)
        return
    await ws.accept()
    try:
        planner = (REGISTRY.root / _entry(rid)["toml"]).parent / config["pose_planner"] if config.get("pose_planner") else None
        await run_control(ws, device.target, command, planner, prepare_command=config_command(config, prepare=True))
    finally:
        if ws.client_state != WebSocketState.DISCONNECTED:
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass


@app.websocket("/ws/r/{rid}/hardware/camera")
async def ws_hardware_camera(ws: WebSocket, rid: str):
    """The robot's own camera for the Hardware tab ([hardware_status] camera, studio/hardware_camera.py): each
    picture as a binary JPEG message, then {type: ended, message} if the stream stops by itself."""
    if not _same_origin_hardware_control(ws):
        await ws.close(code=4403)
        return
    try:
        config, device = _hardware(rid)
    except HTTPException:
        await ws.close(code=4404)
        return
    feed = camera_feed(device.target, config.get("camera")) if device is not None else None
    if feed is None:
        await ws.close(code=4404)
        return
    await ws.accept()
    try:
        await show(ws, feed)
    finally:
        if ws.client_state != WebSocketState.DISCONNECTED:
            try:
                await ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass


# ---------------------------------------------------------------------------------------------- model
@app.get("/api/r/{rid}/model")
async def get_model(rid: str):
    ctx = await robot(rid)
    return await run_in_threadpool(ctx.model.model_json)


@app.get("/api/r/{rid}/meshes.bin")
async def get_meshes(rid: str):
    ctx = await robot(rid)
    return Response(await run_in_threadpool(ctx.model.mesh_blob), media_type="application/octet-stream")


@app.get("/api/r/{rid}/parts")
async def get_parts(rid: str):
    """Per-part CAD meshes for the assembly view (Robot.parts_json / parts_bin)."""
    ctx = await robot(rid)
    p = await run_in_threadpool(ctx.model.parts_json)
    if p is None:
        raise HTTPException(404, "no per-part CAD export for this robot")
    return p


@app.get("/api/r/{rid}/parts.bin")
async def get_parts_bin(rid: str):
    ctx = await robot(rid)
    b = await run_in_threadpool(ctx.model.parts_blob)
    if b is None:
        raise HTTPException(404, "no per-part CAD export for this robot")
    return Response(b, media_type="application/octet-stream")


async def _ws_robot(ws: WebSocket, rid: str) -> RobotContext | None:
    """The robot of a websocket, or None after closing it (4404 unknown robot, 4503 not loadable)."""
    try:
        ctx = await run_in_threadpool(REGISTRY.get, rid)
    except (UnknownRobot, RobotUnavailable) as e:
        await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
        await ws.close(code=4404 if isinstance(e, UnknownRobot) else 4503)
        return None
    ctx.watch.start()
    return ctx


@app.websocket("/ws/r/{rid}/model")
async def ws_model(ws: WebSocket, rid: str):
    """Sends {type: model, version, error} on connect and whenever the model is rebuilt or fails to (model_watch.py)."""
    await ws.accept()
    ctx = await _ws_robot(ws, rid)
    if ctx is None:
        return
    updates = ctx.watch.subscribe()
    gone = asyncio.create_task(ws.receive_text())  # ends when the client disconnects
    try:
        while True:
            update = asyncio.create_task(updates.get())
            await asyncio.wait({update, gone}, return_when=asyncio.FIRST_COMPLETED)
            if gone.done():
                update.cancel()
                return
            await ws.send_text(json.dumps(update.result()))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        gone.cancel()
        ctx.watch.unsubscribe(updates)


# ---------------------------------------------------------------------------------------------- runs
@app.get("/api/r/{rid}/runs")
async def get_runs(rid: str):
    ctx = await robot(rid)
    return await run_in_threadpool(ctx.runs.list_runs)


@app.get("/api/r/{rid}/runs/{name}/checkpoints")
async def get_checkpoints(rid: str, name: str):
    ctx = await robot(rid)
    if not _run(ctx, name).exists():
        raise HTTPException(404, f"no run {name!r}")
    return await run_in_threadpool(ctx.runs.checkpoints, name)


@app.get("/api/r/{rid}/runs/{name}/metrics")
async def get_metrics(rid: str, name: str):
    ctx = await robot(rid)
    _run(ctx, name)
    return await run_in_threadpool(ctx.runs.metrics, name)


@app.get("/api/r/{rid}/runs/{name}/clip.json")
async def get_clip_meta(rid: str, name: str):
    """The run's last stretch of every streamed env, as its trainer keeps it (robogym/stream.py: stream_clip.json and
    .bin), for replaying a run that trains on another machine: {n_envs, nq, row_size, steps, dt, written_at}."""
    ctx = await robot(rid)
    f = _run(ctx, name) / "stream_clip.json"
    if not f.exists():
        raise HTTPException(404, f"no stream clip for {name!r}")
    return json.loads(f.read_text())


@app.get("/api/r/{rid}/runs/{name}/clip.bin")
async def get_clip_data(rid: str, name: str):
    """The clip's rows: float32, steps x n_envs x row_size, oldest first."""
    ctx = await robot(rid)
    f = _run(ctx, name) / "stream_clip.bin"
    if not f.exists():
        raise HTTPException(404, f"no stream clip for {name!r}")
    return Response(f.read_bytes(), media_type="application/octet-stream")


@app.get("/api/r/{rid}/runs/{name}/report")
async def get_report(rid: str, name: str):
    """The run's vetting report (servo loads against their ratings, tracking per command), if its trainer writes one."""
    ctx = await robot(rid)
    _run(ctx, name)
    r = await run_in_threadpool(ctx.runs.report, name)
    if r is None:
        raise HTTPException(404, f"no vetting report for {name!r}")
    return r


# ---------------------------------------------------------------------------------------------- training
class TrainRequest(BaseModel):
    name: str
    target: str  # a Robot.targets id: where to train
    task: str  # a Robot.tasks id
    total_steps: float = Field(50e6, gt=0)
    n_envs: int = Field(64, ge=1)
    resume: bool = False
    seed: int = 0
    dry_run: bool = False  # a remote target with a dry run: print what it would do, touch nothing


class FollowRequest(BaseModel):
    name: str
    target: str


@app.get("/api/r/{rid}/train")
async def train_status(rid: str):
    ctx = await robot(rid)
    return await run_in_threadpool(ctx.trainer.status)


@app.post("/api/r/{rid}/train/start")
async def train_start(rid: str, req: TrainRequest):
    ctx = await robot(rid)
    _run(ctx, req.name)
    if req.task not in {t.id for t in ctx.robot.tasks}:
        raise HTTPException(422, f"unknown task {req.task!r}")
    try:
        target = ctx.robot.target(req.target)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if req.n_envs > target.max_envs:
        raise HTTPException(422, f"at most {target.max_envs} envs on {target.label}")
    try:
        return await run_in_threadpool(ctx.trainer.start, req.name, req.target, req.task, req.total_steps, req.n_envs,
                                       req.resume, req.seed, req.dry_run)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.post("/api/r/{rid}/train/follow")
async def train_follow(rid: str, req: FollowRequest):
    """Mirror a run already going on a remote target into runs/<name> (e.g. after the studio restarted)."""
    ctx = await robot(rid)
    _run(ctx, req.name)
    try:
        return await run_in_threadpool(ctx.trainer.follow, req.name, req.target)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.post("/api/r/{rid}/train/stop")
async def train_stop(rid: str, force: bool = False):
    ctx = await robot(rid)
    return await run_in_threadpool(ctx.trainer.stop, force)


@app.get("/api/r/{rid}/remote/{target}")
async def remote_status(rid: str, target: str):
    """A remote training target's server: its GPUs (memory, use) and the runs started there (Robot.remote_status)."""
    ctx = await robot(rid)
    try:
        t = ctx.robot.target(target)
    except ValueError as e:
        raise HTTPException(404, str(e))
    try:
        status = await asyncio.wait_for(run_in_threadpool(ctx.robot.remote_status, t), timeout=45)
    except asyncio.TimeoutError:
        raise HTTPException(504, f"{t.where or t.label} did not answer in 45 s")
    except (Exception, SystemExit) as e:  # noqa: BLE001  ssh errors, missing profiles: shown in the panel
        raise HTTPException(502, f"{type(e).__name__}: {e}")
    if status is None:
        raise HTTPException(404, f"{t.label} has no status to show")
    return status


# ---------------------------------------------------------------------------------------------- camera
CAMERAS: dict[str, Camera] = {}


@app.websocket("/ws/r/{rid}/camera")
async def ws_camera(ws: WebSocket, rid: str):
    """The robot's live camera (robot.toml [camera], studio/camera.py): JSON {type: history|status} messages with
    the chip temperature and the pace, and each 720p still as a binary JPEG message. Needs no model."""
    await ws.accept()
    try:
        cfg = REGISTRY.entry(rid).get("camera")
    except UnknownRobot as e:
        await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
        await ws.close(code=4404)
        return
    if not cfg:
        await ws.send_text(json.dumps({"type": "error", "message": f"{rid}: no [camera] in its robot.toml"}))
        await ws.close(code=4404)
        return
    cam = CAMERAS.get(rid)
    if cam is None or cam.cfg != cfg:
        cam = CAMERAS[rid] = Camera(cfg)
    q = cam.subscribe()
    gone = asyncio.create_task(ws.receive_text())  # ends when the client disconnects
    try:
        while True:
            get = asyncio.create_task(q.get())
            done, _ = await asyncio.wait({get, gone}, return_when=asyncio.FIRST_COMPLETED)
            if gone in done:
                get.cancel()
                break
            msg = get.result()
            await (ws.send_bytes(msg) if isinstance(msg, bytes) else ws.send_text(msg))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        cam.unsubscribe(q)
        gone.cancel()


# ---------------------------------------------------------------------------------------------- policies
@app.websocket("/ws/r/{rid}/live")
async def ws_live(ws: WebSocket, rid: str):
    """Real-time policy: client sends {type: policy|reset|pause}, or a message the robot's live session handles
    ({type: command|push}, and its own, e.g. sit/stand/skills); server sends a frame every step."""
    await ws.accept()
    ctx = await _ws_robot(ws, rid)
    if ctx is None:
        return
    try:
        session = await run_in_threadpool(ctx.policies.live_session)
    except Exception as e:  # noqa: BLE001  e.g. a robot without a training environment
        await ws.send_text(json.dumps({"type": "error", "message": f"no live session: {e}"}))
        await ws.close(code=4503)
        return
    paused = False
    inbox: asyncio.Queue = asyncio.Queue()

    async def receive():
        try:
            while True:
                await inbox.put(json.loads(await ws.receive_text()))
        except (WebSocketDisconnect, RuntimeError):
            await inbox.put(None)

    reader = asyncio.create_task(receive())
    dt = session.env.dt
    next_t = time.perf_counter()
    try:
        while True:
            while not inbox.empty():
                msg = inbox.get_nowait()
                if msg is None:
                    return
                kind = msg.get("type")
                try:
                    if kind == "policy":
                        await run_in_threadpool(session.set_policy, msg["run"], msg["file"])
                        session.reset()
                    elif kind == "reset":
                        session.reset()
                    elif kind == "pause":
                        paused = bool(msg.get("paused", True))
                    elif not await run_in_threadpool(session.handle, msg):
                        raise ValueError(f"unknown message {kind!r}")
                except Exception as e:  # report and keep the session alive
                    await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
            if not paused:
                frame = session.step()
                frame["type"] = "frame"
                await ws.send_text(json.dumps(frame))
            next_t += dt
            delay = next_t - time.perf_counter()
            if delay < -0.25:  # fell far behind (e.g. while loading a policy): don't try to catch up
                next_t = time.perf_counter()
            await asyncio.sleep(max(0.0, delay))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        reader.cancel()


# ---------------------------------------------------------------------------------------------- live training stream
@app.websocket("/ws/r/{rid}/stream/{name}")
async def ws_stream(ws: WebSocket, rid: str, name: str, fps: float = 30.0):
    """Mirror runs/<name>/stream.bin (one row per training env, written by the robot's env; see studio/robot.py).

    Text messages: {type: meta, n_envs, nq, row_size} when the layout is known or changes, and
    {type: status, live, waiting} once a second. Binary messages: snapshots of the whole stream as float64,
    at most `fps` per second. The client can send {type: sample, hz}: the file is then polled at `hz` and
    every distinct snapshot since the last message is sent, concatenated (slow-motion clips need every env step).
    The file is re-read every frame instead of memory-mapped, so a training restart that truncates it is harmless.
    """
    await ws.accept()
    ctx = await _ws_robot(ws, rid)
    if ctx is None:
        return
    try:
        d = ctx.runs.run_dir(name)
    except ValueError:
        await ws.close(code=4400)
        return
    sample_hz = fps

    async def receive():
        nonlocal sample_hz
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                if msg.get("type") == "sample":
                    sample_hz = min(max(float(msg.get("hz", fps)), 1.0), 1000.0)
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass

    reader = asyncio.create_task(receive())
    meta, meta_mtime, last_bytes, last_change, last_status = None, None, None, 0.0, 0.0
    pending: list[bytes] = []
    last_send = 0.0
    try:
        while True:
            now = time.time()
            meta_path, bin_path = d / "stream.json", d / "stream.bin"
            if meta_path.exists() and meta_path.stat().st_mtime != meta_mtime:
                meta_mtime = meta_path.stat().st_mtime
                meta = json.loads(meta_path.read_text())
                await ws.send_text(json.dumps({"type": "meta", **meta}))
                last_bytes = None
                pending.clear()
            if meta and bin_path.exists():
                expected = meta["n_envs"] * meta["row_size"] * 8
                raw = bin_path.read_bytes()
                if len(raw) == expected and raw != last_bytes:
                    if last_bytes is not None:
                        last_change = now
                    last_bytes = raw
                    pending.append(raw)
            if pending and now - last_send >= 1.0 / fps:
                await ws.send_bytes(b"".join(pending))
                pending.clear()
                last_send = now
            if now - last_status > 1.0:
                last_status = now
                await ws.send_text(json.dumps({
                    "type": "status",
                    "waiting": meta is None,
                    "live": now - last_change < 3.0,
                    "training": name in await run_in_threadpool(ctx.trainer.running_names),
                }))
            await asyncio.sleep(1.0 / max(fps, sample_hz))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        reader.cancel()


# ---------------------------------------------------------------------------------------------- checks
class ChecksRequest(BaseModel):
    only: list[str] | None = None  # checks.run --only; none: every check
    full: bool = False  # also motion-full


def _checks(rid: str):
    _entry(rid)
    return REGISTRY.checks(rid)


@app.get("/api/r/{rid}/checks")
async def get_checks(rid: str):
    """The robot's latest design-check report (checks.run's report.json), earlier results of the checks it did not
    run, the pictures, and the re-run job (studio/checks_view.py)."""
    store = _checks(rid)
    return await run_in_threadpool(store.state)


@app.post("/api/r/{rid}/checks/run")
async def run_checks(rid: str, req: ChecksRequest):
    """Start `python -m checks.run <design> --quick [--only ...]` in the background; poll GET .../checks for it."""
    store = _checks(rid)
    try:
        return await run_in_threadpool(store.run, req.only, True, req.full)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.post("/api/r/{rid}/checks/stop")
async def stop_checks(rid: str):
    store = _checks(rid)
    return await run_in_threadpool(store.stop)


@app.get("/api/r/{rid}/checks/pictures/{path:path}")
async def get_check_picture(rid: str, path: str):
    store = _checks(rid)
    try:
        f, kind = await run_in_threadpool(store.picture, path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, f"no picture {e}")
    return FileResponse(f, media_type=kind, headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------------------------- build
def _build(rid: str):
    _entry(rid)
    return REGISTRY.build(rid)


@app.get("/api/r/{rid}/build/docs")
async def get_docs(rid: str):
    return await run_in_threadpool(_build(rid).docs)


@app.get("/api/r/{rid}/build/doc")
async def get_doc(rid: str, path: str):
    store = _build(rid)
    try:
        return await run_in_threadpool(store.doc, path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, f"no document {e}")


@app.get("/api/r/{rid}/build/file")
async def get_build_file(rid: str, path: str):
    """An image a document shows (inside the robot's folder)."""
    store = _build(rid)
    try:
        f, kind = await run_in_threadpool(store.file, path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, f"no file {e}")
    return FileResponse(f, media_type=kind)


async def _electronics_file(rid: str) -> Path:
    """The robot's electronics.json (robot.toml [studio] electronics, an electronics.json beside it, or the adapter's
    Robot.electronics)."""
    e = _entry(rid)
    p = REGISTRY.root / e["electronics"] if e.get("electronics") else None
    if p is None and REGISTRY.loaded(rid):
        p = (await robot(rid)).robot.electronics
    if p is None or not Path(p).exists():
        raise HTTPException(404, "no electronics description for this robot: write electronics.json beside its "
                                 "robot.toml (see studio/README.md, Electronics)")
    return Path(p)


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as err:
        raise HTTPException(422, f"{p.name} is not valid JSON: {err}")


@app.get("/api/r/{rid}/electronics")
async def get_electronics(rid: str):
    """Wiring diagram and parts list: the robot's electronics.json, read fresh so edits show on reload. The robot's
    model is not loaded for it."""
    return _read_json(await _electronics_file(rid))


BENCH_TYPES = {".glb": "model/gltf-binary", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".svg": "image/svg+xml", ".webp": "image/webp"}


@app.get("/api/r/{rid}/electronics/bench")
async def get_bench(rid: str):
    """The board assembly: electronics.json's `bench` names a bench.json (the boards laid out with every wire, as a GLB
    and pictures, written by the robot's own script). Its paths come back relative to electronics.json's folder, for
    /electronics/file; a bench not built yet is a 404 that says how to build it."""
    f = await _electronics_file(rid)
    spec = _read_json(f).get("bench")
    if not spec:
        raise HTTPException(404, "no board assembly for this robot: electronics.json names no `bench`")
    spec = {"file": spec} if isinstance(spec, str) else spec
    m = (f.parent / spec["file"]).resolve()
    if not m.is_relative_to(REGISTRY.root.resolve()):
        raise HTTPException(400, f"{spec['file']} is outside the repository")
    if not m.exists():
        how = f": run {spec['build']}" if spec.get("build") else ""
        raise HTTPException(404, f"the board assembly is not built yet ({spec['file']}){how}")
    man = _read_json(m)
    rel = lambda name: os.path.relpath(m.parent / name, f.parent)  # noqa: E731
    return {"glb": rel(man["glb"]) if man.get("glb") else None,
            "pictures": [{"path": rel(p["file"]), "caption": p.get("caption", "")} for p in man.get("pictures", [])],
            "note": spec.get("note"), "build": spec.get("build"), "built": man.get("built"), "source": man.get("source")}


@app.get("/api/r/{rid}/electronics/file")
async def get_electronics_file(rid: str, path: str):
    """A board-assembly file (its GLB or a picture), relative to electronics.json's folder, inside the repository."""
    f = await _electronics_file(rid)
    p = (f.parent / path).resolve()
    kind = BENCH_TYPES.get(p.suffix.lower())
    if not p.is_relative_to(REGISTRY.root.resolve()) or kind is None:
        raise HTTPException(400, f"not a board-assembly file: {path!r}")
    if not p.is_file():
        raise HTTPException(404, f"no file {path}")
    return FileResponse(p, media_type=kind, headers={"Cache-Control": "no-cache"})


def _perfboard_files(f: Path) -> tuple[Path | None, Path | None]:
    """The perfboard layout electronics.json `f` names and the assembly round it, inside the repository: `perfboard`
    is the layout (a tools/perfboard.html design, relative to it) or {"layout": ..., "assembly": ...}."""
    try:
        named = _read_json(f).get("perfboard")
    except HTTPException:
        return None, None
    if isinstance(named, str):
        named = {"layout": named}
    if not isinstance(named, dict):
        return None, None
    root = REGISTRY.root.resolve()
    inside = lambda n: (f.parent / n).resolve() if n and (f.parent / n).resolve().is_relative_to(root) else None  # noqa: E731
    return inside(named.get("layout")), inside(named.get("assembly"))


def _perfboard_file(f: Path) -> Path | None:
    return _perfboard_files(f)[0]


@app.get("/api/r/{rid}/electronics/perfboard")
async def get_perfboard(rid: str):
    """The hub's perfboard layout electronics.json names (`perfboard`): the Perfboard Planner's own JSON
    (tools/perfboard.html, Save), drawn in 3D by the Electronics tab's hub view, with the assembly round it as its
    `assembly` when one is named; read fresh so a saved layout shows on reload."""
    p, a = _perfboard_files(await _electronics_file(rid))
    if p is None:
        raise HTTPException(404, "no perfboard layout for this robot: electronics.json names no `perfboard`")
    if not p.is_file():
        raise HTTPException(404, f"no file {p.name}: save it from tools/perfboard.html")
    doc = _read_json(p)
    if a is not None and a.is_file():
        doc["assembly"] = _read_json(a)  # the boards round the hub, for the 3D view
    return doc


@app.get("/api/perfboards")
def get_perfboards():
    """Every robot with a perfboard layout (electronics.json's `perfboard`), for the hub view's board menu: its id,
    name and the layout's own name. No robot's model is loaded for it."""
    out = []
    for e in REGISTRY.entries():
        f = REGISTRY.root / e["electronics"] if e.get("electronics") else None
        p = _perfboard_file(f) if f is not None and f.is_file() else None
        if p is None or not p.is_file():
            continue
        try:
            label = json.loads(p.read_text()).get("name") or e["name"]
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"rid": e["id"], "robot": e["name"], "label": label})
    return out


@app.get("/api/r/{rid}/build/bom")
async def get_bom(rid: str):
    """The bill of materials: the priced one if the robot has it, and its bought and printed parts from the CAD."""
    return await run_in_threadpool(_build(rid).bom)


# ---------------------------------------------------------------------------------------------- the first robot
def _initial() -> str:
    rid = REGISTRY.initial
    if rid is None:
        raise HTTPException(404, "no robot in this repository")
    return rid


@app.get("/api/robot")
async def legacy_robot():
    """The robot the studio opened first (before robot-scoped routes)."""
    return await get_robot(_initial())


@app.get("/api/model")
async def legacy_model():
    return await get_model(_initial())


@app.get("/api/meshes.bin")
async def legacy_meshes():
    return await get_meshes(_initial())


@app.get("/api/parts")
async def legacy_parts():
    return await get_parts(_initial())


@app.get("/api/parts.bin")
async def legacy_parts_bin():
    return await get_parts_bin(_initial())


@app.get("/api/runs")
async def legacy_runs():
    return await get_runs(_initial())


# ---------------------------------------------------------------------------------------------- web app
class WebApp(StaticFiles):
    """web/dist: index.html is asked for again every time (it names the hashed bundles of the latest build)."""

    def file_response(self, full_path, *args, **kwargs):
        response = super().file_response(full_path, *args, **kwargs)
        if str(full_path).endswith(".html"):
            response.headers["Cache-Control"] = "no-cache"
        return response


WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
if WEB_DIST.exists():
    app.mount("/", WebApp(directory=WEB_DIST, html=True), name="web")
