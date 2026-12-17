"""Snappy's runtime on the Pi: the control loop and a small web page to drive it from a phone or laptop on the same
network (http://snappy.local:8080). The page sends a heartbeat several times a second; the loop's watchdog stops
walking and then holds when it goes quiet (controller.py).

    ~/snappy/bin/python ~/snappy-runtime/server.py [--policies ~/policies] [--fake]

--fake runs on simulated servos and IMU (fake.py), for trying the page and the loop anywhere."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aiohttp import web  # noqa: E402

from controller import Controller, Safety  # noqa: E402
from style import DANCE, RUNTIME_INSETS, SWING  # noqa: E402


def build(args):
    import hd1910 as hd
    from hardware import Imu, Servos
    robot = json.loads((HERE / "robot.json").read_text())
    cal = json.loads((HERE / "calibration.json").read_text())
    if args.fake:
        from fake import FakeImu, FakePort
        bus = hd.Bus(FakePort({c["id"]: c for c in cal["joints"].values()}))
        imu = FakeImu(cal["imu"]["R"])
    else:
        bus = hd.Bus.open(args.port or cal["port"], timeout=0.002)
        # 2026-12-15: a write limit again (the 14 Dec "None" undone): a port stuck for a whole frame is caught; a
        # spurious pyserial timeout (raised after the packet went out) is counted, not fatal (Servos._send)
        bus.port.write_timeout = 0.02
        # the IMU thread runs Python between its I2C reads: with the default 5 ms GIL switch interval it can hold the
        # control loop off for 5 ms at a time (frames of 17-19 ms, write timeouts, 2026-12-14); 0.5 ms hands it back
        sys.setswitchinterval(0.0005)
    servos = Servos(bus, robot["joints"], cal["joints"])
    if not args.fake:
        imu = Imu(cal["imu"]["R"], quiet=servos.lock)       # the chip is read only while no servo replies
    verified = bool(cal["imu"].get("verified")) or args.fake          # (the fake IMU is level by construction)
    ctl = Controller(servos, imu, robot, verified, Safety(), log_dir=HERE / ("logs_fake" if args.fake else "logs"),
                     insets_mm={SWING: args.swing_inset_mm, DANCE: args.dance_inset_mm})
    return ctl


def policies(folder: Path):
    if not folder.exists():
        return []
    return sorted(p.parent.name for p in folder.glob("*/policy.json") if (p.parent / "policy.onnx").exists())


async def ws_handler(request):
    ctl: Controller = request.app["ctl"]
    ws = web.WebSocketResponse(heartbeat=2.0)
    await ws.prepare(request)
    pol_dir = request.app["policies"]

    async def push():
        while not ws.closed:
            snap = ctl.snapshot()
            snap["policies"] = policies(pol_dir)
            await ws.send_str(json.dumps({"state": snap}))
            await asyncio.sleep(0.1)

    pusher = asyncio.create_task(push())
    loop = asyncio.get_running_loop()
    pending = None
    cancelled = threading.Event()

    async def run(op, fn):
        try:
            reply = await loop.run_in_executor(None, fn) if fn else f"unknown request {op!r}"
        except Exception as e:
            reply = f"request failed ({e})"
        if not ws.closed:
            await ws.send_str(json.dumps({"reply": f"{op}: {reply}"}))

    try:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            m = json.loads(msg.data)
            op = m.get("op")
            ctl.heartbeat()
            if op == "heartbeat":
                continue
            if op == "command":
                ctl.set_command(m.get("fwd", 0.0), m.get("side", 0.0), m.get("turn", 0.0))
                continue
            # Keep receiving STOP and heartbeats on this same socket during a slow request.
            if pending is not None and not pending.done():
                if op not in ("stop", "hold"):
                    await ws.send_str(json.dumps({"reply": "busy, wait for the pending request"}))
                    continue
                cancelled.set()
            slow = op in ("torque_on", "getup", "sitdown", "policy", "imu_level", "imu_nose")
            if slow:
                cancelled = threading.Event()
            fn = {"torque_on": lambda token=cancelled: ctl.torque_on(token), "stop": lambda: ctl.stop("stop button"),
                  "hold": lambda: ctl.hold("hold button"),
                  "pose": lambda: ctl.pose(m.get("name", "home"), float(m.get("seconds", 2.0))),
                  "getup": lambda: ctl.plan_move("getup"), "sitdown": lambda: ctl.plan_move("sitdown"),
                  "policy": lambda m=m: ctl.start_policy(str(pol_dir / m["name"]), float(m.get("seconds", 2.0)),
                                                         open_loop=bool(m.get("open_loop"))),
                  "imu_level": lambda: ctl.imu_calibrate("level"), "imu_nose": lambda: ctl.imu_calibrate("nose"),
                  "move": lambda: ctl.set_move(int(m.get("value", 0))),
                  "torque_limit": lambda: ctl.set_torque_limit(int(m["value"])),
                  "rate": lambda: ctl.set_rate(float(m["value"]))}.get(op)
            if slow:
                pending = asyncio.create_task(run(op, fn))
            else:
                await run(op, fn)
    finally:
        pusher.cancel()
        cancelled.set()
        if pending:
            await asyncio.gather(pending, return_exceptions=True)
    return ws


async def state(request):
    """The controller's state, read-only (no heartbeat: a reader here never keeps a policy alive), with each joint's
    bus ID: for Robot Studio's Hardware tab, through studio_probe.py on the Pi."""
    ctl = request.app["ctl"]
    return web.json_response(ctl.snapshot())


async def index(request):
    return web.FileResponse(HERE / "web" / "index.html")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="servo bus serial port (default: calibration.json's)")
    ap.add_argument("--policies", default=str(Path.home() / "policies"), help="folder of robogym runs")
    ap.add_argument("--http", type=int, default=8080)
    ap.add_argument("--fake", action="store_true", help="simulated servos and IMU")
    for name, task in (("swing", SWING), ("dance", DANCE)):
        ap.add_argument(f"--{name}-inset-mm", type=int, choices=RUNTIME_INSETS[task], default=0,
                        help=f"experimental middle-foot inset for {task} only (default 0)")
    args = ap.parse_args()
    ctl = build(args)
    ctl.start()
    app = web.Application()
    app["ctl"], app["policies"] = ctl, Path(args.policies).expanduser()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/state", state)
    try:
        web.run_app(app, port=args.http, print=lambda s: print(s, flush=True))
    finally:
        ctl.stop("server stopped")
        ctl.close()


if __name__ == "__main__":
    main()
