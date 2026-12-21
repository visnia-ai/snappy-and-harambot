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
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from aiohttp import web  # noqa: E402

from controller import Controller, Safety  # noqa: E402
from pi_shutdown import KEY, Pairing, ShutdownSession, poweroff  # noqa: E402
from style import DANCE, RUNTIME_INSETS, SWING  # noqa: E402


def drive_limits(args):
    # Preserve the meaning of an existing service's explicit --motion-limit.
    common = args.motion_limit
    plans = getattr(args, "plan_limit", None) or common
    policies = getattr(args, "policy_limit", None) or common
    roll = getattr(args, "roll_limit", None)
    flip = getattr(args, "backflip_limit", None)
    gait = getattr(args, "gait_trial_limit", None)
    return Safety(motion_limit=plans * 10 if plans else Safety.motion_limit, roll_limit=roll*10 if roll else None,
                  backflip_limit=flip*10 if flip else None,
                  gait_trial_limit=gait*10 if gait else None,
                  policy_limit=policies * 10 if policies else Safety.policy_limit)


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
    safety = drive_limits(args)
    ctl = Controller(servos, imu, robot, verified, safety, log_dir=HERE / ("logs_fake" if args.fake else "logs"),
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
    shutdown = ShutdownSession(request.app.get("shutdown"))

    async def push():
        while not ws.closed:
            with ctl.lock:
                snap = ctl.snapshot()
                if snap.get("handover"):
                    snap["handover"]["owner"] = ctl.hand is not None and ctl.hand.owner is ws
                if getattr(ctl,"stairs",None) and ctl.stairs.owner is ws:
                    snap["stair_token"] = ctl.stairs.token
                shutdown.advertise(snap, ctl._generation)
            snap["policies"] = policies(pol_dir)
            await ws.send_str(json.dumps({"state": snap}))
            await asyncio.sleep(0.1)

    pusher = asyncio.create_task(push())
    loop = asyncio.get_running_loop()
    pending = None
    cancelled = threading.Event()
    last_seen = time.monotonic()

    def current(token):
        # Another controller's heartbeat must never start a delayed move.
        return not token.is_set() and time.monotonic() - last_seen <= ctl.safety.link_stop_s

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
            if op == "shutdown":
                if pending is not None and not pending.done():
                    await ws.send_str(json.dumps({"reply": "shutdown: busy"}))
                else:
                    await run(op, shutdown.consume(ctl, m))
                continue
            last_seen = time.monotonic()
            ctl.heartbeat(ws)
            if op == "heartbeat":
                continue
            if op == "command":
                ctl.set_command(m.get("fwd", 0.0), m.get("side", 0.0), m.get("turn", 0.0), who=ws, arm=m.get("arm"))
                continue
            # Keep receiving STOP and heartbeats on this same socket during a slow request.
            if pending is not None and not pending.done():
                if op not in ("stop", "hold", "lower"):
                    await ws.send_str(json.dumps({"reply": "busy, wait for the pending request"}))
                    continue
                cancelled.set()
            slow = op in ("stairs", "stair_probe", "torque_on", "getup", "sitdown", "policy", "imu_level", "imu_nose")
            if slow:
                cancelled = threading.Event()
            fn = {"torque_on": lambda token=cancelled: ctl.torque_on(token), "stop": lambda: ctl.stop("stop button"),
                  "hold": lambda: ctl.hold("hold button"), "lower": lambda: ctl.lower(),
                  "pose": lambda: ctl.pose(m.get("name", "home"), float(m.get("seconds", 2.0))),
                  "stairs": lambda m=m, token=cancelled: ctl.stair_command(
                      m.get("action"), m.get("token"), ws, lambda: current(token), m.get("distance_cm")),
                  "stair_probe": lambda m=m, token=cancelled: ctl.stair_probe(
                      confirmed=m.get("confirmed"), aligned=m.get("aligned"), current=lambda: current(token)),
                  "getup": lambda token=cancelled: ctl.plan_move("getup", current=lambda: current(token)),
                  "sitdown": lambda token=cancelled: ctl.plan_move("sitdown", current=lambda: current(token)),
                  "policy": lambda m=m, token=cancelled: ctl.start_policy(str(pol_dir / m["name"]), float(m.get("seconds", 2.0)),
                                                         open_loop=bool(m.get("open_loop")), duration_s=m.get("duration_s"), who=ws,
                                                         confirm_roll=m.get("confirm_roll",False),
                                                         confirm_backflip=m.get("confirm_backflip",False),
                                                         confirm_recovery=m.get("confirm_recovery",False),
                                                         confirm_script=m.get("confirm_script"), current=lambda: current(token)),
                  "grasp": lambda: ctl.grasp_action(m.get("action"), who=ws, confirmed=m.get("confirmed")),
                  "imu_level": lambda: ctl.imu_calibrate("level"), "imu_nose": lambda: ctl.imu_calibrate("nose"),
                  "move": lambda: ctl.set_move(int(m.get("value", 0))),
                  "torque_limit": lambda: ctl.manual_limit(int(m["value"])),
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
        ctl.release(ws)
    return ws


async def state(request):
    """The controller's state, read-only (no heartbeat: a reader here never keeps a policy alive), with each joint's
    bus ID: for Robot Studio's Hardware tab, through studio_probe.py on the Pi."""
    ctl = request.app["ctl"]
    return web.json_response(ctl.snapshot())


async def index(request):
    return web.FileResponse(HERE / "web" / "index.html")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="servo bus serial port (default: calibration.json's)")
    ap.add_argument("--policies", default=str(Path.home() / "policies"), help="folder of robogym runs")
    ap.add_argument("--http", type=int, default=8080)
    ap.add_argument("--fake", action="store_true", help="simulated servos and IMU")
    for arg, help_text in (
        ("motion", "legacy common percentage, overridden by either specific option"),
        ("plan", "get-up, sit-down, staged transitions, returns and open-loop playback (default 60)"),
        ("policy", "closed-loop policies after entry (default 100)"),
        ("roll", "confirmed single barrel roll only (default same as policy)"),
        ("backflip", "confirmed single backflip only (default same as policy)"),
        ("gait-trial", "raised walk and stride carry trials only (default same as policy)"),
    ):
        ap.add_argument(f"--{arg}-limit", type=int, choices=range(30, 101), metavar="30-100", help=help_text)
    for name, task in (("swing", SWING), ("dance", DANCE)):
        ap.add_argument(f"--{name}-inset-mm", type=int, choices=RUNTIME_INSETS[task], default=0,
                        help=f"experimental middle-foot inset for {task} only (default 0)")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    ctl = build(args)
    ctl.find_left_on()
    folder = Path(args.policies).expanduser()
    if not args.fake and not ctl.left_on and not ctl.torque_unknown:
        ctl.prepare_planner()
        for name in policies(folder):
            try:
                ctl.prepare_policy(folder / name)
                print(f"ready: {name}", flush=True)
            except Exception as exc:
                print(f"could not preload {name}: {exc}", flush=True)
    ctl.start()
    app = web.Application()
    app["ctl"], app["policies"] = ctl, folder
    if not args.fake and KEY.is_file():
        app["shutdown"] = Pairing(KEY, poweroff)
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
