"""Paired iPhone remote. Run from ~/harambot/hardware on the Pi.

The phone sends newline-delimited JSON over TLS. Replies are a four-byte network
length followed by JSON or, on a separate connection, one complete JPEG.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import secrets
import ssl
import struct
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from statistics import median

# The installer gives the phone its own copy of this entry point on the Pi,
# leaving the installed Studio and keyboard controllers untouched.
if Path(__file__).with_name("harambot_runtime").joinpath("phone_control.py").is_file():
    from harambot_runtime import phone_control as control
else:
    from harambot_runtime import studio_control as control

CONFIG = Path.home() / ".config" / "harambot-phone"
PORT = 8770
MAX_FRAME = 4 << 20
IDLE_SAMPLE_SECONDS = 10
HOLD_BEAT = 0.3  # s between the neutral inputs that keep a held runtime's contact watchdog fed


def credentials(directory: Path, *, create=False):
    key, cert, token = (directory / name for name in ("key.pem", "cert.pem", "token"))
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not cert.exists():
            subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                            "-nodes", "-days", "3650", "-subj", "/CN=harambot.local", "-keyout", str(key),
                            "-out", str(cert)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if not token.exists():
            token.write_bytes(secrets.token_bytes(32))
    secret = token.read_bytes()
    if len(secret) != 32:
        raise ValueError("Invalid pairing secret")
    pin = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).digest()
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(cert, key)
    return tls, pin, secret


def tick():
    return time.monotonic_ns() // 1_000_000


async def send(writer, payload):
    if not isinstance(payload, bytes):
        payload = json.dumps(payload, allow_nan=False).encode()
    writer.write(struct.pack("!I", len(payload)) + payload)
    await asyncio.wait_for(writer.drain(), 1)


async def receive(reader, timeout):
    line = await asyncio.wait_for(reader.readline(), timeout)
    if not line:
        raise ConnectionError
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("Expected an object")
    return data


def heartbeat(data):
    message = motion_input(data)
    # The obstacle view: the head a little higher, in Stand and through Walk, for as long as the phone asks.
    look = control.look_input(data.get("look"))
    if look:
        message["look"] = look
    return message


def motion_input(data):
    direction, speed = data.get("direction"), data.get("speed")
    if "pose" in data:
        if direction is not None or type(speed) not in (float, int) or speed != 0:
            raise ValueError("Stand controls require neutral walking input.")
        control.pose_input(data["pose"])
        return {"type": "heartbeat", "direction": None, "pose": data["pose"]}
    if isinstance(direction, dict):
        control.walk_input(direction, speed)
        return {"type": "heartbeat", "direction": direction}
    if direction is None and type(speed) in (float, int) and speed == 0:
        return {"type": "heartbeat", "direction": None}
    if speed is None:
        raise ValueError("Invalid speed")
    control.walk_input(direction, speed)
    return {"type": "heartbeat", "direction": direction, "speed": round(speed, 3)}


def walk_limits(bundle, tasks):
    """Use the exact envelope of the loaded policy for the phone's speed readout."""
    import numpy as np

    if "walk" not in tasks:
        return None
    with np.load(bundle / tasks["walk"]) as walk:
        back, forward = walk["vx_range"]
        right, left = walk["vy_range"]
        turn = float(walk["wz_range"][1])  # rad/s at full joystick turn: the phone's dead reckoning between views
    return dict(forward=float(forward), backward=-float(back), left=float(left), right=-float(right), turn=turn,
                minimum=control.SPEED_RANGE[0], maximum=control.SPEED_RANGE[1])


def idle_voltage():
    """Use Studio's read-only, checksum-verified snapshot only while the phone is idle."""
    import servo_bench
    from studio_probe import exclusive_uart, read_servos

    with exclusive_uart(servo_bench) as fd:
        servos = read_servos(fd, servo_bench)["servos"]
    volts = []
    for servo in servos.values():
        if servo["state"] not in ("online", "fault") or servo.get("reason") == "corrupt_reply":
            continue
        load, voltage = servo.get("load_pct"), servo.get("voltage_v")
        if load is None or not math.isfinite(load):
            continue
        if abs(load) > 5:  # As in Studio, wait until the rail is lightly loaded.
            return None
        if voltage is not None and math.isfinite(voltage) and voltage > 0:
            volts.append(voltage)
    return median(volts) if volts else None


@contextmanager
def schedule_shutdown():
    """Exclude Studio and keyboard sessions through poweroff. Read only, never change torque."""
    import servo_bench
    from pose_setup_pi import configuration, locked_servos, torque_mismatches
    from studio_probe import exclusive_uart

    cfg, _, _ = configuration()
    with exclusive_uart(servo_bench) as fd:
        servos = locked_servos(cfg, fd)
        if set(servos.ids) != set(servo_bench.HARAMBOT_IDS) or torque_mismatches(servos, 0):
            raise RuntimeError("Could not verify torque off on every servo. Check Harambot before shutdown.")
        subprocess.run(["sudo", "-n", "/usr/bin/systemd-run", "--quiet", "--unit=harambot-phone-shutdown",
                        "--on-active=3s", "--timer-property=AccuracySec=100ms", "/usr/sbin/shutdown", "-h", "now"],
                       check=True, timeout=4)
        yield


def idle_torque_off():
    """Read back every installed servo with the same exclusive lock as shutdown."""
    import servo_bench
    from pose_setup_pi import configuration, locked_servos, torque_mismatches
    from studio_probe import exclusive_uart

    cfg, _, _ = configuration()
    with exclusive_uart(servo_bench) as fd:
        servos = locked_servos(cfg, fd)
        return set(servos.ids) == set(servo_bench.HARAMBOT_IDS) and not torque_mismatches(servos, 0)


async def start_motion():
    return await asyncio.create_subprocess_exec(
        sys.executable, "-u", "-m", control.__name__, "--phone",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )


async def start_camera():
    return await asyncio.create_subprocess_exec(
        "nice", "-n", "10", "rpicam-vid", "--nopreview", "--timeout", "0", "--codec", "mjpeg",
        "--width", "640", "--height", "480", "--framerate", "15", "--quality", "70",
        "--rotation", "180", "--flush", "--output", "-",
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, limit=MAX_FRAME,
    )


async def camera(reader, writer):
    process = await start_camera()

    async def stream():
        timeout = 12
        while True:
            frame = await asyncio.wait_for(process.stdout.readuntil(b"\xff\xd9"), timeout)
            if not frame.startswith(b"\xff\xd8") or len(frame) > MAX_FRAME:
                raise ValueError("Bad camera frame")
            await send(writer, frame)
            timeout = 4

    gone = asyncio.create_task(reader.read(1))
    view = asyncio.create_task(stream())
    try:
        done, _ = await asyncio.wait((view, gone), return_when=asyncio.FIRST_COMPLETED)
        if view in done:
            view.result()
    finally:
        gone.cancel()
        view.cancel()
        await asyncio.gather(view, gone, return_exceptions=True)
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
        try:
            await asyncio.wait_for(process.communicate(), 2)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()


class NoPhone:
    """Takes the runtime's events while no phone is connected."""

    def write(self, _):
        pass

    async def drain(self):
        pass

    def close(self):
        pass

    def is_closing(self):
        return False


class Session:
    """One motion session. With a `remote` it outlives the phone's connection: once the robot is up, a phone that
    quits, sleeps or drops off Wi-Fi leaves torque on, and the next connection takes the session over. Only Stop,
    the runtime's own safety stops and this service ending release torque."""

    def __init__(self, reader, writer, policies, limits=None, remote=None):
        self.reader, self.writer = reader, writer
        self.remote = remote
        self.last_state = self.ended = self.keeper = None
        self.dj = False
        self.last_dj = None
        self.checking_stop = False
        self.verified_off = False
        self.dj_rejoining = False
        self.handshaking = False
        self.idle_v = None  # the last reading at rest before this session: the phone's charge estimate
        self.preview = policies
        self.limits = limits
        self.motion = self.events = None
        self.stopping = self.can_walk = False
        self.stand_id = None
        self.policies = []
        self.voltage_v = None
        self.next_probe = 0.0
        self.probe = None

    async def forward(self, message):
        self.motion.stdin.write(json.dumps(message).encode() + b"\n")
        await asyncio.wait_for(self.motion.stdin.drain(), 0.4)

    async def observe(self):
        try:
            timeout = 20
            while True:
                event = await receive(self.motion.stdout, timeout)
                kind = event["type"]
                if kind == "pulse":
                    self.voltage_v = event.get("voltage_v")
                    continue
                if kind in ("ready", "state"):
                    timeout = 4
                    self.can_walk = event["can_walk"]
                    self.stand_id = event.get("stand_id") if event["state"] == "stand" else None
                    self.policies = event["policies"]
                    self.last_state = dict(event, type="state")
                if kind == "ended":
                    self.stopping = True
                    self.ended = event
                    await asyncio.wait_for(self.motion.wait(), 5)
                    self.motion = None
                    self.voltage_v = None
                    self.next_probe = 0.0
                    if not self.handshaking:
                        await send(self.writer, event)
                    return
                if kind == "dj":
                    if self.dj_rejoining and event["stage"] in ("preparing", "ready", "playing", "tail"):
                        continue
                    self.dj_rejoining = False
                    self.last_dj = event
                    if not self.dj:
                        continue
                if not self.handshaking and kind != "direction":
                    await send(self.writer, event)
                    if (kind in ("ready", "state") and self.dj and self.last_dj
                            and self.last_dj["stand_id"] == self.stand_id):
                        await send(self.writer, self.last_dj)
        except Exception:
            # An unexpected runtime exit is never a torque-off acknowledgement.
            self.writer.close()

    async def pings(self):
        while True:
            # Keep heartbeats running independently of the read-only UART snapshot.
            if self.next_probe is not None and time.monotonic() >= self.next_probe:
                if self.probe is None:
                    self.probe = asyncio.create_task(asyncio.to_thread(idle_torque_off if self.dj else idle_voltage))
                elif self.probe.done():
                    try:
                        result = self.probe.result()
                    except Exception:  # Busy UART or incomplete readback leaves torque unverified.
                        result = None
                    self.probe = None
                    self.next_probe = time.monotonic() + IDLE_SAMPLE_SECONDS
                    if self.dj:
                        self.verified_off = result is True
                        event = {"type": "ended" if self.checking_stop else "torque",
                                 "torque_off": result is True}
                        if self.checking_stop and result is not True:
                            event["message"] = "No controllable session. Use the physical cutoff."
                        self.checking_stop = False
                        await send(self.writer, event)
                    else:
                        self.voltage_v = result
            await asyncio.sleep(0.15)
            await send(self.writer, {"type": "ping", "tick": tick(), "voltage_v": self.voltage_v})

    async def pause_probes(self):
        if self.next_probe is not None and self.voltage_v is not None:
            self.idle_v = self.voltage_v
        self.next_probe = self.voltage_v = None
        if self.probe:
            # A worker thread retains the exclusive UART lock even if its task is cancelled.
            await asyncio.gather(self.probe, return_exceptions=True)
            self.probe = None

    async def command(self, data):
        kind = data.get("type")
        if kind == "stop":
            if self.motion and not self.stopping:
                self.stopping = True
                await self.forward({"type": "stop"})
            elif self.dj and not self.motion:
                self.checking_stop = True
                self.next_probe = 0.0
            return
        # Hand over the UART before validating freshness. A slow probe must never
        # allow an expired arm or shutdown through. Stop always bypasses the probe.
        if kind in ("arm", "shutdown") and not self.motion:
            await self.pause_probes()
        # The phone echoes the last Pi timestamp. Don't replay queued commands after Wi-Fi stalls.
        stamp = data.get("tick")
        if type(stamp) is not int or not 0 <= tick() - stamp <= control.WALK_TIMEOUT * 1000:
            if kind == "heartbeat":
                # Discard delayed samples. Only fresh input refreshes the runtime's
                # independent walk (450 ms) and contact (1.2 s) watchdogs.
                return
            raise ValueError("Expired command")
        if kind == "heartbeat":
            message = heartbeat(data)
            if self.dj and "dj" in data:
                cue = data["dj"]
                if not isinstance(cue,dict) or set(cue)-{"stand","action","seconds"}:
                    raise ValueError("Malformed DJ cue")
                if type(cue.get("stand")) is not int or cue["stand"] != self.stand_id:
                    return
                t = cue.get("seconds",0)
                if (cue.get("action") not in ("prepare","keep","extend","play","tail","return")
                    or type(t) not in (int,float) or not 0<=t<=61.44 or
                    ("seconds" in cue)!=(cue["action"]=="play")):
                    raise ValueError("Unknown DJ cue")
                if self.dj_rejoining and cue["action"] not in ("keep", "return"):
                    return
                message["dj"] = cue
            if self.motion and not self.stopping:
                if "pose" in message and message["pose"]["stand_id"] != self.stand_id:
                    return  # An old Stand packet must not release a newer walk.
                if not self.can_walk and message["direction"] is not None:
                    message = {key: None if key == "direction" else value for key, value in message.items()
                               if key in ("type", "direction", "look")}
                await self.forward(message)
        elif kind == "arm" and not self.motion:
            if self.dj and not self.verified_off:
                await send(self.writer, {"type": "torque", "torque_off": False})
                self.next_probe = 0.0
                return
            self.verified_off = False
            self.ended = self.last_state = self.last_dj = None
            self.dj_rejoining = False
            self.stopping = self.can_walk = False
            self.stand_id = None
            self.policies = []
            self.motion = await start_motion()
            self.events = asyncio.create_task(self.observe())
            await send(self.writer, {"type": "starting"})
        elif kind == "policy" and self.motion and not self.stopping:
            policy = data.get("policy")
            if policy in self.policies:
                await self.forward({"type": "policy", "policy": policy})
            else:
                await send(self.writer, {"type": "blocked", "message": "That policy is no longer available."})
        elif kind == "shutdown":
            if self.motion:
                await send(self.writer, {"type": "blocked", "message": "Stop motion before shutting down."})
                return
            with ExitStack() as guard:
                try:
                    await asyncio.to_thread(guard.enter_context, schedule_shutdown())
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    self.next_probe = 0.0
                    message = str(error) if isinstance(error, RuntimeError) else "Check for another controller or a busy Pi."
                    await send(self.writer, {"type": "blocked", "message": f"Shutdown refused. {message}"})
                    return
                try:
                    await send(self.writer, {"type": "shutdown"})
                finally:
                    await asyncio.sleep(8)  # Keep the UART locked while systemd starts shutdown.
            self.writer.close()
        else:
            raise ValueError("Unexpected command")

    async def hold(self):
        """No phone: neutral input, so walking stops and the runtime's contact watchdog leaves torque on."""
        try:
            while not self.events.done():
                if not self.stopping:
                    await self.forward({"type": "heartbeat", "direction": None, "disconnected": True})
                await asyncio.sleep(HOLD_BEAT)
        except (OSError, TimeoutError):
            pass
        await self.lost()

    async def lost(self):
        """The held runtime is going or gone. Without its "ended" event that is never a torque-off acknowledgement."""
        if self.motion:
            self.motion.stdin.close()
        await asyncio.gather(self.events, return_exceptions=True)
        if self.motion:
            await self.motion.wait()
            self.motion = None
            self.ended = {"type": "ended", "torque_off": False,
                          "message": "The runtime stopped while no phone was connected."}

    async def attach(self, reader, writer):
        """A new connection takes over the held session. False once its runtime has ended."""
        self.keeper.cancel()
        await asyncio.gather(self.keeper, return_exceptions=True)
        self.keeper = None
        if not self.motion or self.events.done() or self.motion.stdin.is_closing():
            await self.lost()
            return False
        self.handshaking = True
        self.reader, self.writer = reader, writer
        return True

    async def run(self, dj=False):
        self.dj = dj
        self.handshaking = True
        running = bool(self.motion)
        await send(self.writer, {"type": "hello", "dj_version": 3 if dj else 0, "policies": self.preview, "tick": tick(),
                                 "walk_limits": self.limits, "joystick": True, "steering": True,
                                 "arm_reach": True, "look": True, "running": running,
                                 "idle_voltage_v": self.idle_v if running else None})
        # No await between capturing the rejoin snapshot and enabling forwarding.
        state, dj_state = self.last_state, self.last_dj
        self.handshaking = False
        if self.motion and state:
            await send(self.writer, state)
            if dj and dj_state and self.last_dj is dj_state:
                await send(self.writer, dj_state)
        elif self.ended and not dj:
            await send(self.writer, self.ended)
        pings = asyncio.create_task(self.pings())
        try:
            while not self.writer.is_closing():
                if pings.done():
                    pings.result()
                # Leave time for the first neutral hold packet to reach a ready
                # worker before its independent contact watchdog fires.
                timeout = control.CONTACT_TIMEOUT
                if self.motion and self.last_state and not self.stopping:
                    timeout -= HOLD_BEAT
                data = await receive(self.reader, min(timeout,.42) if dj else timeout)
                if dj and data.get("type") != "stop":
                    if data.get("type") == "arm":
                        if self.motion: return
                    elif data.get("type") != "heartbeat" or data.get("speed") != 0 or set(data)-{"type","speed","tick","dj"}:
                        return
                await self.command(data)
        finally:
            pings.cancel()
            if (self.remote is not None and self.motion and not self.events.done()
                    and (self.dj or (self.last_state and not self.stopping))):
                # Keep the guarded runtime and its pending Stop acknowledgement through a DJ reconnect.
                if self.dj:
                    self.dj_rejoining = True
                if self.dj and self.last_dj and self.last_dj["stage"] in ("preparing", "ready", "playing", "tail"):
                    self.last_dj = dict(self.last_dj, stage="returning", ready_seconds=None,
                                        reason="control connection lost")
                self.writer = NoPhone()
                self.keeper = asyncio.create_task(self.hold())
                self.remote.held = self
                await asyncio.gather(pings, return_exceptions=True)
                return
            if self.events:
                self.events.cancel()
            if self.motion:
                # EOF also stops the guarded runtime, including during startup. Never SIGKILL it.
                self.motion.stdin.close()
                await self.motion.wait()
            await self.pause_probes()
            await asyncio.gather(pings, *([self.events] if self.events else []), return_exceptions=True)


class Remote:
    def __init__(self, secret, policies, limits=None):
        self.token = base64.b64encode(secret).decode()
        self.policies = policies
        self.limits = limits
        self.busy = set()
        self.held = None  # the motion session left powered by a phone that went away

    async def handle(self, reader, writer):
        try:
            hello = await receive(reader, 5)
            token, channel = hello.get("token"), hello.get("type")
            if not isinstance(token, str) or not secrets.compare_digest(token.encode(), self.token.encode()):
                await send(writer, {"type": "error", "message": "Pairing code rejected."})
                return
            dj = channel == "dj"
            if dj:
                channel = "control"
            if channel not in ("control", "camera"):
                return
            if channel in self.busy:
                await send(writer, {"type": "error", "message": "Another session is connected."})
                return
            self.busy.add(channel)
            try:
                if channel == "control":
                    session, self.held = self.held, None
                    if session is None or not await session.attach(reader, writer):
                        ended = session and session.ended
                        session = Session(reader, writer, self.policies, self.limits, self)
                        session.ended = ended
                    await session.run(dj=dj)
                else:
                    await camera(reader, writer)
            finally:
                self.busy.remove(channel)
        except (OSError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass
        finally:
            writer.close()


async def serve():
    tls, _, secret = credentials(CONFIG)
    bundle = Path(os.environ.get("HARAMBOT_BUNDLE", "../out_robot"))
    tasks = json.loads((bundle / "robot.json").read_text())["policies"]
    preview = control.standing_policies(tasks, wave=(bundle / "wave.json").is_file())
    remote = Remote(secret, preview, walk_limits(bundle, tasks))
    server = await asyncio.start_server(remote.handle, "0.0.0.0", PORT, ssl=tls, ssl_handshake_timeout=5, limit=1024)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="store_true", help="Create or display the private iPhone pairing code.")
    if parser.parse_args().pair:
        os.umask(0o077)
        _, pin, secret = credentials(CONFIG, create=True)
        print(base64.b64encode(pin + secret).decode())
    else:
        asyncio.run(serve())
