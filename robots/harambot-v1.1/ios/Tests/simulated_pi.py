"""Loopback-only iOS test fixture. No servo, Pi camera or power commands."""
import asyncio
import base64
import io
import json
import math
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hardware"))
import phone_server as phone
from harambot_runtime.studio_control import ControlSession, StandPose, standing_policies

HOST = "127.0.0.1"
JOINTS = [dict(name="left_shoulder_roll", lo=-0.6, hi=3.), dict(name="right_shoulder_roll", lo=-3., hi=0.6),
          dict(name="neck_yaw", lo=-2.25, hi=2.25), dict(name="neck_pitch", lo=-0.96, hi=1.065),
          dict(name="left_shoulder_pitch", lo=-3.1, hi=3.1), dict(name="right_shoulder_pitch", lo=-3.1, hi=3.1),
          dict(name="right_elbow", lo=-2.2, hi=2.2)]
TASKS = {"walk": SimpleNamespace(vx_range=(-0.10, 0.25), vy_range=(-0.08, 0.08), wz_range=(-0.6, 0.6),
                                phase=0., gait_period=.5, dt=.02),
         "knuckle_walk": SimpleNamespace(vx_range=(-0.08, 0.20), vy_range=(-0.05, 0.05), wz_range=(-0.6, 0.6)),
         "posture": True, "dance": True, "chest_beat": True, "reverse_somersault": True, "recovery": True,
         "pushup": True}


class Controller:
    state = "stand"
    can_roll_to_fours = True
    tasks = TASKS
    command = (0, 0, 0)

    def set_command(self, command):
        self.command = command
        if self.state in ("stand", "walk"):
            self.state = "walk" if any(command) else "stand"

    def fours(self):
        self.state = "fours"

    def pushup(self):
        self.state = "pushup" if self.state == "fours" else "pushup_down"
        self.change_at = time.monotonic() + (8.6 if self.state == "pushup" else 1.0)

    def advance_pushups(self):
        # Match the Pi's 2 s intro, three 2.2 s repetitions, and automatic rise.
        if self.state in ("pushup_down", "pushup", "fours_up") and time.monotonic() >= self.change_at:
            if self.state == "pushup_down":
                self.state = "pushup"
                self.change_at = time.monotonic() + 8.6
            elif self.state == "pushup":
                self.state = "fours_up"
                self.change_at = time.monotonic() + 1
            else:
                self.stand()

    def task_of(self, state):
        return "recovery" if state == "fours_up" else None

    def trick(self, policy):
        self.state = policy

    def sit(self):
        self.state = "sitting"

    def stand(self, *_):
        self.state = "stand"


def motion():
    session = ControlSession(sys.stdin.fileno(), sys.stdout)
    session.stand_pose = StandPose(JOINTS, range(len(JOINTS)))
    session.wave_available = True
    wave_end = 0
    roll_end = 0
    q = [0.] * len(JOINTS)
    controller = Controller()
    session.emit("ramping")
    time.sleep(0.35)
    try:
        session.ready(SimpleNamespace(ctl=controller, log={"status": [(10, 7.2, 28, 0)]}))
        while True:
            previous = controller.command
            levels = session.stand_pose.levels
            # An upright torso, and the head where the phone's obstacle view asks for it: the camera angle sent back.
            q[3] = session.stand_pose.look * math.radians(30)
            session.update(controller, q, (0., 0., -1.))
            controller.advance_pushups()
            q = session.stand_pose.apply(controller.state, q, [0.] * len(q), gyro=(0., 0., 0.), gravity=(0., 0., -1.))
            if controller.state == "reverse_somersault":
                if not roll_end:
                    roll_end = time.monotonic() + 5
                if time.monotonic() >= roll_end:
                    controller.stand()
                    roll_end = 0
            if controller.state == "reverse_somersault_monkey":
                # Exercise the two phone events. Physical settling is tested in MuJoCo.
                controller.fours()
            if session.wave_requested:
                session.wave_started(controller, None)
                wave_end = time.monotonic() + 4.6
            if session.waving and time.monotonic() >= wave_end:
                session.wave_finished(controller)
            if controller.command != previous:
                session.emit("velocity", command=controller.command)
            if session.stand_pose.levels != levels:
                session.emit("pose", levels=session.stand_pose.levels)
            time.sleep(0.02)
    except KeyboardInterrupt:
        session.end(session.stop_reason, torque_off=True)


# The camera shows a picture rendered from the robot's own camera (Tests/views) while this file names one, set by
# the fixture's /scene/<name>: obstacle avoidance needs a floor to look at. Otherwise the drawn test card.
SCENE = Path(tempfile.gettempdir()) / "harambot-simulated-scene"
VIEWS = Path(__file__).resolve().parent / "views"


def video():
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=31)
    for i in range(9000):
        scene = VIEWS / f"{SCENE.read_text()}.jpg" if SCENE.exists() else None
        if scene is not None and scene.is_file():
            sys.stdout.buffer.write(scene.read_bytes())
            sys.stdout.buffer.flush()
            time.sleep(1 / 15)
            continue
        picture = Image.new("RGB", (640, 480), "#162331")
        draw = ImageDraw.Draw(picture)
        for x in range(0, 641, 40):
            draw.line((x, 0, x, 480), fill="#26394a")
        for y in range(0, 481, 40):
            draw.line((0, y, 640, y), fill="#26394a")
        draw.text((320, 220), "SIMULATED CAMERA", fill="#edf4ff", font=font, anchor="mm")
        draw.text((320, 265), f"FRAME {i:04d}", fill="#55deb0", font=font, anchor="mm")
        x = i * 5 % 640
        draw.ellipse((x - 12, 118, x + 12, 142), fill="#ffd044")
        buf = io.BytesIO()
        picture.save(buf, format="JPEG")
        sys.stdout.buffer.write(buf.getvalue())
        sys.stdout.buffer.flush()
        time.sleep(1 / 15)


async def child(mode):
    return await asyncio.create_subprocess_exec(
        sys.executable, "-u", str(Path(__file__).resolve()), mode,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        limit=phone.MAX_FRAME,
    )


@contextmanager
def mock_shutdown():
    print("Mock shutdown accepted", flush=True)
    yield


async def simulated_mac(reader, writer, token, poses, runs):
    """From simulated Stand: a view, a camera frame, a held left-arm pose, eleven automatic turns and one
    tap-confirmed Wave. The phone's run notice (torque came on) is recorded, and the powered call must carry its run."""
    try:
        auth = await phone.receive(reader, 5)
        assert {k: auth[k] for k in ("type", "token")} == {"type": "ai", "token": base64.b64encode(token).decode()}
        assert set(auth) <= {"type", "token", "run", "notice"}, auth
        if auth.get("notice"):
            runs.append(auth["run"])
            await phone.send(writer, {"type": "ok"})
            return
        await phone.send(writer, {"type": "ready"})  # no voice named: the fixture's realtime call
        commands, active, identifier, live = None, None, 0, False
        while True:
            data = await phone.receive(reader, 4)
            if data["type"] == "offer":  # the simulator's fixture call: no WebRTC
                assert data["sdp"] == "fixture" and not live
                await phone.send(writer, {"type": "answer", "sdp": "fixture"})
                await phone.send(writer, {"type": "live"})
                live = True
            elif data["type"] == "state":
                await phone.send(writer, {"type": "pong", "tick": data["tick"]})
                if commands is None and live and data["available"]:
                    if data["robot"] == "unpowered":
                        assert data["available"] == ["front", "frame"]
                        commands = ["front"]
                    else:
                        assert {"turn_left", "turn_right", "frame", "pose"}.issubset(data["available"])
                        assert runs and auth.get("run") == runs[-1], (auth.get("run"), runs)
                        commands = ["left", "frame", "pose"] + ["turn_left", "turn_right"] * 5 + ["turn_left", "wave"]
                if live and not active and commands and commands[0] in data["available"]:
                    active = commands.pop(0)
                    identifier += 1
                    extra = dict(pose=dict(left=0.4), seconds=2) if active == "pose" else {}
                    await phone.send(writer, dict(type="action", name=active, id=identifier, tick=data["tick"], **extra))
            elif data["type"] == "result":
                assert data["id"] == identifier and data["ok"], (active, data.get("message"))
                if active in ("front", "left", "frame", "pose"):
                    assert base64.b64decode(data["jpeg"]).startswith(b"\xff\xd8")
                if active in ("front", "left"):
                    await phone.send(writer, dict(type="landmark", id=identifier, view=active, label="Yellow dot", found=True))
                if active == "pose":  # the held arm reached the Pi, the head stayed level
                    assert any(level[0] == 0.4 and level[2] == 0 for level in poses), poses[-3:]
                if active not in ("turn_left", "turn_right", "frame", "pose"):
                    await phone.send(writer, dict(type="status", text=f"Verified {active}"))
                active = None
    except (ConnectionError, TimeoutError):
        pass
    finally:
        writer.close()


async def serve(folder):
    tls, pin, secret = phone.credentials(folder, create=True)
    code = base64.b64encode(pin + secret)
    mac_tls, mac_pin, mac_token = phone.credentials(folder / "mac", create=True)
    phone.start_motion = lambda: child("motion")
    phone.start_camera = lambda: child("camera")
    phone.schedule_shutdown = mock_shutdown
    limits = dict(forward=0.25, backward=0.10, left=0.08, right=0.08, turn=0.6, minimum=0.02, maximum=0.25)
    remote = phone.Remote(secret, standing_policies(TASKS, wave=True), limits)
    walks = []
    poses = []
    film_events = []
    suppress_pings_until = 0.
    runs = []  # the runs the phone announced to the simulated Mac
    volts = 7.9
    phone.idle_voltage = lambda: volts
    phone.IDLE_SAMPLE_SECONDS = 0.3
    send = phone.send
    control_writer = None

    async def record(writer, message):
        nonlocal control_writer
        if (isinstance(message, dict) and message.get("type") == "ping"
                and time.monotonic() < suppress_pings_until):
            return
        if isinstance(message, dict) and message.get("type") in ("state", "policy", "velocity", "pose"):
            film_events.append({"at": time.monotonic(), **message})
        if isinstance(message, dict) and message.get("type") == "hello" and "policies" in message:
            control_writer = writer
        if isinstance(message, dict) and message.get("type") == "velocity":
            # Inspect the actual simulated controller output after clamping and ramping.
            command = message["command"]
            walks.append(command if any(command) else [])
        elif isinstance(message, dict) and message.get("type") == "pose":
            poses.append(message["levels"])
        else:
            await send(writer, message)

    phone.send = record

    async def fixture(reader, writer):
        nonlocal volts, suppress_pings_until
        try:
            request = await reader.readline()
            if request == b"GET /fixture HTTP/1.1\r\n":
                walks.clear()
                poses.clear()
                film_events.clear()
                suppress_pings_until = 0.
                volts = 7.9
                SCENE.unlink(missing_ok=True)
                content = code
            elif request == b"GET /close-control HTTP/1.1\r\n" and control_writer is not None:
                control_writer.close()
                content = b"OK"
            elif request.startswith(b"GET /scene/"):
                name = request.split()[1].split(b"/")[-1].decode()
                if not name.replace("_", "").isalnum():
                    return
                SCENE.write_text(name)
                content = b"OK"
            elif request == b"GET /mac HTTP/1.1\r\n":
                content = base64.b64encode(mac_pin + mac_token)
            elif request.startswith(b"GET /voltage/"):
                volts = int(request.split()[1].split(b"/")[-1]) / 10
                content = b"OK"
            elif request == b"GET /walks HTTP/1.1\r\n":
                content = json.dumps(walks).encode()
            elif request == b"GET /film-events HTTP/1.1\r\n":
                content = json.dumps(film_events).encode()
            elif request == b"GET /film-gap HTTP/1.1\r\n":
                suppress_pings_until = time.monotonic() + 0.85
                content = b"OK"
            elif request == b"GET /poses HTTP/1.1\r\n":
                content = json.dumps(poses).encode()
            else:
                return
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\n"
                         b"Connection: close\r\n\r\n" + content)
            await writer.drain()
        finally:
            writer.close()

    control = await asyncio.start_server(remote.handle, HOST, phone.PORT, ssl=tls, limit=1024)
    codes = await asyncio.start_server(fixture, HOST, 18770)
    mac = await asyncio.start_server(lambda r, w: simulated_mac(r, w, mac_token, poses, runs), HOST, 8771,
                                     ssl=mac_tls, limit=1 << 20)
    async with control, codes, mac:
        print("Simulator fixture ready", flush=True)
        await control.serve_forever()


if __name__ == "__main__":
    if sys.argv[1:] == ["motion"]:
        motion()
    elif sys.argv[1:] == ["camera"]:
        video()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                asyncio.run(serve(Path(tmp)))
            except KeyboardInterrupt:
                pass
