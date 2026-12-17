"""The motion WebSocket with stand-ins for SSH, the servo bus and the Pi clock."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import studio.server as server
from studio import hardware_control
from studio.registry import Registry

ORIGIN = "http://127.0.0.1:8769"
WS = "ws://127.0.0.1:8769"
HARDWARE = f"{WS}/ws/r/other/hardware"
FAKE_PI = """
import json
import sys

def emit(kind, **fields):
    print(json.dumps({"type": kind, **fields}), flush=True)

prepared = "--prepare" in sys.argv
def move():
    emit("ramping", seconds=1.45)
    emit("ready", state="hold", can_walk=True, policies=["stand", "sit", "dance"])

if prepared or "--hold" in sys.argv:
    emit("plan_request", q=[0.5])
else:
    emit("ready", state="stand", can_walk=True, policies=["stand", "sit", "dance"])
walking = None
for line in sys.stdin:
    event = json.loads(line)
    if event["type"] == "pose_plan":
        assert event["path"] == [[0.5], [0.0]]
        if prepared:
            emit("prepared")
        else:
            move()
    elif event["type"] == "hold" and prepared:
        move()
    elif event["type"] == "heartbeat":
        if event["direction"] != walking:  # the server's keepalive repeats the newest heartbeat
            walking = event["direction"]
            emit("direction", direction=walking)
    elif event["type"] == "policy":
        emit("policy", policy=event["policy"], accepted=True)
    elif event["type"] == "stop":
        emit("ended", torque_off=True, message="Stopped in Studio.")
        break
else:
    open(sys.argv[1], "w").close()
"""


@pytest.fixture
def control_client(tiny_repo, monkeypatch):
    design = tiny_repo / "robots" / "other"
    with (design / "robot.toml").open("a") as settings:
        settings.write(
            '\n[hardware_status]\nssh = "robot@other.local"\nprobe = "probe.py"\n'
            'python = "harambot/.venv/bin/python"\ncontrols = "harambot/hardware"\n'
            'pose_planner = "plan.py"\nshutdown = true\n'
        )
    (design / "plan.py").write_text(
        'import json, sys\nprint(json.dumps({"path": [json.load(sys.stdin)["q"], [0.0]]}))\n'
    )
    monkeypatch.setattr(server, "REGISTRY", Registry(root=tiny_repo, initial="tiny"))
    monkeypatch.setattr(hardware_control, "OWNERS", {})
    monkeypatch.setattr(hardware_control, "PREPARERS", {})
    monkeypatch.setattr(hardware_control, "SHUTDOWN_PENDING", {})
    processes = []
    eof = tiny_repo / "ssh-stdin-closed"

    def fake_ssh(target, command, *_options):
        processes.append((target, command))
        mode = ["--prepare"] if "import prepare_hold" in command else ["--hold"] if command.endswith(" --hold") else []
        return [sys.executable, "-u", "-c", FAKE_PI, str(eof), *mode]

    monkeypatch.setattr(hardware_control, "ssh_args", fake_ssh)
    with TestClient(server.app, base_url=ORIGIN, client=("127.0.0.1", 50000)) as client:
        yield client, processes, eof


def test_motion_requires_local_origin_and_an_explicit_arm(control_client):
    client, processes, _ = control_client
    with pytest.raises(WebSocketDisconnect) as error:
        with client.websocket_connect(HARDWARE, headers={"origin": "https://other.example"}):
            pass
    assert error.value.code == 4403
    with pytest.raises(WebSocketDisconnect) as error:
        with client.websocket_connect(f"{WS}/ws/r/tiny/hardware", headers={"origin": ORIGIN}):
            pass
    assert error.value.code == 4404
    with client.websocket_connect(HARDWARE, headers={"origin": ORIGIN}) as motion:
        motion.send_json({"type": "heartbeat"})
        assert motion.receive_json()["type"] == "ended"
    assert not processes


def test_motion_relays_hold_release_policies_and_stop(control_client):
    client, processes, _ = control_client
    with client.websocket_connect(HARDWARE, headers={"origin": ORIGIN}) as motion:
        motion.send_json({"type": "arm"})
        assert motion.receive_json() == {"type": "starting"}
        assert motion.receive_json()["policies"] == ["stand", "sit", "dance"]
        assert client.get("/api/r/other/hardware").json()["imu"]["state"] == "busy"
        assert client.post("/api/r/other/hardware/shutdown", headers={"origin": ORIGIN}).status_code == 409
        with client.websocket_connect(HARDWARE, headers={"origin": ORIGIN}) as competitor:
            assert competitor.receive_json()["type"] == "ended"
        for direction in ("forward", "backward", "left", "right", None):
            motion.send_json({"type": "heartbeat", "direction": direction})
            assert motion.receive_json() == {"type": "direction", "direction": direction}
        motion.send_json({"type": "policy", "policy": "dance"})
        assert motion.receive_json() == {"type": "policy", "policy": "dance", "accepted": True}
        motion.send_json({"type": "stop"})
        assert motion.receive_json()["torque_off"] is True
    assert len(processes) == 1
    assert processes[0][0] == "robot@other.local"
    assert processes[0][1].endswith("-m harambot_runtime.studio_control")


def test_default_pose_checks_a_route_before_enabling_controls(control_client):
    client, processes, _ = control_client
    with client.websocket_connect(HARDWARE, headers={"origin": ORIGIN}) as motion:
        motion.send_json({"type": "hold"})
        assert motion.receive_json() == {"type": "starting"}
        assert motion.receive_json() == {"type": "planning"}
        assert motion.receive_json() == {"type": "ramping", "seconds": 1.45}
        ready = motion.receive_json()
        assert ready["state"] == "hold" and ready["can_walk"] and "stand" in ready["policies"]
        motion.send_json({"type": "stop"})
        assert motion.receive_json()["torque_off"] is True
    assert processes[0][1].endswith(" --hold")


def test_preparing_pose_waits_for_hold_and_leaves_shutdown_available(control_client):
    client, processes, _ = control_client
    with client.websocket_connect(HARDWARE, headers={"origin": ORIGIN}) as motion:
        motion.send_json({"type": "prepare"})
        assert motion.receive_json() == {"type": "starting"}
        assert motion.receive_json() == {"type": "planning"}
        assert motion.receive_json() == {"type": "prepared"}
        assert client.get("/api/r/other/hardware").json()["can_shutdown"]
        assert not hardware_control.ownership("robot@other.local").locked()
        motion.send_json({"type": "heartbeat", "direction": "left"})
        assert motion.receive_json() == {"type": "direction", "direction": "left"}
        motion.send_json({"type": "hold"})
        assert motion.receive_json()["type"] == "ramping"
        assert motion.receive_json()["state"] == "hold"
        assert not client.get("/api/r/other/hardware").json()["can_shutdown"]
        motion.send_json({"type": "stop"})
        assert motion.receive_json()["torque_off"] is True
    assert "import prepare_hold" in processes[0][1]
    assert not hardware_control.preparation("robot@other.local").locked()


@pytest.mark.parametrize("stop_after", [None, 1])
def test_stock_wave_keeps_the_fixed_pose_and_honors_stop(monkeypatch, stop_after):
    hardware = Path(__file__).resolve().parents[2] / "robots" / "harambot-v1.1" / "hardware"
    monkeypatch.syspath_prepend(str(hardware))
    from harambot_runtime import stock_wave

    clock = 0.
    pose = np.zeros(7)
    indices = np.array([1, 2, 3])
    wave = stock_wave.StockWave(indices, np.array([[0., 0., 0.], [.2, -.1, .3], [0., 0., 0.]]), .02)
    writes = []

    def sleep(seconds):
        nonlocal clock
        clock += seconds

    def poll():
        if len(writes) == stop_after:
            raise KeyboardInterrupt

    def play():
        stock_wave.play(wave, SimpleNamespace(write=lambda target: writes.append(target.copy())), pose,
                        lambda _now, **_opts: writes[-1] if writes else pose, poll, max_tilt=8.)

    monkeypatch.setattr(stock_wave.time, "monotonic", lambda: clock)
    monkeypatch.setattr(stock_wave.time, "sleep", sleep)
    if stop_after is None:
        play()
        np.testing.assert_allclose(np.array(writes)[:, indices], wave.targets)
    else:
        with pytest.raises(KeyboardInterrupt):
            play()
        assert len(writes) == stop_after
    assert not np.any(np.array(writes)[:, [0, 4, 5, 6]])


def test_closing_the_websocket_closes_pi_input(control_client):
    client, _, eof = control_client
    with client.websocket_connect(HARDWARE, headers={"origin": ORIGIN}) as motion:
        motion.send_json({"type": "arm"})
        assert motion.receive_json() == {"type": "starting"}
        assert motion.receive_json()["type"] == "ready"
    assert eof.exists()
    assert not hardware_control.ownership("robot@other.local").locked()


def test_shutdown_pending_blocks_arming(control_client):
    client, processes, _ = control_client
    hardware_control.shutdown_requested("robot@other.local")
    with client.websocket_connect(HARDWARE, headers={"origin": ORIGIN}) as motion:
        assert motion.receive_json()["message"] == "The Pi has a shutdown pending."
    assert not processes


def test_pi_watchdog_releases_direction_then_aborts_motion(monkeypatch):
    hardware = Path(__file__).resolve().parents[2] / "robots" / "harambot-v1.1" / "hardware"
    monkeypatch.syspath_prepend(str(hardware))
    from harambot_runtime import studio_control as runtime

    clock = 10.
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock)
    reader, writer = os.pipe()
    output = io.StringIO()
    walk = SimpleNamespace(vx_range=(-.05, .05), vy_range=(-.03, .03))
    calls = []
    controller = SimpleNamespace(state="stand", tasks={"walk": walk}, set_command=calls.append)
    try:
        session = runtime.ControlSession(reader, output)
        os.write(writer, b'{"type":"heartbeat","direction":"left"}\n')
        session.update(controller, None, None)
        os.write(writer, b'{"type":"heartbeat","direction":"left"}\n')
        for _ in range(runtime.SIDE_STEP_ACCEL_STEPS - 1):
            session.update(controller, None, None)
        assert 0 < calls[0][1] < calls[1][1] <= .03
        assert calls[-1] == (0, .03, 0)
        session.update(controller, None, None)
        assert len(calls) == runtime.SIDE_STEP_ACCEL_STEPS
        clock += runtime.WALK_TIMEOUT + .01
        session.update(controller, None, None)
        assert calls[-1] == (0, 0, 0)
        clock += runtime.CONTACT_TIMEOUT
        with pytest.raises(KeyboardInterrupt):
            session.update(controller, None, None)
        assert session.stop_reason == "Lost the Studio connection."
    finally:
        os.close(reader)
        os.close(writer)
    assert any(event["type"] == "direction" and event["direction"] is None
               for event in map(json.loads, output.getvalue().splitlines()))


@pytest.mark.parametrize("restart", [False, True])
def test_pi_releases_legs_immediately_and_blends_upper_body_in_the_runtime_loop(monkeypatch, restart):
    hardware = Path(__file__).resolve().parents[2] / "robots" / "harambot-v1.1" / "hardware"
    monkeypatch.syspath_prepend(str(hardware))
    import pose_setup_pi
    from harambot_runtime import robot, studio_control

    clock = 10.
    reader, writer = os.pipe()
    writes, torque = [], []
    pose = np.zeros(robot.N_LEG + robot.N_ARM + 3)
    gravity = np.array([0., 0., -1.])
    events = {0: {"type": "heartbeat", "direction": "forward"},
              1: {"type": "heartbeat", "direction": None}}
    if restart:
        events[5] = {"type": "heartbeat", "direction": "right"}
        events[6] = {"type": "heartbeat", "direction": None}
    stop_tick = 10 if restart else 17
    events[stop_tick] = {"type": "stop"}

    def send(event):
        os.write(writer, (json.dumps(event) + "\n").encode())

    def servo_read():
        if event := events.get(len(writes)):
            send(event)
        return pose, pose

    def sleep(seconds):
        nonlocal clock
        clock += seconds

    walk = SimpleNamespace(vx_range=(-.1, .25), vy_range=(-.08, .08))
    ctl = SimpleNamespace(state="stand", task="walk", command=np.zeros(3),
                          tasks={"walk": walk}, start=lambda *_: None)
    walking_targets = np.full_like(pose, .2)
    desired = pose

    def set_command(command):
        nonlocal desired
        ctl.command = np.array(command, dtype=float)
        ctl.state = "walk" if any(command) else "stand"
        desired = walking_targets if ctl.state == "walk" else pose

    ctl.set_command = set_command
    ctl.step = lambda *_: desired
    runtime = robot.Robot.__new__(robot.Robot)
    runtime.ankle_bias, runtime.lean_trim, runtime.no_getup, runtime.fault_seen = 0.0, None, False, set()
    runtime.last_status, runtime.end_reason = (0, 0.0, 0, 0), ""
    runtime.ctl = ctl
    runtime.robot = {"joints": [dict(name=f"joint{i}") for i in range(len(pose))]}
    runtime.servos = SimpleNamespace(ids=list(range(len(pose))), active_joint_indices=np.arange(len(pose)),
                                     angles=lambda: pose, read=servo_read, write=lambda target: writes.append(target.copy()),
                                     torque=torque.append)
    runtime.imu = SimpleNamespace(read=lambda: (gravity * 0., gravity))
    runtime.start_pose = lambda _: pose
    runtime.check_status = lambda *_args, **_kwargs: None
    runtime.log = {name: [] for name in ("t", "q", "dq", "gyro", "gravity", "targets", "state", "dt", "ankle_bias",
                                         "command", "status", "timing_hold", "current", "rise_brake_rad",
                                         "recovery_budget_a")}
    runtime.save_log = lambda: None
    session = studio_control.ControlSession(reader, io.StringIO())

    def ramp_to(_pose, controls):
        runtime.servos.torque(True)
        controls.armed = True

    runtime.ramp_to = ramp_to
    monkeypatch.setattr(robot.time, "monotonic", lambda: clock)
    monkeypatch.setattr(robot.time, "sleep", sleep)
    monkeypatch.setattr(pose_setup_pi, "release", lambda servos: servos.torque(False))

    try:
        send({"type": "heartbeat", "direction": None})
        runtime._run("stand", controls=session)
    finally:
        os.close(reader)
        os.close(writer)

    # Leg targets return directly to Stand through the gait filter. Check the first
    # release, an interrupted blend, and a fresh release from the new side step.
    assert writes[0][0] == pytest.approx(robot.WALK_LEG_MAX_STEP)
    if restart:
        assert writes[5][0] == pytest.approx(.2)
    for start, stop in ([(0, 5), (5, 10)] if restart else [(0, 17)]):
        leg, arm, neck = writes[start][[0, robot.N_LEG, -1]]
        for age, written in enumerate(writes[start + 1:stop], 1):
            weight = .5 + .5 * np.cos(np.pi * min(age / 15, 1.))
            leg -= min(robot.WALK_LEG_MAX_STEP, leg * robot.WALK_LEG_BLEND)
            arm += robot.WALK_ARM_BLEND * (weight * writes[start][robot.N_LEG] - arm)
            np.testing.assert_allclose(written[[0, robot.N_LEG, -1]], [leg, arm, neck * weight], atol=1e-12)
    assert len(writes) == stop_tick
    assert torque == [True, False]


def test_pi_stop_releases_torque_in_the_runtime_loop(monkeypatch):
    hardware = Path(__file__).resolve().parents[2] / "robots" / "harambot-v1.1" / "hardware"
    monkeypatch.syspath_prepend(str(hardware))
    import pose_setup_pi
    from harambot_runtime import robot, studio_control

    reader, writer = os.pipe()
    torque = []
    q = np.zeros(1)
    gravity = np.array([0., 0., -1.])

    def servo_read():
        os.write(writer, b'{"type":"stop"}\n')
        return q, q

    monkeypatch.setattr(pose_setup_pi, "torque_mismatches", lambda *_: {})
    monkeypatch.setattr(pose_setup_pi, "release", lambda servos: servos.torque(False))
    monkeypatch.setattr(robot, "RAMP_S", robot.PERIOD)
    runtime = robot.Robot.__new__(robot.Robot)
    runtime.ankle_bias, runtime.lean_trim, runtime.no_getup, runtime.fault_seen = 0.0, None, False, set()
    runtime.last_status, runtime.end_reason = (0, 0.0, 0, 0), ""
    runtime.servos = SimpleNamespace(ids=[1], active_joint_indices=[0], lo=-1., hi=1., _raw={1: 2048}, _stale={1: 0},
                                     angles=lambda: q, write=lambda _: None, torque=torque.append, read=servo_read)
    runtime.imu = SimpleNamespace(read=lambda: (gravity * 0., gravity))
    runtime.check_status = lambda *_args, **_kwargs: None
    runtime.start_pose = lambda _: q
    runtime.robot = {"joints": [dict(name="joint0")]}
    runtime.save_log = lambda: None
    runtime.ctl = SimpleNamespace(state="stand", tasks={"walk": object()}, start=lambda *_: None)
    output = io.StringIO()
    try:
        os.write(writer, b'{"type":"heartbeat","direction":null}\n')
        runtime.run(controls=studio_control.ControlSession(reader, output))
    finally:
        os.close(reader)
        os.close(writer)
    messages = list(map(json.loads, output.getvalue().splitlines()))
    assert torque == [True, False]  # Only the fake motor driver is used.
    assert [message["type"] for message in messages] == ["ramping", "ready", "ended"]
    assert messages[-1]["torque_off"] is True


def test_speed_slider_sets_the_walk_command_and_is_clipped_by_the_policy(monkeypatch):
    hardware = Path(__file__).resolve().parents[2] / "robots" / "harambot-v1.1" / "hardware"
    monkeypatch.syspath_prepend(str(hardware))
    from harambot_runtime import studio_control

    assert hardware_control.input_message('{"type":"heartbeat","direction":"left","speed":0.2}') == {
        "type": "heartbeat", "direction": "left", "speed": 0.2}
    with pytest.raises(ValueError):
        hardware_control.input_message('{"type":"heartbeat","direction":"left","speed":0.6}')
    calls = []
    walk = SimpleNamespace(vx_range=(-0.1, 0.25), vy_range=(-0.08, 0.08))
    controller = SimpleNamespace(state="stand", tasks={"walk": walk}, set_command=calls.append)
    reader, writer = os.pipe()
    try:
        session = studio_control.ControlSession(reader, SimpleNamespace(write=lambda text: None, flush=lambda: None))

        def settle(message):
            os.write(writer, json.dumps(message).encode() + b"\n")
            session.read()
            for _ in range(studio_control.WALK_ACCEL_STEPS + 1):
                session._apply_direction(controller)
            return calls[-1]

        assert settle({"type": "heartbeat", "direction": "forward", "speed": 0.2}) == pytest.approx((0.2, 0.0, 0.0))
        assert settle({"type": "heartbeat", "direction": "forward", "speed": 0.05}) == pytest.approx((0.05, 0.0, 0.0))
        assert settle({"type": "heartbeat", "direction": "backward", "speed": 0.2}) == pytest.approx((-0.1, 0.0, 0.0))
        assert settle({"type": "heartbeat", "direction": "right", "speed": 0.2}) == pytest.approx((0.0, -0.08, 0.0))
        assert settle({"type": "heartbeat", "direction": "forward"}) == pytest.approx((0.12, 0.0, 0.0))
        os.write(writer, b'{"type":"heartbeat","direction":"forward","speed":2}\n')
        with pytest.raises(ValueError):
            session.read()
    finally:
        os.close(reader)
        os.close(writer)


def test_bundle_setting_selects_the_policies_the_pi_session_runs():
    config = {"controls": "harambot/hardware", "python": "harambot/.venv/bin/python"}
    assert "HARAMBOT_BUNDLE" not in hardware_control.config_command(config)
    command = hardware_control.config_command(dict(config, bundle="../out_robot_walk_lift2m_sym"))
    assert "&& HARAMBOT_BUNDLE=../out_robot_walk_lift2m_sym exec " in command
    assert hardware_control.config_command(dict(config, bundle="x; rm -rf ~")) is None


def test_the_server_keeps_the_pi_alive_and_drops_a_stale_walk_direction(monkeypatch):
    """A hidden browser tab stops sending heartbeats: the Pi still hears one every 150 ms, without a direction."""
    import asyncio

    class Writer:
        def __init__(self):
            self.sent = []

        def write(self, data):
            self.sent.append(json.loads(data))

        async def drain(self):
            pass

    clock = [100.0]
    monkeypatch.setattr(hardware_control, "monotonic", lambda: clock[0])
    contact, writer = hardware_control.Contact(), Writer()

    async def run():
        task = asyncio.create_task(hardware_control._keepalive(writer, contact))
        await asyncio.sleep(0.01)
        assert writer.sent[-1] == {"type": "heartbeat", "direction": None}  # before the page says anything
        contact.heard({"type": "heartbeat", "direction": "forward", "speed": 0.2})
        assert contact.message() == {"type": "heartbeat", "direction": "forward", "speed": 0.2}
        clock[0] += 0.5  # the page went quiet (hidden tab)
        await asyncio.sleep(0.2)
        assert writer.sent[-1] == {"type": "heartbeat", "direction": None, "speed": 0.2}
        contact.stopping = True
        count = len(writer.sent)
        await asyncio.sleep(0.2)
        assert len(writer.sent) <= count + 1 and not task.done()  # quiet after a stop, and never ends the session
        task.cancel()

    asyncio.run(run())
