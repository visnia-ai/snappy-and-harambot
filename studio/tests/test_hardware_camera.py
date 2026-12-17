"""The Hardware tab's camera feed, with a stand-in for SSH and for the Pi's rpicam-vid."""

from __future__ import annotations

import json
import os
import stat
import sys
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import studio.server as server
from studio import hardware_camera
from studio.hardware_camera import failure, stream_command, take_frames
from studio.registry import Registry

ORIGIN = "http://127.0.0.1:8769"
WS = "ws://127.0.0.1:8769"
CAMERA = f"{WS}/ws/r/other/hardware/camera"
# rpicam-vid's stand-in: logs its arguments, then sends numbered JPEGs until it is stopped; a `broken` file beside
# it makes it fail as rpicam-vid does without a camera.
FAKE_RPICAM = """#!{python}
import pathlib, signal, sys, time
here = pathlib.Path(__file__).parent
with (here / "started").open("a") as log:
    log.write(" ".join(sys.argv[1:]) + "\\n")
if (here / "broken").exists():
    sys.exit("ERROR: *** no cameras available ***")
signal.signal(signal.SIGTERM, lambda *_: ((here / "stopped").open("a").write("x"), sys.exit(0)))
n = 0
while True:
    sys.stdout.buffer.write(b"\\xff\\xd8" + n.to_bytes(4, "big") + b"\\xff\\xd9")
    sys.stdout.buffer.flush()
    n += 1
    time.sleep(0.02)
"""


def jpeg(body: bytes) -> bytes:
    return b"\xff\xd8" + body + b"\xff\xd9"


def test_frames_are_cut_from_the_stream_whatever_the_chunks():
    stream = b"noise" + jpeg(b"one") + jpeg(b"two" * 50) + jpeg(b"three")
    for size in (1, 2, 7, len(stream)):
        buffer, frames = bytearray(), []
        for start in range(0, len(stream), size):
            buffer += stream[start:start + size]
            frames += take_frames(buffer)
        assert frames == [jpeg(b"one"), jpeg(b"two" * 50), jpeg(b"three")]
        assert len(buffer) <= 1
    partial = bytearray(jpeg(b"whole") + b"\xff\xd8half")
    assert take_frames(partial) == [jpeg(b"whole")] and partial == b"\xff\xd8half"


def test_stream_command_takes_only_settings_in_range():
    command = stream_command({"rotation": 180, "width": 1280, "height": 720, "fps": 10})
    assert "--rotation 180" in command and "--width 1280 --height 720 --framerate 10" in command
    assert "--codec mjpeg" in command and "--output -" in command
    assert "--rotation 0" in stream_command(True) and "--width 640 --height 480" in stream_command({})
    for missing_or_wrong in (None, False, "yes", {"rotation": 90}, {"width": "640; reboot"}, {"fps": 0},
                             {"quality": True}, {"device": "/dev/video0"}):
        assert stream_command(missing_or_wrong) is None


def test_failure_names_what_the_pi_printed():
    assert failure(b"ERROR: *** no cameras available ***", 1, "pi@robot.local") == "No camera was detected on the Pi."
    assert "using the camera" in failure(b"ERROR: *** failed to acquire camera /base/soc ***", 1, "pi@robot.local")
    assert failure(b"ssh: connect to host robot.local port 22: Operation timed out", 255, "pi@robot.local") == (
        "Studio could not reach robot.local over SSH.")
    assert failure(b"", 0, "pi@robot.local") == hardware_camera.ENDED


@pytest.fixture
def camera_client(tiny_repo, monkeypatch):
    with (tiny_repo / "robots" / "other" / "robot.toml").open("a") as settings:
        settings.write('\n[hardware_status]\nssh = "robot@other.local"\nprobe = "probe.py"\n'
                       'camera = { rotation = 180 }\n')
    with (tiny_repo / "robots" / "tiny" / "robot.toml").open("a") as settings:
        settings.write('\n[hardware_status]\nssh = "robot@tiny.local"\nprobe = "probe.py"\n')
    pi = tiny_repo / "pi-bin"
    pi.mkdir()
    rpicam = pi / "rpicam-vid"
    rpicam.write_text(FAKE_RPICAM.format(python=sys.executable))
    rpicam.chmod(rpicam.stat().st_mode | stat.S_IXUSR)

    def fake_ssh(_target, command, *_options):  # the Pi's command, run here with the stand-in camera first on PATH
        return ["env", f"PATH={pi}{os.pathsep}{os.environ['PATH']}", "sh", "-c", command]

    monkeypatch.setattr(server, "REGISTRY", Registry(root=tiny_repo, initial="tiny"))
    monkeypatch.setattr(hardware_camera, "FEEDS", {})
    monkeypatch.setattr(hardware_camera, "ssh_args", fake_ssh)
    with TestClient(server.app, base_url=ORIGIN, client=("127.0.0.1", 50000)) as client:
        yield client, pi
        # Every stream has ended and let go of the camera before the server stops.
        assert waited_for(lambda: not any(feed.running for feed in hardware_camera.FEEDS.values()))


def waited_for(done) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if done():
            return True
        time.sleep(0.02)
    return False


def number(frame: bytes) -> int:
    assert frame[:2] == b"\xff\xd8" and frame[-2:] == b"\xff\xd9" and len(frame) == 8
    return int.from_bytes(frame[2:6], "big")


def test_feed_needs_the_local_page_and_a_configured_camera(camera_client):
    client, pi = camera_client
    for url, headers, code in ((CAMERA, {"origin": "https://other.example"}, 4403), (CAMERA, {}, 4403),
                               (f"{WS}/ws/r/tiny/hardware/camera", {"origin": ORIGIN}, 4404),
                               (f"{WS}/ws/r/nobody/hardware/camera", {"origin": ORIGIN}, 4404)):
        with pytest.raises(WebSocketDisconnect) as error:
            with client.websocket_connect(url, headers=headers):
                pass
        assert error.value.code == code
    assert not (pi / "started").exists()


def test_pages_share_one_camera_that_stops_with_the_last(camera_client):
    client, pi = camera_client
    with client.websocket_connect(CAMERA, headers={"origin": ORIGIN}) as first:
        seen = [number(first.receive_bytes()) for _ in range(3)]
        assert seen == sorted(set(seen))
        with client.websocket_connect(CAMERA, headers={"origin": ORIGIN}) as second:
            assert number(second.receive_bytes()) > seen[0]
        assert number(first.receive_bytes()) > seen[-1]  # the other page leaving does not stop it
        assert not (pi / "stopped").exists()
    assert waited_for((pi / "stopped").exists)  # the Pi's script stops the camera when Studio closes its input
    assert (pi / "started").read_text().count("--rotation 180") == 1
    with client.websocket_connect(CAMERA, headers={"origin": ORIGIN}) as again:  # and it starts again when asked
        assert number(again.receive_bytes()) < 50
    assert (pi / "started").read_text().count("--rotation 180") == 2


def test_page_is_told_why_the_stream_ended(camera_client):
    client, pi = camera_client
    (pi / "broken").touch()
    with client.websocket_connect(CAMERA, headers={"origin": ORIGIN}) as feed:
        assert json.loads(feed.receive_text()) == {"type": "ended", "message": "No camera was detected on the Pi."}
