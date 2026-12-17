import runpy
import termios
from pathlib import Path
from types import SimpleNamespace


def test_camera_probe_names_whichever_sensor_is_listed(monkeypatch):
    hardware = Path(__file__).resolve().parents[2] / "robots" / "harambot-v1.1" / "hardware"
    camera_status = runpy.run_path(str(hardware / "studio_probe.py"))["camera_status"]
    listing = ("Available cameras\n-----------------\n"
               "0 : {} [2592x1944 10-bit GBRG] (/base/soc/i2c0mux/i2c@1/{}@36)\n    Modes: 'SGBRG10_CSI2P' : 640x480\n")
    output = SimpleNamespace(stdout="", stderr="", returncode=0)
    monkeypatch.setitem(camera_status.__globals__, "shutil", SimpleNamespace(which=lambda tool: f"/usr/bin/{tool}"))
    monkeypatch.setitem(camera_status.__globals__, "subprocess",
                        SimpleNamespace(run=lambda *_a, **_kw: output, SubprocessError=OSError))

    for sensor, name in (("ov5647", "OmniVision OV5647"), ("imx708", "Sony IMX708"), ("imx999", "IMX999")):
        output.stdout = listing.format(sensor, sensor)
        assert camera_status() == {"state": "online", "sensor": name}
    output.stdout = "No cameras available!\n"
    assert camera_status()["state"] == "disconnected"
    output.stdout, output.returncode = "", 1
    assert camera_status()["state"] == "unavailable"


def test_servo_probe_distinguishes_corrupt_reply_from_silence(monkeypatch):
    hardware = Path(__file__).resolve().parents[2] / "robots" / "harambot-v1.1" / "hardware"
    read_servos = runpy.run_path(str(hardware / "studio_probe.py"))["read_servos"]
    registers = bytes([0, 8, 0, 0, 0, 0, 74, 30])
    request = b""
    configured = []

    def reply(sid):
        body = bytes([sid, len(registers) + 2, 0]) + registers
        return b"\xff\xff" + body + bytes([~sum(body) & 255])

    def write(_fd, data):
        nonlocal request
        request = data
        assert request[4:7] == bytes([2, 56, 8])  # read-only feedback request
        return len(data)

    class FakeBus:
        def _read(self, _size, _deadline):
            sid = request[2]
            return {
                30: b"",
                31: b"\x7f" + reply(sid)[1:],  # damaged header
                32: reply(sid)[:-1] + bytes([reply(sid)[-1] ^ 1]),  # bad checksum
                40: request,  # echo alone
                41: request + reply(sid),
            }[sid]

    tty = SimpleNamespace(TCIFLUSH=termios.TCIFLUSH, tcflush=lambda *_args: None)
    monkeypatch.setitem(read_servos.__globals__, "termios", tty)
    monkeypatch.setitem(read_servos.__globals__, "os", SimpleNamespace(write=write))

    ids = {sid: str(sid) for sid in (30, 31, 32, 40, 41)}
    bench = SimpleNamespace(
        Bus=FakeBus, READ=2, REG_POS=56, CENTER=2048, HARAMBOT_IDS=ids,
        pi_baud=lambda: 250_000,
        configure_uart=lambda fd, baud: configured.append((fd, baud)),
    )
    snapshot = read_servos(0, bench)
    servos = snapshot["servos"]
    assert configured == [(0, 250_000)]
    assert servos[30]["state"] == servos[40]["state"] == "disconnected"
    assert servos[31]["reason"] == servos[32]["reason"] == "corrupt_reply"
    assert servos[41]["state"] == "online"
    assert servos[41]["voltage_v"] == 7.4
    assert snapshot["adapter"]["corrupt"] == 2
    assert snapshot["adapter"]["responding"] == 1
