"""A read-only Studio snapshot, sent over the Pi's existing SSH connection."""

import errno
import fcntl
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import termios
import time
from contextlib import contextmanager
from pathlib import Path

UART = "/dev/serial0"
I2C = "/dev/i2c-1"
IMU_ADDRESS = 0x4A
# Raspberry Pi camera modules by the sensor libcamera lists: v1 (OV5647), v2 (IMX219), 3 (IMX708).
CAMERA_SENSORS = {"ov5647": "OmniVision OV5647", "imx219": "Sony IMX219", "imx708": "Sony IMX708"}


def emit(**readings):
    print(json.dumps(readings, allow_nan=False), flush=True)


def pi_status():
    status = {"state": "online", "hostname": socket.gethostname()}
    for name, path, scale in [
        ("temperature_c", "/sys/class/thermal/thermal_zone0/temp", 1000),
        ("uptime_s", "/proc/uptime", 1),
    ]:
        try:
            status[name] = float(Path(path).read_text().split()[0]) / scale
        except (OSError, ValueError, IndexError):
            pass
    try:
        result = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=0.7, check=True)
        status["power_flags"] = int(result.stdout.strip().split("=")[1], 16)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return status


def camera_status():
    tool = shutil.which("rpicam-hello") or shutil.which("libcamera-hello")
    if not tool:
        return {"state": "unavailable", "detail": "Camera tools are missing on the Pi."}
    try:
        result = subprocess.run([tool, "--list-cameras"], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return {"state": "unavailable", "detail": "Camera enumeration failed."}
    output = result.stdout + result.stderr
    listed = re.search(r"^\s*\d+\s*:\s*(\w+)\s*\[", output, re.M)  # "0 : ov5647 [2592x1944 10-bit GBRG] (...)"
    if listed:
        sensor = listed[1].lower()
        return {"state": "online", "sensor": CAMERA_SENSORS.get(sensor, sensor.upper())}
    if result.returncode == 0 or "no cameras available" in output.lower():
        return {"state": "disconnected", "detail": "No camera was detected on CSI."}
    return {"state": "unavailable", "detail": "Camera enumeration failed."}


def device_users(path):
    """Find other processes using the device before touching its configuration."""
    result = subprocess.run(["fuser", path], capture_output=True, text=True, timeout=0.6)
    if result.returncode != 0 and (result.returncode != 1 or result.stderr.strip()):
        raise OSError(f"Could not check ownership of {path}.")
    return {int(pid) for pid in result.stdout.split() if pid.isdigit()}


@contextmanager
def exclusive_uart(bench):
    fd = os.open(UART, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Block new openers while checking for users that already have the UART open.
        fcntl.ioctl(fd, termios.TIOCEXCL)
        try:
            users = device_users(UART)
            if os.getpid() not in users:
                raise OSError("Could not verify UART ownership.")
            if users - {os.getpid()}:
                raise BlockingIOError(errno.EBUSY, "UART is in use")
            original = bench.linux_uart_settings(fd)
            try:
                yield fd
            finally:
                fcntl.ioctl(fd, bench.TCSETS2, original)
        finally:
            fcntl.ioctl(fd, termios.TIOCNXCL)
    finally:
        os.close(fd)


def read_feedback(bus, sid, bench):
    body = bytes([sid, 4, bench.READ, bench.REG_POS, 8])
    request = b"\xff\xff" + body + bytes([~sum(body) & 0xFF])
    termios.tcflush(bus.fd, termios.TCIFLUSH)
    os.write(bus.fd, request)
    # Keep the raw bytes: the bench parser drops traffic without a valid header.
    received = bus._read(64, time.monotonic() + 0.02)
    if received.startswith(request):
        received = received[len(request):]
    header = bytes([255, 255, sid])
    for start in range(len(received) - 5):
        if received.startswith(header, start):
            length = received[start + 3]
            frame = received[start:start + 4 + length]
            if length >= 2 and len(frame) == length + 4 and sum(frame[2:]) & 0xFF == 0xFF:
                return frame, True
    return None, bool(received)


def read_servos(fd, bench):
    bench.configure_uart(fd, bench.pi_baud())

    class ReadOnlyBus(bench.Bus):
        def __init__(self, descriptor):
            self.fd = descriptor

    bus = ReadOnlyBus(fd)
    servos = {}
    responding = 0
    corrupt = 0
    for sid, label in bench.HARAMBOT_IDS.items():
        status = {"label": label}
        servos[sid] = status
        try:
            reply, had_bytes = read_feedback(bus, sid, bench)
        except OSError:
            status.update(state="fault", detail="Servo reply could not be read.")
            continue
        if reply is None:
            if had_bytes:
                corrupt += 1
                status.update(state="fault", reason="corrupt_reply", detail="Incoming bytes failed packet validation.")
            else:
                status.update(state="disconnected")
            continue
        responding += 1
        flags, data = reply[4], reply[5:-1]
        if len(data) != 8:
            status.update(state="fault", status_byte=flags, detail="Incomplete feedback from the servo.")
            continue
        ticks = int.from_bytes(data[:2], "little")
        load = int.from_bytes(data[4:6], "little")
        status.update(
            state="fault" if flags else "online",
            status_byte=flags,
            position_ticks=ticks,
            angle_deg=((ticks - bench.CENTER + 2048) % 4096 - 2048) * 360 / 4096,
            load_pct=(-1 if load & 0x400 else 1) * (load & 0x3FF) / 10,
            voltage_v=data[6] / 10,
            temperature_c=data[7],
        )
    adapter = {
        "state": "online" if responding else "unverified",
        "responding": responding,
        "expected": len(bench.HARAMBOT_IDS),
        "port": UART,
    }
    if corrupt:
        adapter.update(state="fault", reason="corrupt_reply", corrupt=corrupt)
    return {"adapter": adapter, "servos": servos}


def imu_status():
    try:
        import board
        import busio
        from adafruit_bno08x import BNO_REPORT_ACCELEROMETER, BNO_REPORT_GYROSCOPE
        from adafruit_bno08x.i2c import BNO08X_I2C
    except ImportError:
        return {"state": "unavailable", "detail": "BNO085 driver is missing on the Pi."}

    try:
        if device_users(I2C):
            return {"state": "busy", "detail": "Another process is using the I²C bus."}
    except (OSError, subprocess.SubprocessError):
        return {"state": "unavailable", "detail": "Could not check the Pi’s I²C bus."}

    try:
        with busio.I2C(board.SCL, board.SDA, frequency=400_000) as i2c:
            sensor = BNO08X_I2C(i2c, address=IMU_ADDRESS)
            sensor.enable_feature(BNO_REPORT_ACCELEROMETER)
            sensor.enable_feature(BNO_REPORT_GYROSCOPE)
            acceleration, gyro = sensor.acceleration, sensor.gyro
            if all(values is not None and all(map(math.isfinite, values)) for values in (acceleration, gyro)):
                return {"state": "online", "acceleration_ms2": acceleration, "gyro_rad_s": gyro}
    except PermissionError:
        return {"state": "unavailable", "detail": "The Studio probe cannot access the Pi’s I²C bus."}
    except OSError:
        return {"state": "disconnected", "detail": "BNO085 did not respond at I²C address 0x4A."}
    except (RuntimeError, ValueError):
        pass
    return {"state": "fault", "detail": "BNO085 did not return valid readings."}


def sample():
    sys.path.insert(0, str(Path.home() / "harambot" / "hardware"))
    try:
        import servo_bench
    except ImportError:
        emit(adapter={"state": "unavailable", "detail": "servo_bench.py is missing on the Pi."})
        emit(imu=imu_status())
        return

    # The control runtime opens the UART before the IMU. Hold the UART until both reads finish.
    try:
        with exclusive_uart(servo_bench) as fd:
            emit(**read_servos(fd, servo_bench))
            emit(imu=imu_status())
    except (OSError, termios.error, subprocess.SubprocessError) as e:
        if isinstance(e, BlockingIOError) or getattr(e, "errno", None) == errno.EBUSY:
            busy = {"state": "busy", "detail": "Another process is using the servo UART."}
            emit(adapter=busy, imu=busy)
        else:
            emit(adapter={"state": "unavailable", "detail": f"Could not open {UART} for diagnostics."})
            emit(imu=imu_status())


def motion_status():
    try:
        from harambot_runtime.studio_control import standing_policies

        export = Path.home() / "harambot" / "out_robot" / "robot.json"
        tasks = json.loads(export.read_text())["policies"]
        if tasks:
            wave_ready = (export.parent / "wave.json").is_file()
            return {"policies": standing_policies(tasks, wave=True) if wave_ready else standing_policies(tasks)}
    except (ImportError, OSError, ValueError, KeyError):
        pass
    return {"policies": []}


if __name__ == "__main__":
    emit(pi=pi_status())
    sample()
    emit(motion=motion_status())
    emit(camera=camera_status())
