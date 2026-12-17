"""Robot Studio's Hardware tab for Snappy: a read-only snapshot, run on the Pi over SSH (Studio sends this file;
robot.toml [hardware_status]). Standard library only.

The servos and the IMU are read by the runtime (server.py), which holds the servo UART and the I2C bus: this asks its
/state on the Pi itself and never opens either, so it can't disturb a running policy. Without the runtime it says so
and reports only the Pi (temperature, power flags, uptime)."""
import json
import math
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

RUNTIME = "http://127.0.0.1:8080/state"
NO_RUNTIME = "Snappy's program (server.py) is not running on the Pi: start it to read the servos and the IMU."


def emit(**readings):
    print(json.dumps(readings, allow_nan=False), flush=True)


def pi_status():
    status = {"state": "online", "hostname": socket.gethostname()}
    for name, path, scale in [("temperature_c", "/sys/class/thermal/thermal_zone0/temp", 1000),
                              ("uptime_s", "/proc/uptime", 1)]:
        try:
            status[name] = float(Path(path).read_text().split()[0]) / scale
        except (OSError, ValueError, IndexError):
            pass
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=0.7, check=True)
        status["power_flags"] = int(out.stdout.strip().split("=")[1], 16)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return status


def finite(x, nd=None):
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return round(x, nd) if nd is not None else x


def from_runtime(st: dict) -> dict:
    """The Hardware tab's adapter, IMU and servos from the runtime's /state."""
    joints, ids = st.get("joints") or [], st.get("ids") or []
    missing = set(st.get("missing") or [])
    health = st.get("health") or {}
    q, target = st.get("q") or [], st.get("target") or []
    servos = {}
    for i, (j, sid) in enumerate(zip(joints, ids)):
        name = j.removesuffix("_joint")
        h = health.get(j) or {}
        s = {"label": name, "joint": name}
        if j in missing or "error" in h:
            s.update(state="disconnected", detail="No reply on the last read.")
        else:
            s.update(state="fault" if h.get("status") else "online")
        if i < len(q) and q[i] is not None:
            s["joint_deg"] = round(math.degrees(q[i]), 1)
        if i < len(target) and target[i] is not None and st.get("mode") not in ("off", None):
            s["target_deg"] = round(math.degrees(target[i]), 1)
        for key, src, scale in (("load_pct", "load", 0.1), ("voltage_v", "volt", 1), ("temperature_c", "temp", 1),
                                ("current_ma", "current_mA", 1), ("status_byte", "status", 1)):
            v = finite(h.get(src))
            if v is not None:
                s[key] = round(v * scale, 1)
        servos[str(sid)] = s
    n = len(joints)
    adapter = {"state": "online" if n and not missing else "fault" if n else "unverified",
               "responding": n - len(missing), "expected": n, "port": "/dev/serial0 (held by the runtime)"}
    if missing:
        adapter["detail"] = f"Not answering: {', '.join(sorted(m.removesuffix('_joint') for m in missing))}"
    if st.get("torque_unknown"):
        adapter.update(state="fault", detail=f"Torque unconfirmed on IDs {st['torque_unknown']}")
    age = finite(st.get("imu_age_s"))
    imu = {"state": "fault" if st.get("imu_error") else "online" if age is not None and age <= 0.1 else "disconnected"}
    if st.get("imu_error"):
        imu["detail"] = st["imu_error"]
    elif not st.get("imu_verified"):
        imu.update(state="unverified", detail="Mounting not measured (cli.py imu-calibrate, or the page's IMU buttons).")
    if st.get("gyro"):
        imu["gyro_rad_s"] = [round(x, 3) for x in st["gyro"]]
    if st.get("gravity"):
        imu["gravity"] = [round(x, 3) for x in st["gravity"]]
    if st.get("imu_hz"):
        imu["rate_hz"] = st["imu_hz"]
    runtime = f"{st.get('mode')}" + (f" ({st['note']})" if st.get("note") else "") + \
        f", torque limit {round((st.get('torque_limit') or 0) / 10)} %, frame {st.get('frame_ms')} ms"
    if st.get("policy"):
        runtime += f", policy {st['policy']}"
    return {"adapter": adapter, "imu": imu, "servos": servos, "runtime": runtime}


def main():
    pi = pi_status()
    try:
        with urllib.request.urlopen(RUNTIME, timeout=2) as r:
            st = json.loads(r.read())
    except (OSError, ValueError):
        pi["runtime"] = "not running"
        emit(pi=pi)
        off = {"state": "unavailable", "detail": NO_RUNTIME}
        emit(adapter=off, imu=off)
    else:
        got = from_runtime(st)
        pi["runtime"] = got.pop("runtime")
        emit(pi=pi)
        emit(**got)
    emit(camera={"state": "unavailable", "none": True, "detail": "Snappy has no camera."})


if __name__ == "__main__":
    sys.exit(main())
