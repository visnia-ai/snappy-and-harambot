"""Pi side of pose_setup.py. Use the workstation script to plan a movement."""
from __future__ import annotations

import hashlib
import json
import math
import signal
import subprocess
import sys
import termios
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import servo_bench as bench
from harambot_runtime import imu, robot, servos as driver
from harambot_runtime.motion_profile import minimum_jerk, position_seconds
from studio_probe import I2C, exclusive_uart, device_users, pi_status

ROOT = Path("../out_robot")
BOOT = Path("/proc/sys/kernel/random/boot_id")
PERIOD = 0.04
HOLD_S = 60.
MAX_SPEED = math.radians(4.)
POSITION_TOLERANCE = math.radians(1.5)
POSE_MOVED = 75
STAND_S = 4.


class PoseMoved(RuntimeError):
    pass


def emit(phase, **fields):
    print(json.dumps(dict(phase=phase, **fields), allow_nan=False), flush=True)


HWMON = Path("/sys/class/hwmon")
# get_throttled bits 16 and 18 describe the past. Never ignore live flags,
# unrelated history (including temperature limits), or unknown bits.
UNDERVOLTAGE_HISTORY = (0x10000, 0x50000)
RECOVERY_SECONDS = 5.
_session_power = None


def _read_power(expected_boot):
    flags = pi_status().get("power_flags")
    if not expected_boot or BOOT.read_text().strip() != expected_boot:
        raise RuntimeError("Raspberry Pi restarted. Reconnect before positioning.")
    if type(flags) is not int or flags < 0:
        raise RuntimeError("Raspberry Pi power status unavailable.")
    if flags == 0:
        return flags
    if flags & 1:
        raise RuntimeError("Raspberry Pi undervoltage is active. Check the Pi supply.")
    if flags not in UNDERVOLTAGE_HISTORY:
        raise RuntimeError(f"Raspberry Pi power or thermal warning (0x{flags:x}).")
    # A previous dip can mask another dip in the sticky bits. Check the
    # independent kernel alarm on every sample, even after accepting history.
    alarms = [(d / "in0_lcrit_alarm").read_text().strip() for d in HWMON.glob("hwmon*")
              if (d / "name").read_text().strip() == "rpi_volt"]
    if alarms != ["0"]:
        raise RuntimeError("Raspberry Pi voltage alarm is active or unavailable.")
    return flags


def _check_recovery(boot):
    # Only run journalctl before arming, never in the powered feedback loop.
    try:
        event = json.loads(subprocess.check_output(
            ["journalctl", "-k", "-b", "--no-pager", "-g", "Undervoltage detected|Voltage normalised",
             "-o", "json", "--output-fields=MESSAGE", "-n", "1"], timeout=1.))
        recovered = int(event["__MONOTONIC_TIMESTAMP"]) / 1e6
        if (event["_BOOT_ID"] != boot.replace("-", "") or not event["MESSAGE"].endswith("Voltage normalised")
                or not 0 < recovered <= time.monotonic() - RECOVERY_SECONDS):
            raise ValueError
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise RuntimeError("Pi voltage recovery unconfirmed. Check power and wait for stable voltage.") from exc


def health(expected_boot):
    flags = _read_power(expected_boot)
    if _session_power is not None:
        if _session_power != (expected_boot, flags):
            raise RuntimeError(f"Raspberry Pi power flags changed during positioning (0x{flags:x}).")
    elif flags:
        _check_recovery(expected_boot)
        for _ in range(2):
            time.sleep(.15)
            if _read_power(expected_boot) != flags:
                raise RuntimeError("Raspberry Pi power changed during startup.")
    return flags


@contextmanager
def _power_session(boot):
    # One motion session owns the exclusive UART. Its stand monitor runs in
    # a separate thread and must see the same pre-arm baseline.
    global _session_power
    _session_power = (boot, health(boot))
    try:
        yield
    finally:
        _session_power = None


def configuration():
    exported = (ROOT / "robot.json").read_bytes()
    calibrated = Path("calibration.json").read_bytes()
    cfg, calibration = json.loads(exported), json.loads(calibrated)
    if cfg["robot"] != "harambot-v1.1" or not cfg["servo"]["sign_confirmed"] or not cfg["imu"]["confirmed"]:
        raise RuntimeError("An installed and calibrated Harambot model is required")
    records = calibration["offsets"]
    for joint in cfg["joints"]:
        sid, name = joint["id"], joint["name"]
        record = records[str(sid)]
        if (record["joint"].replace(" ", "_") != name or record["sign"] not in (-1, 1)
                or record.get("steps", 0) != 0):
            raise RuntimeError(f"Unsupported calibration for {name}")
        if sid in cfg["servo"]["active_ids"] and joint.get("sign", cfg["servo"]["sign"]) != record["sign"]:
            raise RuntimeError(f"The installed direction differs from calibration for {name}")
        joint["sign"] = record["sign"]
        if name.startswith("neck_"):
            joint["default"] = 0.
    cfg["servo"]["active_ids"] = [joint["id"] for joint in cfg["joints"]]
    signature = hashlib.sha256(exported + b"\0" + calibrated).hexdigest()
    return cfg, records, signature


def locked_servos(cfg, fd):
    # Reuse the runtime driver on the already-locked descriptor.
    original = driver.Bus

    def use_fd(port, baud):
        bench.configure_uart(fd, baud)
        termios.tcflush(fd, termios.TCIOFLUSH)
        bus = object.__new__(original)
        bus.fd = fd
        return bus

    driver.Bus = use_fd
    try:
        return driver.Servos(cfg, bench.PI_UART)
    finally:
        driver.Bus = original


def read(servos, sid, address, size):
    reply = servos.read_reg(sid, address, size, tries=6)
    if reply is None:
        raise OSError(f"Servo {sid} did not answer register {address}")
    return reply


def torque_mismatches(servos, expected):
    flags = {sid: servos.read_reg(sid, bench.REG_TORQUE, 1, tries=6) for sid in servos.ids}
    return {sid: flag[0] if flag else None for sid, flag in flags.items() if flag != bytes([expected])}


def angles(servos):
    for _ in range(3):
        stale = servos.stats["stale"]
        result = servos.angles()
        if servos.stats["stale"] == stale:
            if any(not 0 <= servos._raw[sid] <= 4095 for sid in servos.ids):
                raise RuntimeError("An encoder is outside its one-turn range. Check that servo before moving")
            return result
    raise OSError("Could not read a fresh position from every servo")


def check_status(sid, mv, temp):
    v = mv / 10
    if v < robot.V_MIN or (temp > robot.T_MAX and sid not in robot.IGNORE_TEMP):
        raise RuntimeError(f"Servo {sid} reported {v:.1f} V and {temp} C")
    return v


def voltage(servos, sid):
    return check_status(sid, *read(servos, sid, bench.REG_VOLT, 2))


def tilt_degrees(g):
    magnitude = float(np.linalg.norm(g))
    if not .85 <= magnitude <= 1.15:
        raise RuntimeError("Invalid torso orientation reading")
    return math.degrees(math.acos(float(np.clip(-g[2] / magnitude, -1., 1.))))


def tilt(sensor):
    return tilt_degrees(sensor.read()[1])


@contextmanager
def connected(cfg, records, boot):
    with exclusive_uart(bench) as fd:
        servos = locked_servos(cfg, fd)
        if wrong := torque_mismatches(servos, 0):
            raise RuntimeError(f"Initial torque-off verification failed on {wrong}")
        for sid in servos.ids:
            raw = int.from_bytes(read(servos, sid, bench.REG_OFFSET, 2), "little")
            offset = -(raw & 0x7fff) if raw & 0x8000 else raw
            if offset != records[str(sid)]["servo_offset"] or read(servos, sid, bench.REG_LOCK, 1) != b"\x01":
                raise RuntimeError(f"Stored offset or calibration lock did not verify on servo {sid}")
        with _power_session(boot):
            if device_users(I2C):
                raise RuntimeError("Another process is using the torso sensor bus")
            sensor = imu.IMU(cfg, quiet=servos.quiet)
            try:
                health(boot)
                yield servos, sensor
            finally:
                sensor.close()


def release(servos):
    held_signals = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)
    handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in held_signals}
    try:
        for _ in range(2):
            try:
                servos.torque(False)
            except OSError:
                pass
            servos.torque_off_each()
            wrong = torque_mismatches(servos, 0)
            if not wrong:
                emit("torque_off_verified", servos=len(servos.ids))
                return
        emit("torque_off_unverified", servos=wrong)
        raise RuntimeError("Torque release could not be verified. Cut bench power")
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def prepare_stand(cfg, servos):
    neck_ids = {j["id"] for j in cfg["joints"] if j["name"].startswith("neck_")}
    body_cfg = dict(cfg, servo=dict(cfg["servo"], active_ids=[sid for sid in servos.ids if sid not in neck_ids]))
    body = locked_servos(body_cfg, servos.bus.fd)
    body.quiet = servos.quiet
    _, files = robot.load(ROOT)
    controller = robot.Controller(body_cfg, files)
    if controller.task_of("stand") != "walk" or controller.dt != robot.PERIOD:
        raise RuntimeError("The installed zero-speed walk policy is unavailable")
    return body, controller, neck_ids


def stand_trial(servos, sensor, prepared, pose, boot, keyboard, write_targets=True):
    """Take over the already-powered pose with the zero-speed actor."""
    body, controller, neck_ids = prepared
    body_ids = body.active_joint_indices
    warm, countdown, catch = 1.2, 2.5, 2.5
    done = threading.Event()
    power_error = []

    def check_power():
        while not done.wait(.8):
            try:
                health(boot)
            except (OSError, RuntimeError) as exc:
                power_error.append(str(exc))
                return

    def read_status(sid):
        if sid in neck_ids:
            data = read(servos, sid, bench.REG_POS, 8)
            raw = int.from_bytes(data[:2], "little")
            if raw > 4095 or (write_targets and abs(raw - servos.center) > .09 * servos.tpr):
                raise RuntimeError(f"Neck servo {sid} left its centered position")
            return check_status(sid, *data[-2:])
        return voltage(servos, sid)

    controller.start("stand", pose)
    targets = pose.copy()
    frames = []
    low_voltage = math.inf
    release_at = trial_start = trial_end = None
    overruns = stale_streak = 0
    lag_since = None
    watcher = threading.Thread(target=check_power, daemon=True)
    watcher.start()
    try:
        start = next_time = previous = time.monotonic()
        for index in range(round((warm + countdown + STAND_S + catch + 4.) / robot.PERIOD)):
            now = time.monotonic()
            pressed = keyboard.key()
            if pressed in ("x", "\x1b"):
                return
            if now - previous > .10 or power_error:
                raise RuntimeError(power_error[0] if power_error else "The standing loop lost timely feedback")
            previous = now
            gyro, gravity = sensor.read()
            inclination = tilt_degrees(gravity)
            if inclination >= 16.:
                raise RuntimeError(f"The torso tilted {inclination:.1f} degrees")
            if release_at is None and now - start >= warm:
                if inclination > 8.:
                    raise RuntimeError("Support the torso upright for the release cue")
                release_at = now + countdown
                emit("release_countdown", seconds=countdown)
            if release_at is not None and trial_start is None and now >= release_at:
                if inclination > 8.:
                    raise RuntimeError("The torso tilted before the release cue")
                trial_start = now
                emit("floor_interval_begin", seconds=STAND_S)
            if trial_start is not None and trial_end is None and now - trial_start >= STAND_S:
                trial_end = now
                emit("floor_interval_end", support_grace_seconds=catch)
            if trial_end is not None and (pressed == "c" or now - trial_end >= catch):
                emit("floor_complete", seconds=round(trial_end - trial_start, 3), frames=len(frames),
                     peak_tilt=round(max(row[0] for row in frames), 2),
                     missed_frames=sum(row[1] > robot.PERIOD for row in frames),
                     min_voltage=round(low_voltage, 2))
                return
            stale_before = body.stats["stale"]
            q, dq = body.read()
            if any(not 0 <= body._raw[sid] <= 4095 for sid in body.ids):
                raise RuntimeError("A standing encoder left its one-turn range")
            stale_streak = stale_streak + 1 if body.stats["stale"] > stale_before else 0
            if stale_streak >= 3:
                raise RuntimeError("Repeated stale servo feedback during the stand")
            desired = controller.step(gyro, gravity, q, dq)
            if controller.state != "stand" or controller.task != "walk" or not np.isfinite(desired).all():
                raise RuntimeError("The policy left the zero-speed standing state")
            f = min(index * robot.PERIOD / .6, 1.)
            blended = pose + f*f*(3. - 2.*f)*(desired - pose)
            targets += np.clip(blended - targets, -robot.MAX_STEP, robot.MAX_STEP)
            if write_targets:
                body.write(targets)
            else:
                # Reserve the same wire time in the torque-off rehearsal.
                time.sleep((8 + 3 * len(body.ids)) * 10 / body.baud)
            low_voltage = min(low_voltage, read_status(servos.ids[index % len(servos.ids)]))
            error = float(np.rad2deg(np.max(np.abs((q - targets)[body_ids]))))
            lag_since = (now if lag_since is None else lag_since) if write_targets and error > 14. else None
            if lag_since is not None and now - lag_since >= .25:
                raise RuntimeError(f"Standing joint tracking error reached {error:.1f} degrees")
            elapsed = time.monotonic() - now
            overruns = overruns + 1 if elapsed > robot.PERIOD else 0
            if overruns >= 6:
                raise RuntimeError("The standing loop missed six consecutive control deadlines")
            if trial_start is not None and trial_end is None:
                frames.append((inclination, elapsed))
            next_time += robot.PERIOD
            time.sleep(max(0., next_time - time.monotonic()))
        raise TimeoutError("The standing window expired")
    finally:
        done.set()
        watcher.join(timeout=.7)


def ramp_segments(waypoints, *, max_speed=MAX_SPEED, target_seconds=0., min_segment=2.):
    durations = [max(min_segment, position_seconds(float(np.max(np.abs(b - a))), max_speed))
                 for a, b in zip(waypoints, waypoints[1:])]
    scale = max(1., target_seconds / sum(durations))
    return [(a, b, seconds * scale) for a, b, seconds in zip(waypoints, waypoints[1:], durations)]


def ramp_pose(servos, sensor, path, boot, *, arm, keep_going, max_speed=MAX_SPEED, target_seconds=0.,
              min_segment=2., include_feedback=False, wait_for_enable=None, replan=None, on_ramp=None):
    """Move to checked waypoints, then return the on-tick safety checks for a fixed hold.

    With `replan`, the route is found after torque is on (2026-12-04): a robot held by hand
    never keeps its limp pose within a degree for the seconds a route check takes, so the
    older order (check the route, then require the same pose) failed every time. The joints
    are frozen where they are, `replan(q, tick)` returns (path, target_seconds, min_segment)
    from that held pose while calling `tick()` at least every 0.2 s (the same guards as the
    ramp), `on_ramp(seconds)` is told the ramp's length, and `path` is not used. `arm` is
    called with None in this mode, before torque.
    """
    q = angles(servos)
    if replan is None and np.max(np.abs(q - path[0])) > POSITION_TOLERANCE:
        raise PoseMoved("The limp pose moved while the route was checked")
    if tilt(sensor) > 25.:
        raise RuntimeError("Support the torso closer to upright before positioning")
    min_voltage = min(voltage(servos, sid) for sid in servos.ids)
    limits = np.array([np.frombuffer(read(servos, sid, bench.REG_MIN_ANGLE, 4), dtype="<u2")
                       for sid in servos.ids])

    def to_ticks(target):
        words = np.rint(servos.center + servos.sign * target * servos.tpr).astype(int)
        if np.any((words < limits[:, 0]) | (words > limits[:, 1]) | (words < 0) | (words > 4095)):
            raise RuntimeError("A target exceeds a servo's electrical position limits")
        return words

    def write(target):
        words = to_ticks(target)
        servos._sync_write(bench.REG_GOAL_POS, [int(word).to_bytes(2, "little") for word in words])
        return words

    def verify_goals(words):
        for sid, word in zip(servos.ids, words):
            if int.from_bytes(read(servos, sid, bench.REG_GOAL_POS, 2), "little") != word:
                raise RuntimeError(f"Servo {sid} position command did not verify")

    def route(start, path, target_seconds, min_segment):
        waypoints = np.vstack([start, path[1:]])
        # A limp joint can drift outside the model's travel. Hold the measured
        # starting tick and permit only a return toward its normal range.
        lower, upper = np.minimum(start, servos.lo), np.maximum(start, servos.hi)
        if not np.all((waypoints >= lower - 1e-9) & (waypoints <= upper + 1e-9)):
            raise PoseMoved("The starting pose changed the checked return envelope")
        below, above = start < servos.lo, start > servos.hi
        if (np.any(np.diff(np.minimum(waypoints[:, below], servos.lo[below]), axis=0) < -1e-9)
                or np.any(np.diff(np.maximum(waypoints[:, above], servos.hi[above]), axis=0) > 1e-9)):
            raise RuntimeError("A recovery target would move a joint farther out of range")
        # A monotonic interpolation between checked endpoints stays in the same electrical range.
        to_ticks(waypoints)
        segments = ramp_segments(waypoints, max_speed=max_speed, target_seconds=target_seconds,
                                 min_segment=min_segment)
        return waypoints, segments, sum(seconds for _, _, seconds in segments)

    elapsed_plan = None
    if replan is None:
        waypoints, segments, elapsed_plan = route(q, path, target_seconds, min_segment)
    next_health = 0.
    status_index = 0
    lag_since = None
    latest = time.monotonic()

    def feedback(now, *, max_tilt=25.):
        nonlocal next_health, min_voltage, status_index, latest
        if now - latest > .24:
            raise TimeoutError("Lost timely feedback during positioning")
        latest = now
        if tilt(sensor) > max_tilt:
            raise RuntimeError("The supported torso tilted too far")
        actual = angles(servos)
        sid = servos.ids[status_index % len(servos.ids)]
        min_voltage = min(min_voltage, voltage(servos, sid))
        status_index += 1
        if now >= next_health:
            health(boot)
            next_health = now + .8
        return actual

    def sample(target, now):
        nonlocal lag_since
        actual = feedback(now)
        differences = np.abs(actual - target)
        error = math.degrees(float(differences.max()))
        lag_since = (now if lag_since is None else lag_since) if error > 5. else None
        if error > 9. or (lag_since is not None and now - lag_since > .25):
            index = int(np.argmax(differences))
            sid = servos.ids[index]
            name = bench.HARAMBOT_IDS.get(sid, f"servo {sid}")
            raise RuntimeError(f"The {name} was {error:.1f}° from its target. "
                               f"Measured {math.degrees(actual[index]):.1f}°, target {math.degrees(target[index]):.1f}°.")
        return error, min_voltage

    if wait_for_enable is not None:
        wait_for_enable(q)
        health(boot)
        if wrong := torque_mismatches(servos, 0):
            raise RuntimeError(f"Torque changed before positioning on {wrong}")

    if not keep_going():
        return
    if replan is None:
        verify_goals(write(q))
        if np.max(np.abs(angles(servos) - q)) > math.radians(1.):
            raise PoseMoved("The robot moved before torque could be enabled")
    else:
        # Take the pose as it is now: each try needs it steady for well under 0.1 s.
        for _ in range(5):
            q = angles(servos)
            verify_goals(write(q))
            if np.max(np.abs(angles(servos) - q)) <= math.radians(1.):
                break
        else:
            raise PoseMoved("Hold Harambot still for a moment so torque can be enabled")
    if not keep_going():
        return
    if tilt(sensor) > 25.:
        raise RuntimeError("Support the torso closer to upright before positioning")
    arm(elapsed_plan)
    servos.torque(True)
    if wrong := torque_mismatches(servos, 1):
        raise RuntimeError(f"Torque enable did not verify on {wrong}")
    if replan is not None:
        latest = time.monotonic()
        path, target_seconds, min_segment = replan(q, lambda: sample(q, time.monotonic()))
        waypoints, segments, elapsed_plan = route(q, path, target_seconds, min_segment)
        if on_ramp is not None:
            on_ramp(elapsed_plan)
        latest = time.monotonic()
    next_write = time.monotonic()
    for initial, final, duration in segments:
        steps = math.ceil(duration / PERIOD)
        for step in range(1, steps + 1):
            if not keep_going():
                return
            now = time.monotonic()
            # Advance one point per completed frame, even when feedback arrives late.
            target = initial + minimum_jerk(step / steps) * (final - initial)
            sample(target, now)
            time.sleep(max(0., next_write - time.monotonic()))
            if not keep_going():
                return
            write(target)
            next_write = time.monotonic() + PERIOD
    target = waypoints[-1]
    verify_goals(to_ticks(target))
    latest = time.monotonic()
    if include_feedback:
        return target, sample, feedback
    return target, sample


def move(servos, sensor, path, boot, prepared=None):
    def timeout(_signum, _frame):
        raise TimeoutError("The powered positioning window expired")

    previous_alarm = signal.signal(signal.SIGALRM, timeout)
    armed = False

    def arm(elapsed_plan):
        nonlocal armed
        signal.setitimer(signal.ITIMER_REAL, elapsed_plan + HOLD_S + 5.)
        emit("arming", ramp_seconds=round(elapsed_plan, 1), hold_seconds=HOLD_S)
        armed = True

    try:
        with robot.Keyboard() as keyboard:
            result = ramp_pose(servos, sensor, path, boot, arm=arm,
                               keep_going=lambda: keyboard.key() not in ("x", "\x1b"))
            if result is None:
                return
            target, sample = result
            start = time.monotonic()
            notified = False
            ready = False
            while True:
                pressed = keyboard.key()
                if pressed in ("x", "\x1b"):
                    return
                now = time.monotonic()
                error, min_voltage = sample(target, now)
                elapsed = now - start
                if not ready and elapsed >= .6:
                    if error > 3.:
                        raise RuntimeError(f"The pose did not settle within three degrees ({error:.1f})")
                    emit("position_ready", max_error_degrees=round(error, 2), hold_seconds=HOLD_S,
                         ready_command="b" if prepared is not None else None)
                    ready = True
                if ready and elapsed < HOLD_S and pressed == "b" and prepared is not None:
                    if tilt(sensor) > 8. or error > 4.:
                        emit("support_adjustment", reason="Bring the torso upright while keeping it supported")
                    else:
                        signal.setitimer(signal.ITIMER_REAL, STAND_S + 12.)
                        emit("balance_started")
                        with robot._performance_governor():
                            stand_trial(servos, sensor, prepared, target, boot, keyboard)
                        return
                if not notified and elapsed >= HOLD_S - 5.:
                    emit("support_now", seconds_until_release=5.)
                    notified = True
                if elapsed >= HOLD_S:
                    emit("position_hold_complete", min_voltage=round(min_voltage, 2))
                    return
                time.sleep(max(0., now + PERIOD - time.monotonic()))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        if armed:
            release(servos)


def main():
    mode = sys.argv[1]
    if mode not in ("snapshot", "move", "rehearse"):
        raise SystemExit("Choose snapshot, move or rehearse through pose_setup.py")
    boot = BOOT.read_text().strip()
    cfg, records, signature = configuration()
    with robot._stop_on_termination(), connected(cfg, records, boot) as (servos, sensor):
        if mode == "snapshot":
            emit("snapshot", boot=boot, signature=signature, model=cfg["body_model_hash"], joints=cfg["joints"],
                 q=angles(servos).tolist(), tilt=tilt(sensor),
                 min_voltage=min(voltage(servos, sid) for sid in servos.ids), torque_off=len(servos.ids))
            return
        if mode == "rehearse":
            class NoKeys:
                def key(self):
                    return None

            prepared = prepare_stand(cfg, servos)
            with robot._performance_governor():
                stand_trial(servos, sensor, prepared, servos.default_angles, boot, NoKeys(), write_targets=False)
            if torque_mismatches(servos, 0):
                raise RuntimeError("Torque-off readback failed after rehearsal")
            emit("torque_off_verified", servos=len(servos.ids))
            return
        if not sys.stdin.isatty():
            raise RuntimeError("Use an interactive terminal for powered positioning")
        plan = json.loads(sys.argv[2])
        path = np.asarray(plan["path"], dtype=float)
        if plan["boot"] != boot or plan["signature"] != signature:
            raise PoseMoved("The controller or calibration changed since the read-only check")
        if (path.ndim != 2 or path.shape[1] != len(servos.ids) or not 2 <= len(path) <= 6
                or not np.isfinite(path).all() or not np.allclose(path[-1], servos.default_angles, atol=1e-8, rtol=0)):
            raise RuntimeError("Invalid standing pose route")
        prepared = prepare_stand(cfg, servos) if plan.get("stand") else None
        move(servos, sensor, path, boot, prepared)


if __name__ == "__main__":
    try:
        main()
    except PoseMoved as exc:
        emit("pose_moved", reason=str(exc))
        sys.exit(POSE_MOVED)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        emit("failed", reason=str(exc))
        sys.exit(1)
    except KeyboardInterrupt:
        emit("stopped")
        sys.exit(130)
