"""Torque-off IMU timing test for Harambot's Pi. Run from hardware with the phone idle.

Reads all 19 servo positions and the IMU and computes Stand targets in memory only.
No servo writes, torque commands, configuration changes to the servos or motion session.
Times through command preparation, reserving wire time for the unsent goal packet.
"""
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import pose_setup_pi as setup
import servo_bench as bench
from studio_probe import I2C, device_users, exclusive_uart
from harambot_runtime import imu, shove, phone_robot as rt, phone_control as controls


def idle():
    pid = int(subprocess.check_output(["systemctl", "show", "-p", "MainPID", "--value", "harambot-phone.service"]))
    if pid and any(f.read_text().strip() for f in Path("/proc", str(pid), "task").glob("*/children")):
        raise RuntimeError("The phone has an active worker")
    if device_users(I2C):
        raise RuntimeError("IMU already in use")


def verify(servos):
    if len(servos.ids) != 19 or servos.baud != rt.PARALLEL_SENSOR_BAUD:
        raise RuntimeError("Requires the 19-servo 500 kbaud configuration")
    if wrong := setup.torque_mismatches(servos, 0):
        raise RuntimeError(f"Cannot confirm torque off on {wrong}")
    voltage = []
    for sid in servos.ids:
        v, temp, _, fault = setup.read(servos, sid, bench.REG_VOLT, 4)
        if fault:
            raise RuntimeError(f"Servo {sid} reported {fault:#x}")
        voltage.append(setup.check_status(sid, v, temp))
    return dict(torque_off=len(servos.ids), volts=[min(voltage), max(voltage)])


def sense(sensor, servos, worker, start):
    if worker:
        def delayed():
            time.sleep(max(0., start + rt.IMU_READ_OFFSET - time.monotonic()))
            return sensor.read_stamped()
        pending = worker.submit(delayed)
    q, dq = servos.read()
    sample = pending.result(timeout=rt.IMU_READ_TIMEOUT) if worker else sensor.read_stamped()
    return (*sample, q, dq)


def workload(cfg, files, servos):
    # Exercise the actual policy and current phone gesture logic, regardless of the
    # robot's resting posture. Do not start the state machine's physical run loop.
    ctl = rt.Controller(cfg, files)
    target = np.array([j['default'] for j in cfg['joints']])
    ctl.start("stand", target)
    pose = controls.StandPose(cfg["joints"], servos.active_joint_indices)
    pose.enable(True)
    pose.CROUCH, pose.BRACE_RATE = shove.STAND_CROUCH, shove.BRACE_RATE
    smoothing = rt.TargetSmoothing(target, target)
    limiter = rt.sit_current_limiter()

    def prepare(i, gyro, gravity, q, dq, sensor, stamps):
        nonlocal target
        pose.levels = ((.6, .6, .2, -.3, 0., 0.) if i % 200 < 100 else pose.NEUTRAL)
        oq, odq = pose.observed(q, dq)
        task = ctl.current
        obs = task.observation(gyro, gravity, oq, odq)
        raw = task.apply_action(ctl.policies["walk"].act(obs))
        task.advance(advance_phase=False)
        ctl.measure(gyro, gravity, oq, odq)
        if sensor.threaded:
            gyro, gravity, stamps = sensor.read_stamped()
        desired = pose.apply("stand", target, raw, gyro=gyro, gravity=gravity)
        rapid = smoothing.update(desired, q, gyro, gravity, state="stand", run_stopping=False, elapsed=i*rt.PERIOD)
        target = rt.limit_targets(target, desired, walk_command=ctl.command, policy_state="stand", reversals=rapid)
        pose.wrote(target, raw, rt.PERIOD)
        limiter.apply(target, q, dq, servos.active_joint_indices, limit=False)
        # Match Servos.write packing without passing these bytes to any bus.
        angles = np.clip(target[servos.active_joint_indices], servos.lo, servos.hi)
        ticks = np.clip(np.round(servos.center + servos.sign*(angles + servos.bias)*servos.tpr), 0, 4095).astype(int)
        return b"".join(bytes((sid, step & 255, step >> 8)) for sid, step in zip(servos.ids, ticks)), stamps
    return prepare


def stats(values):
    return dict(zip(("median", "p95", "p99", "max"), np.round(np.percentile(values, [50, 95, 99, 100]), 4).tolist()))


def measure(cfg, files, servos, sensor, n):
    prepare = workload(cfg, files, servos)
    rows = []
    warmup = 30
    with (nullcontext(None) if sensor.threaded else ThreadPoolExecutor(max_workers=1)) as worker:
        due = time.monotonic()
        for i in range(-warmup, n):
            if i == 0:
                cpu = time.process_time()
                before = dict(servos.stats)
                errors, repeats, full = sensor.stats["errors"], sensor.raw.repeats, sensor.raw.full_polls
            start = time.monotonic()
            gyro, gravity, stamps, q, dq = sense(sensor, servos, worker, start)
            read = time.monotonic()
            payload, latest = prepare(i, gyro, gravity, q, dq, sensor, stamps)
            ready = time.monotonic()
            # 8 byte framing plus 3 bytes per servo, 8N1. No target is sent.
            time.sleep((8 + len(payload)) * 10 / servos.baud)
            sid = servos.ids[i % len(servos.ids)]
            mv, temp, _, fault = setup.read(servos, sid, bench.REG_VOLT, 4)
            end = time.monotonic()
            setup.check_status(sid, mv, temp)
            if fault or not np.isfinite(gyro).all() or not .85 <= np.linalg.norm(gravity) <= 1.15:
                raise RuntimeError("Invalid sensor or servo status")
            if i >= 0:
                rows.append((start, read, ready, end, *latest[0], *latest[1], *stamps[0], *stamps[1]))
            due += rt.PERIOD
            time.sleep(max(0., due-time.monotonic()))
    cpu = time.process_time()-cpu
    table = np.array(rows)
    start, read, ready, end = table[:, :4].T
    duration = start[-1]-start[0]
    result = dict(cycles=n, seconds=round(duration, 3), cpu_pct_one_core=round(cpu/(duration+rt.PERIOD)*100, 2),
                  period_ms=stats(1e3*np.diff(start)), ready_ms=stats(1e3*(ready-start)),
                  compute_ms=stats(1e3*(ready-read)), loop_ms=stats(1e3*(end-start)),
                  deadlines_missed=int(np.count_nonzero(end-start > rt.PERIOD)),
                  imu_errors=sensor.stats["errors"]-errors, duplicate_packets=sensor.raw.repeats-repeats,
                  full_polls=sensor.raw.full_polls-full, servo={k: v-before[k] for k, v in servos.stats.items()})
    for name, idx in (("gyro", 4), ("orientation", 9), ("policy_gyro", 14), ("policy_orientation", 19)):
        rx, seq, offset, count, missing = table[:, idx:idx+5].T
        result[name] = dict(hz=round((count[-1]-count[0])/duration, 2),
                            reused=int(np.count_nonzero(np.diff(count)==0)), missing=int(missing[-1]-missing[0]),
                            receipt_to_ready_ms=stats(1e3*(ready-rx)), sh2_offset_us=stats(offset),
                            adjusted_ms=stats(1e3*(ready-rx)-offset/1000))
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=300)
    parser.add_argument("--profiles", nargs="+", choices=("baseline", "100/100", "200/100", "200/200", "400/100", "400/200", "400/400"),
                        default=["baseline", "200/100", "400/100", "400/400"])
    parser.add_argument("--bundle", type=Path, default=Path("../out_robot_walk_lift2m_sym"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 25 <= args.cycles <= 6000:
        parser.error("Use 25 to 6000 cycles per profile")
    cfg, files = rt.load(args.bundle)
    installed, _, _ = setup.configuration()
    if cfg["dt"] != .02 or [j["id"] for j in cfg["joints"]] != [j["id"] for j in installed["joints"]]:
        raise RuntimeError("Wrong policy configuration")
    boot = setup.BOOT.read_text().strip()
    idle()
    setup.health(boot)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with rt._stop_on_termination(), exclusive_uart(bench) as fd, rt._performance_governor():
        idle()
        servos = setup.locked_servos(installed, fd)
        print(json.dumps(dict(pre=verify(servos))), flush=True)
        try:
            for index, name in enumerate(args.profiles):
                idle()
                setup.health(boot)
                threaded = name != 'baseline'
                gyro, orientation = map(int, name.split('/')) if threaded else (50, 50)
                device_cfg = dict(installed, imu=dict(installed["imu"]))
                if threaded:
                    device_cfg["imu"]["stream_hz"] = (gyro, orientation)
                sensor = imu.IMU(device_cfg, quiet=None if not threaded else servos.quiet)
                try:
                    result, rows = measure(cfg, files, servos, sensor, args.cycles)
                finally:
                    sensor.close()
                result["profile"] = name
                result["post"] = verify(servos)
                np.save(args.out / f"timing-{index}.npy", np.array(rows))
                (args.out / f"summary-{index}.json").write_text(json.dumps(result, indent=2))
                print(json.dumps(result), flush=True)
        finally:
            # Restore the original two 50 Hz requests before releasing the UART.
            restored = imu.IMU(installed)
            try:
                restored.read()
            finally:
                restored.close()
            print(json.dumps(dict(post=verify(servos), power=setup.health(boot), restored_hz=50)), flush=True)


if __name__ == "__main__":
    main()
