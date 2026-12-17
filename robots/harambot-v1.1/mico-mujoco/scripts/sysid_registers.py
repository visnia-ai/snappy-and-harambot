"""What the servos' own registers say in the robot's bench recordings: the firmware's position and speed gains,
the motor that fits them, each servo's voltage reading idle and loaded, and whether the current register can be used.

    python scripts/sysid_registers.py [FOLDER]        # default: ../out_bus_tests/2026-12-02 (not committed)

Reads recordings only; nothing here talks to the robot. Every file (hardware/sysid_supine.py's format: experiment A
on its back, B standing, balance, symmetry) holds, per 20 ms step, all joint angles and targets and registers 56-70 of
one servo: position, speed, load (PWM duty in 0.1 %, direction in bit 10), voltage (0.1 V), temperature, current.
The duty and speed registers have opposite signs for the same direction.

The numbers this prints are measurements of the registers. What follows from them through a datasheet figure or a
fitted stiffness is labelled an estimate.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.env import robot_like  # noqa: E402
from mico.servo import DATASHEET_KT, DATASHEET_R, ERROR_GAIN, HD1910_M6, MAX_PWM  # noqa: E402

STEP = 2 * np.pi / 4096  # rad per position count
IDLE_COUNTS = 18  # what the current register reads with no duty (its median over every recording)
DATASHEET_STALL_A = 2.0  # A at 7.4 V (HD-1910-C001 specification A/0, robots/crab-bot/docs/servo_hd1910.md)


def signed(lo, hi, bit=15):
    v = lo.astype(int) | hi.astype(int) << 8
    return np.where(v >> bit & 1, -(v & ((1 << bit) - 1)), v & ((1 << bit) - 1))


def load(path):
    d = np.load(path, allow_pickle=True)
    head = json.loads(str(d["header"]))
    raw = d["raw"]
    out = {k: d[k] for k in d.files if k != "header"}
    out.update(pos=signed(raw[:, 0], raw[:, 1]), speed=signed(raw[:, 2], raw[:, 3]),
               duty=signed(raw[:, 4], raw[:, 5], 10) / 1000., volt=raw[:, 6] / 10., current=signed(raw[:, 13], raw[:, 14]))
    return head, out


def main(folder):
    files = sorted(glob.glob(str(folder / "sysid*.npz")))
    if not files:
        sys.exit(f"no sysid*.npz in {folder}")
    logs = [load(f) for f in files]
    signs = next(np.array(h["signs"]) for h, _ in logs if "signs" in h)
    ids = np.array(logs[0][0]["ids"])
    column = {sid: i for i, sid in enumerate(ids)}
    rows = []
    for (head, d), path in zip(logs, files):
        n = len(d["k"])
        j = np.array([column[s] for s in d["raw_id"]])
        s = np.array(head.get("signs", signs))[j]
        k = np.arange(n)
        q = d["q"][k, j]
        # The block's own position is read with the duty; the angle in the same step's sync read gives its zero.
        angle = s * d["pos"] * STEP
        for sid in np.unique(d["raw_id"]):
            w = d["raw_id"] == sid
            angle[w] += np.median(q[w] - angle[w])
        target = d["targets"][np.maximum(k - 1, 0), j]  # in force when the block was read
        used = (d["raw_ok"] == 1) & (d["phase"] >= 2) & (k > 0)
        slope = np.gradient(d["q"], d["t"], axis=0)[k, j]
        # Joint frame: the speed register counts the servo's own way, the duty and current registers the other way.
        rows.append(np.column_stack([np.full(n, len(rows)), d["raw_id"], target - angle, s * d["speed"], -s * d["duty"],
                                     d["volt"], -s * d["current"], d["segment"], d["joint"], slope])[used])
        print(f"{os.path.basename(path):40s} {head.get('experiment', '?'):12s} {int(used.sum()):6d} steps")
    a = np.concatenate(rows)
    file, sid, error, counts, duty, volt, current, segment, tested, slope = a.T
    sid = sid.astype(int)

    print("\n1. Speed register")
    moving = np.abs(slope) > .5
    unit = np.linalg.lstsq(counts[moving, None], slope[moving], rcond=None)[0][0]
    print(f"   {unit:.4f} rad/s per count ({unit * 60 / (2 * np.pi):.3f} rpm), from the angle's slope over {moving.sum()} moving steps "
          f"(correlation {np.corrcoef(counts[moving], slope[moving])[0, 1]:.3f})")
    speed = counts * unit

    print("\n2. Firmware law, duty = P * error - D * speed (joint frame; |duty| under 0.9)")
    linear = np.abs(duty) < .9
    fits = {}
    for name, w in (("every step", linear), ("at rest (speed register 0)", linear & (counts == 0)),
                    ("moving (over 0.2 rad/s)", linear & (np.abs(speed) > .2))):
        A = np.column_stack([error[w], -speed[w]])
        (p, dterm), *_ = np.linalg.lstsq(A, duty[w], rcond=None)
        rest = duty[w] - A @ [p, dterm]
        fits[name] = p, dterm
        print(f"   {name:28s} n {w.sum():6d}   P {p:5.2f} duty/rad   "
              + (f"D {dterm:.4f} duty per rad/s   " if np.any(speed[w]) else " " * 28)
              + f"explains {100 * (1 - rest.var() / duty[w].var()):.0f} % of the duty")
    per_servo = []
    for one in np.unique(sid):
        w = linear & (sid == one) & (counts == 0) & (np.abs(error) > .003)
        if w.sum() >= 30:
            per_servo.append(np.linalg.lstsq(error[w, None], duty[w], rcond=None)[0][0])
    per_servo = np.array(per_servo)
    print(f"   per servo at rest: P {np.median(per_servo):.2f} (median of {len(per_servo)} servos, "
          f"{np.percentile(per_servo, 10):.2f} to {np.percentile(per_servo, 90):.2f} for the middle 80 %)")
    like = robot_like()
    model_p = like["servo_kp"] * ERROR_GAIN * HD1910_M6["error_gain_ratio"]
    measured_p = fits["at rest (speed register 0)"][0]
    print(f"   the fitted simulator (robot_like): P {model_p:.2f} duty/rad, D {like['servo_kd']:.3f} duty per rad/s")

    print("\n3. The motor that goes with the measured gain (estimate)")
    fitted_stiffness = model_p * HD1910_M6["kt"] / HD1910_M6["R"]  # N m per rad and volt: what the tracking fit pinned
    kt_per_ohm = fitted_stiffness / measured_p
    print("   The tracking fit of 2026-12-02 pinned torque per radian of error (robot_like's servo_kp on the HLS1910")
    print(f"   constants: {fitted_stiffness * 7.4:.2f} N m/rad at 7.4 V). With the gain measured here that takes a motor of")
    print(f"   {kt_per_ohm:.3f} N m per volt of duty, {kt_per_ohm * 7.4 * MAX_PWM:.2f} N m of stall at 7.4 V. Against it:")
    for name, value in (("HLS1910 identification (mico/servo.py, the fitted model)", HD1910_M6["kt"] / HD1910_M6["R"]),
                        ("HD-1910 datasheet, torque and speed (mico/servo.py, DATASHEET_*)", DATASHEET_KT / DATASHEET_R),
                        ("Feetech's own BAM fit of the HD-1910 (1.37 N m at 7.4 V)", 1.37 / (7.4 * MAX_PWM))):
        print(f"      {name:66s} {value:.3f} N m/V  ({100 * (value / kt_per_ohm - 1):+.0f} %)")
    blend = (kt_per_ohm - HD1910_M6["kt"] / HD1910_M6["R"]) / (DATASHEET_KT / DATASHEET_R - HD1910_M6["kt"] / HD1910_M6["R"])
    print(f"   On mico/plant.py's motor scale (0: HLS1910 fit, 1: datasheet) that is {blend:.2f}.")

    print("\n4. Voltage reading (0.1 V steps), bench supply set to 7.4 V")
    ohm = 7.4 * MAX_PWM / DATASHEET_STALL_A  # estimate: the datasheet's stall current as the winding's resistance
    motor = (volt * np.abs(duty) - DATASHEET_KT * speed * np.sign(duty)) / ohm
    own = np.maximum(0., motor * np.abs(duty))  # A this servo takes from the rail (estimate)
    idle = own < .02
    rest = {one: volt[idle & (sid == one)].mean() for one in np.unique(sid)}
    values = np.array(list(rest.values()))
    print(f"   idle, per servo: {values.min():.2f} to {values.max():.2f} V (mean {values.mean():.2f}); legs "
          f"{np.mean([v for k, v in rest.items() if k < 30]):.2f}, arms {np.mean([v for k, v in rest.items() if 30 <= k < 50]):.2f}, "
          f"neck {np.mean([v for k, v in rest.items() if k >= 50]):.2f}")
    drop = np.array([rest[one] for one in sid]) - volt
    for lo, hi in ((.02, .1), (.1, .3), (.3, .6), (.6, 3.)):
        w = (own >= lo) & (own < hi)
        if w.sum():
            print(f"   own current {lo:.2f}-{hi:.2f} A (estimate): n {w.sum():5d}, reading {drop[w].mean():.2f} V under its idle "
                  f"value (lowest {volt[w].min():.1f} V)")
    w = own > .05
    slope_ohm = np.linalg.lstsq(own[w, None], drop[w], rcond=None)[0][0]
    stall = own > 1.5
    print(f"   one line through the {w.sum()} loaded steps: {slope_ohm:.2f} ohm between the rail and a servo, for its own current")
    if stall.any():
        print(f"   at stall ({stall.sum()} steps, {own[stall].mean():.2f} A): {drop[stall].mean():.2f} V down, "
              f"{drop[stall].mean() / own[stall].mean():.2f} ohm")
    print(f"   lowest reading in any recording: {volt.min():.1f} V")

    print("\n5. Current register (not used for anything: its scale and sign are not established)")
    loaded = (counts == 0) & (np.abs(duty) > .05)
    per_volt = (np.abs(current[loaded]) - IDLE_COUNTS) / (np.abs(duty[loaded]) * volt[loaded])
    agree = np.mean(np.sign(current[loaded]) == np.sign(duty[loaded]))
    print(f"   at rest under load (n {loaded.sum()}): {np.median(per_volt):.0f} counts per volt of duty (median), "
          f"{np.percentile(per_volt, 10):.0f} to {np.percentile(per_volt, 90):.0f} for the middle 80 %; its sign follows the duty's "
          f"in {100 * agree:.0f} % of them")
    by_servo = {int(one): float(np.median(per_volt[sid[loaded] == one])) for one in np.unique(sid[loaded])
                if (sid[loaded] == one).sum() >= 20}
    print("   per servo: " + ", ".join(f"{k}: {v:.0f}" for k, v in by_servo.items()))
    full = (np.abs(duty) >= .97) & (counts == 0)
    if full.any():
        print(f"   at full duty, stalled (n {full.sum()}): {np.median(np.abs(current[full])):.0f} counts at {volt[full].mean():.2f} V; "
              f"with the datasheet's stall current that would be {1000 * DATASHEET_STALL_A * volt[full].mean() / 7.4 / np.median(np.abs(current[full])):.1f} mA "
              "per count (estimate), not the 6.5 mA of Feetech's register table")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "out_bus_tests/2026-12-02")
