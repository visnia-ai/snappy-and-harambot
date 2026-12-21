"""Voltage diagnostics, motor current estimates and recovery after a Pi restart."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import power  # noqa: E402
from power import RailMonitor, sagged, servo_current  # noqa: E402


def test_rail_medians_retain_independent_limb_timestamps():
    rail = RailMonitor()
    rail.add(1.0,7.2,"LM")
    rail.add(1.1,6.3,"RF",lowest=5.1,complete=False)
    rail.add(1.2,7.1,"LM",complete=True)
    assert rail.limb_snapshot(1.3) == {
        "LM": {"median_v":7.1, "min_v":7.1, "age_s":.1, "complete":True},
        "RF": {"median_v":6.3, "min_v":5.1, "age_s":.2, "complete":False},
    }
    assert rail.dips == 1
    assert rail.v_min == 6.3


def test_limb_notices_include_distinct_branches_and_median_deterioration():
    rail = RailMonitor()
    assert rail.add(1.0, 7.1, "LM", 6.5, True)["limb"] == "LM"
    assert rail.add(1.02, 7.1, "RF", 6.5, True)["limb"] == "RF"
    assert rail.add(1.04, 7.2, "LM", 6.4, True) is None
    assert rail.add(1.06, 6.3, "LM", 6.2, True)["median_v"] == 6.3
    rail.add(1.08, 7.2, "LM", 7.1, True)
    assert rail.add(1.10, 6.3, "LM", 6.2, True) is None
    rail.add(2.07, 7.2, "LM", 7.1, True)
    assert rail.add(2.09, 6.3, "LM", 6.2, True)["sampled_at_s"] == 2.09


def test_disarmed_power_log_keeps_a_periodic_baseline(tmp_path):
    log_path = tmp_path / "power.txt"
    recorder = power.PowerLog(
        log_path, lambda: {"mode": "off", "v_min_1s": 7.1, "rail_age_s": 0.1},
        every_s=0.005, idle_every_s=0.04,
    )
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if log_path.exists() and len(log_path.read_text().splitlines()) >= 3:
                break
            time.sleep(0.005)
    finally:
        recorder.close()
    startup, *baselines = [json.loads(row) for row in log_path.read_text().splitlines()]
    assert startup["events"][0]["event"] == "logger_started"
    assert len(baselines) >= 2
    for row in baselines:
        assert row["mode"] == "off" and row["v_min_1s"] == 7.1 and row["events"] == []
        assert row["uptime_s"] - startup["uptime_s"] >= 0.038
        startup = row


def test_power_log_keeps_events_when_the_control_snapshot_fails(tmp_path):
    path = tmp_path / "power.txt"
    path.write_text('{"old_row_was_interrupted"')

    def failed_sample():
        raise RuntimeError("could not read live state")

    recorder = power.PowerLog(path, failed_sample)
    recorder.mark("servo_feedback_lost", reason="missing joint")
    recorder.close()

    partial, *lines = path.read_text().splitlines()
    assert partial == '{"old_row_was_interrupted"'
    rows = [json.loads(line) for line in lines]
    assert all(row["sample_error"] == "RuntimeError" and "unix_ns" in row for row in rows)
    assert [event["event"] for row in rows for event in row["events"]] == ["logger_started", "servo_feedback_lost"]


def test_power_log_retries_the_same_event_after_fsync_fails(tmp_path, monkeypatch):
    path = tmp_path / "power.txt"
    original = power.os.fsync
    retries = []

    def fsync(fd):
        if not retries:
            retries.append(True)
            raise OSError("temporary storage error")
        return original(fd)

    monkeypatch.setattr(power.os, "fsync", fsync)
    recorder = power.PowerLog(path, lambda: {"mode": "off"}, every_s=.005)
    try:
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline:
            if path.exists() and '"prior_write_failures": 1' in path.read_text():
                break
            time.sleep(.005)
    finally:
        recorder.close()

    before, after = [json.loads(line) for line in path.read_text().splitlines()]
    assert before["events"] == after["events"]
    assert after["prior_write_failures"] == 1
    assert before["logger_started_ns"] == after["logger_started_ns"]


def test_power_log_retries_first_directory_sync(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "power.txt"
    original = power.sync_directory
    attempts = []

    def flaky_sync(directory):
        attempts.append(directory)
        if len(attempts) == 1:
            raise OSError("temporary directory sync error")
        original(directory)

    monkeypatch.setattr(power, "sync_directory", flaky_sync)
    recorder = power.PowerLog(path, lambda: {"mode": "off"}, every_s=.005)
    try:
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline and not recorder._directory_synced:
            time.sleep(.005)
    finally:
        recorder.close()
    first, retry = [json.loads(line) for line in path.read_text().splitlines()]
    assert first["events"] == retry["events"]
    assert attempts == [path.parent, path.parent, tmp_path]
    assert recorder._directory_synced and retry["prior_write_failures"] == 1


def test_torque_release_is_recorded_after_the_controller_is_off(tmp_path):
    import json

    _,_,ctl = fast()
    ctl.log_dir = tmp_path
    ctl.start()
    try:
        assert ctl.torque_on() == "22 servos on"
        assert ctl.stop("test release") == "torque off"
    finally:
        ctl.close()
    rows = [json.loads(row) for row in (tmp_path/"power.txt").read_text().splitlines()]
    events = [event for row in rows for event in row["events"] if event.get("reason")=="test release"]
    assert [event["event"] for event in events] == ["torque_off_requested","torque_off_result"]
    assert events[0]["prior_mode"] == "hold"
    assert events[1]["unknown_ids"] == []
    assert events[0]["at_s"] <= events[1]["at_s"]
from controller import Safety  # noqa: E402
from test_runtime import ROBOT, hd, rig  # noqa: E402

DT = 0.02


def fast(**kw):
    return rig(safety=Safety(stagger_s=0, write_gap_s=0, **kw))


def test_state_and_pi_log_expose_same_limb_sample():
    _, servos, ctl = fast()
    servos.read_state()
    ctl._read_effort(time.monotonic())
    state = ctl.snapshot()["power"]["limb_voltage"]
    ctl.st.frames = 37
    ctl.frame_t0 = time.monotonic() - .25
    ctl.frame_running = True
    sample = ctl._power_sample()
    assert sample["frames"] == 37
    assert sample["frame_start_age_s"] >= .25
    assert sample["frame_running"] is True
    recorded = sample["limb_voltage"]
    assert state.keys() == recorded.keys() and len(state) == 1
    branch, = state.keys()
    assert state[branch]["complete"] is True
    for key in ("median_v", "min_v", "complete"):
        assert state[branch][key] == recorded[branch][key]


def test_power_log_keeps_low_branches_even_if_next_sample_recovers(tmp_path):
    _, _, ctl = fast()
    path = tmp_path / "power.txt"
    ctl.power_log = power.PowerLog(path, ctl._power_sample)
    now = time.monotonic()
    try:
        ctl._watch_rail(now, 6.2, "LF", 6.0, True)
        ctl._watch_rail(now + .02, 6.1, "LM", 5.9, True)
        ctl._watch_rail(now + .04, 7.1, "LF", 7., True)
        ctl._watch_rail(now + .06, 7.1, "LM", 7., True)
    finally:
        ctl.power_log.close()
    events = [event for row in map(json.loads, path.read_text().splitlines()) for event in row["events"]
              if event["event"] == "limb_voltage_low"]
    assert [(row["limb"], row["min_v"]) for row in events] == [("LF", 6.), ("LM", 5.9)]
    assert ctl.st.mode == "off"


def test_power_log_keeps_the_first_low_servo_even_if_voltage_recovers(tmp_path):
    _, _, ctl = fast()
    path = tmp_path / "power.txt"
    ctl.power_log = power.PowerLog(path, ctl._power_sample)
    try:
        data = {"volt": 5.2, "status": 1, "temp": 25., "load": 0, "current_mA": 0., "speed_raw": 0}
        assert ctl._health(0, data) is None
        assert ctl._health(0, data) is None
        assert ctl._health(0, {**data, "volt": 7.1, "status": 0}) is None
    finally:
        ctl.power_log.close()

    events = [event for row in map(json.loads, path.read_text().splitlines()) for event in row["events"]
              if event["event"] == "servo_voltage_low"]
    low, = events
    assert (low["joint"], low["volts"], low["status"]) == (ctl.joints[0], 5.2, 1)


def supply(port, volts):
    for s in port.servos.values():
        s.set(hd.VOLT, round(volts * 10))


def test_low_voltage_saves_motion_frame_and_bounded_followup(tmp_path):
    port, _, ctl = fast()
    ctl.log_dir = tmp_path
    assert ctl.torque_on() == "22 servos on"
    t = time.monotonic()
    ctl._step(t)
    ctl._record(t)
    assert not list(tmp_path.iterdir())

    supply(port, 6.2)
    ctl._read_effort(time.monotonic())
    ctl._record(t + .02)
    ctl._log_writer.join()
    first, = tmp_path.glob("run_*.npz")
    with np.load(first) as trace:
        assert json.loads(trace["clock"].item())["reason"] == "low_voltage"
        assert len(trace["frames"]) == 2
        indices = [i for i, key in enumerate(trace["columns"]) if key.startswith("volt_")]
        assert np.nanmin(trace["frames"][-1, indices]) == pytest.approx(6.2)

    supply(port, 7.1)
    ctl._read_effort(time.monotonic())
    ctl._record(t + .4)
    assert len(list(tmp_path.glob("run_*.npz"))) == 1
    ctl._record(t + 1.03)
    ctl._log_writer.join()
    assert len(list(tmp_path.glob("run_*.npz"))) == 2
    ctl._record(t + 3.03)
    assert len(list(tmp_path.glob("run_*.npz"))) == 2
    assert ctl.st.mode == "hold" and on(port)


def frames(ctl, n, t):
    for k in range(n):
        ctl._step(t + k * DT)
        ctl.frame_t0 = None
        ctl._read_effort_at(t + k * DT)
        ctl.st.frames += 1
    return t + n * DT


@pytest.fixture
def ctl_rig(monkeypatch):
    """A holding controller whose effort read runs every simulated frame, at the simulated time."""
    port, s, ctl = fast()
    assert ctl.torque_on() == "22 servos on"

    def at(t):
        idx = ctl.groups[ctl.effort_k % len(ctl.groups)]
        ctl.effort_k += 1
        got = s.read_effort(idx)
        for i in idx:
            ctl._hazard(t, i, got[i], ctl._health(i, got[i]))
        ctl._watch_rail(t, float(np.median([d["volt"] for d in got.values()])))
    ctl._read_effort_at = at
    return port, s, ctl


def limits(port):
    return {f.get(hd.TORQUE_LIMIT) for f in port.servos.values()}


def on(port):
    return all(f.get(hd.TORQUE) for f in port.servos.values())


# ---- the model
def test_constants_are_the_simulators():
    sys.path.insert(0, str(HERE.parents[3] / "gym"))
    bam = pytest.importorskip("robogym.bam")
    p, fw = bam.PARAMS["hd1910/m5-bench"], bam.FIRMWARE["hd1910"]
    assert (power.KT, power.R_MOTOR) == (p["kt"], p["R"])
    assert power.DUTY_PER_RAD == pytest.approx(fw["kp_fw"] * fw["error_gain"]) and power.MAX_PWM == fw["max_pwm"]


def test_a_stalled_servo_draws_with_the_square_of_its_limit():
    full, half = (float(servo_current(1.0, 0.0, 7.4, x)) for x in (1.0, 0.5))
    assert full == pytest.approx(7.4 * 0.97 ** 2 / power.R_MOTOR) and half / full == pytest.approx((0.5 / 0.97) ** 2)
    assert servo_current(0.1, 9.0, 7.4) == 0              # driven faster than it is powered: counted as nothing


def test_sagged_rail_solves_ohms_law():
    lead = np.full((1, 22), 0.05)
    v, a = sagged(7.6, 0.2, lead, np.zeros((1, 22)))
    assert v[0] == pytest.approx(7.6 - 0.2 * a[0], abs=0.02) and 6 < v[0] < 7.6


def test_monitor_counts_distinct_dips_and_records_minimum():
    g = RailMonitor()
    for i in range(100):
        g.add(i*DT, 5.5)
    assert g.dips == 1 and g.low_for(99*DT) == pytest.approx(99*DT)
    g.add(2., 7.1)
    assert g.low_for(2.) == 0.
    g.add(3., 6.4)
    assert g.v_min == 5.5 and g.dips == 2 and g.recent[-1] == (3., 6.4)


def test_linux_boot_id_is_optional(tmp_path):
    p = tmp_path/"id"
    assert power.boot_id(p) is None
    p.write_text("abc\n")
    assert power.boot_id(p)=="abc"


def test_a_dip_in_a_move_never_lets_go(ctl_rig):
    port, _, ctl = ctl_rig
    ctl.pose("home", 2.0)
    ctl.set_torque_limit(1000)
    supply(port, 6.3)
    frames(ctl, 40, time.monotonic())
    assert ctl.st.mode == "blend" and on(port) and limits(port) == {1000} and ctl.counts["rail_dips"] == 1


@pytest.mark.parametrize("volts", [6.3, 5.9, 5.4])
def test_voltage_only_dip_cannot_cut_drive_or_interrupt(ctl_rig, volts):
    port, _, ctl = ctl_rig
    ctl.st.target = ctl.neutrals["down"].copy()  # request a plain blend, not a 1.8 s posture bridge
    ctl.pose("home", 9.0)
    ctl.set_torque_limit(1000)
    supply(port, volts)
    for servo in port.servos.values():
        servo.set(hd.STATUS,1)
    t = frames(ctl, 310, time.monotonic())
    assert ctl.st.mode == "blend" and on(port) and limits(port)=={1000}
    assert not ctl.lowering and not ctl.fault and not ctl.hazards
    assert ctl.counts["rail_dips"]==1 and not ctl.counts["rail_cuts"]
    assert ctl.rail.v_min == volts
    assert ctl.snapshot()["power"]["voltage_action"]=="log_only"
    supply(port, 7.2)
    frames(ctl, 2, t)
    assert ctl.st.mode == "blend" and limits(port)=={1000}


def test_arm_with_voltage_only_status_and_low_sample():
    port,_,ctl=fast()
    supply(port,5.9)
    for servo in port.servos.values():
        servo.set(hd.STATUS,1)
    assert ctl.torque_on()=="22 servos on" and on(port)
    assert any("voltage 5.9" in msg for msg in ctl.st.events)


def test_stop_lets_go_at_once_even_while_lowering(ctl_rig):
    port, _, ctl = ctl_rig
    assert "lowering" in ctl.lower("test")
    assert ctl.set_torque_limit(1000) == "torque change inhibited" and "lowering" in ctl.pose("home")
    ctl.stop("stop button")
    assert ctl.st.mode == "off" and not on(port) and ctl.lowering is None


def test_voltage_notice_in_hold_still_accepts_new_motion(ctl_rig):
    port, _, ctl = ctl_rig
    supply(port, 6.5)
    ctl._read_effort_at(time.monotonic() - 10)
    ctl._read_effort_at(time.monotonic())
    assert ctl.pose("home")=="to home" and ctl.st.mode == "blend" and on(port)


def test_servos_left_on_by_a_restarted_pi_are_found_and_lowered():
    port, _, ctl = fast(lower_s=0.2)
    for f in port.servos.values():
        f.set(hd.TORQUE, 1)
    ctl.find_left_on()
    assert len(ctl.left_on) == 22 and "before this start" in ctl.st.note
    assert "Lower first" in ctl.torque_on() and on(port)          # arming does not drop them
    ctl.lower()
    assert not any(f.get(hd.TORQUE) for f in port.servos.values()) and not ctl.left_on
    assert ctl.torque_on() == "22 servos on"


def test_the_log_and_the_black_box_carry_the_supply(tmp_path, monkeypatch):
    port, _, ctl = fast()
    ctl.log_dir = tmp_path
    ctl.start()
    try:
        assert ctl.torque_on() == "22 servos on"
        supply(port, 6.4)
        time.sleep(0.4)
        assert ctl.st.mode == "hold", ctl.st.events
        snap = ctl.snapshot()["power"]
        assert snap["rail_v"] == 6.4 and snap["dips"] == 1 and snap["amps_est"] > 0 and snap["torque_cap"] == 1000
        json.dumps(snap)
    finally:
        ctl.close()
    lines = [json.loads(x) for x in (tmp_path / "power.txt").read_text().splitlines()]
    assert lines and "boot_id" in lines[-1] and lines[-1]["v"] == 6.4                        # written on the dip, not a second later
    d = np.load(next(tmp_path.glob("run_*.npz")))
    cols = list(d["columns"])
    assert d["frames"].shape[1] == len(cols) and np.nanmin(d["frames"][:, cols.index("rail_v")]) == pytest.approx(6.4)
    assert np.nanmax(d["frames"][:, cols.index("torque_cap")]) == 1000


@pytest.mark.parametrize("ohm", [0.2, 0.0])
def test_the_supplys_resistance_is_read_back_from_a_log(ohm):
    """Readings in 0.1 V steps, one limb a frame: 0.2 ohm is found, and a rail that does not move claims nothing."""
    import analyse_logs
    rng = np.random.default_rng(0)
    n, joints = 600, ROBOT["joints"]
    amps = 1.0 + 1.5 * np.abs(np.sin(np.arange(n) / 40)) + rng.normal(0, 0.1, n)
    cols = ["t", "mode", *[f"volt_{j}" for j in joints], "amps_est", "torque_cap"]
    F = np.full((n, len(cols)), np.nan)
    F[:, 0], F[:, 1], F[:, -2], F[:, -1] = np.arange(n) * DT, 2, amps, 1000
    for k in range(n):
        at = 2 + 4 * (k % 5)
        F[k, at:at + 4] = np.round(8.0 - ohm * amps[k] + rng.normal(0, 0.05, 4), 1)
    text = "\n".join(analyse_logs.supply(F, cols, ["off", "starting", "hold"]))
    if ohm:
        assert float(text.split("behind ")[1].split()[0]) == pytest.approx(ohm, abs=0.03)
        assert "flat get-up 5.9 V" in text or "flat get-up 5.8 V" in text or "flat get-up 6.0 V" in text
    else:
        assert "no clear drop" in text


def test_the_pis_own_undervoltage_flag_is_read_and_remembered(tmp_path):
    """The kernel's alarm, as on the robot's Pi (2026-12-15): the path first written here did not exist there, and the
    flag would have stayed empty without a word."""
    from power import pi_power, undervolt_alarm
    for k, name in enumerate(("cpu_thermal", "rpi_volt")):
        (tmp_path / f"hwmon{k}").mkdir()
        (tmp_path / f"hwmon{k}/name").write_text(name + "\n")
    (tmp_path / "hwmon1/in0_lcrit_alarm").write_text("0\n")
    alarm = undervolt_alarm(tmp_path)
    assert pi_power(alarm) == {"pi_undervolt_now": False, "pi_undervolt_seen": False}
    alarm.write_text("1\n")
    flags = pi_power(alarm)
    assert flags == {"pi_undervolt_now": True, "pi_undervolt_seen": True}
    alarm.write_text("0\n")
    assert pi_power(alarm, flags["pi_undervolt_seen"]) == {"pi_undervolt_now": False, "pi_undervolt_seen": True}
    assert pi_power(undervolt_alarm(tmp_path / "none")) == {}


def test_diag_tells_a_running_server_from_a_shell_that_names_it(tmp_path):
    import diag
    (tmp_path / "10").mkdir()
    (tmp_path / "10/cmdline").write_bytes(b"bash\0-c\0pkill -f [b]in/python server.py; python diag.py\0")
    assert not diag.server_running(tmp_path)
    (tmp_path / "11").mkdir()
    (tmp_path / "11/cmdline").write_bytes(b"/home/denis/snappy/bin/python\0server.py\0--motion-limit\x0060\0")
    assert diag.server_running(tmp_path)
