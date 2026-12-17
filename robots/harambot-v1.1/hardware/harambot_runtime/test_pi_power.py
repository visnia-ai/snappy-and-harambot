"""Power preflight with fake firmware, kernel alarm and boot journal. No hardware."""
import json
import subprocess
from types import SimpleNamespace

import pytest

import pose_setup_pi as pose


@pytest.fixture
def pi(tmp_path, monkeypatch):
    boot = "01234567-89ab-cdef-0123-456789abcdef"
    boot_file = tmp_path / "boot"
    boot_file.write_text(boot + "\n")
    hw = tmp_path / "hwmon3"
    hw.mkdir()
    (hw / "name").write_text("rpi_volt\n")
    alarm = hw / "in0_lcrit_alarm"
    alarm.write_text("0\n")
    rig = SimpleNamespace(boot=boot, flags=0x50000, alarm=alarm, calls=0, samples=0,
                          event={"_BOOT_ID": boot.replace("-", ""), "__MONOTONIC_TIMESTAMP": "19200112",
                                 "MESSAGE": "hwmon hwmon3: Voltage normalised"})

    def status():
        rig.samples += 1
        return {"power_flags": rig.flags}

    def journal(cmd, timeout):
        assert cmd[:3] == ["journalctl", "-k", "-b"] and cmd[-2:] == ["-n", "1"]
        rig.calls += 1
        return json.dumps(rig.event).encode()

    monkeypatch.setattr(pose, "BOOT", boot_file)
    monkeypatch.setattr(pose, "HWMON", tmp_path)
    monkeypatch.setattr(pose, "pi_status", status)
    monkeypatch.setattr(pose, "time", SimpleNamespace(monotonic=lambda: 600., sleep=lambda seconds: None))
    monkeypatch.setattr(pose, "subprocess", SimpleNamespace(
        check_output=journal, SubprocessError=subprocess.SubprocessError))
    return rig


def test_clean_start_does_not_depend_on_journal_and_new_history_stops(pi):
    pi.flags = 0
    with pose._power_session(pi.boot):
        pose.health(pi.boot)
        pi.flags = 0x50000
        with pytest.raises(RuntimeError, match="changed"):
            pose.health(pi.boot)
    assert pi.calls == 0


@pytest.mark.parametrize("flags", [0x10000, 0x50000])
def test_recovered_history_needs_three_clear_samples_per_connection(pi, flags):
    pi.flags = flags
    for session in (1, 2):
        before = pi.samples
        with pose._power_session(pi.boot):
            assert pi.samples == before + 3
            pose.health(pi.boot)
            pose.health(pi.boot)
            assert pi.calls == session
        assert pose._session_power is None


@pytest.mark.parametrize("flags", [None, False, -1, 1, 2, 4, 8, 0x50005, 0x50004, 0x40000, 0x20000, 0x80000, 0x150000])
def test_live_unrelated_or_unreadable_flags_never_arm(pi, flags):
    pi.flags = flags
    with pytest.raises(RuntimeError):
        with pose._power_session(pi.boot):
            pytest.fail("Power failure accepted")
    assert pi.calls == 0


@pytest.mark.parametrize("update", [
    {"MESSAGE": "hwmon hwmon3: Undervoltage detected!"}, {"_BOOT_ID": "different"},
    {"__MONOTONIC_TIMESTAMP": "597000000"}, {"__MONOTONIC_TIMESTAMP": "700000000"},
    {"__MONOTONIC_TIMESTAMP": None}, {"MESSAGE": None},
])
def test_recovery_must_be_confirmed_and_old_enough(pi, update):
    pi.event.update(update)
    with pytest.raises(RuntimeError, match="recovery"):
        pose.health(pi.boot)


def test_timeout_reading_journal_blocks(pi, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("journalctl", 1.)
    monkeypatch.setattr(pose.subprocess, "check_output", timeout)
    with pytest.raises(RuntimeError, match="recovery"):
        pose.health(pi.boot)


def test_boot_change_or_recurring_low_voltage_during_startup_blocks(pi, monkeypatch):
    monkeypatch.setattr(pose.time, "sleep", lambda _: pose.BOOT.write_text("another boot"))
    with pytest.raises(RuntimeError, match="restarted"):
        pose.health(pi.boot)
    pose.BOOT.write_text(pi.boot)
    monkeypatch.setattr(pose.time, "sleep", lambda _: setattr(pi, "flags", 0x50005))
    with pytest.raises(RuntimeError, match="undervoltage"):
        pose.health(pi.boot)


def test_alarm_still_checked_if_firmware_history_is_unchanged(pi):
    with pytest.raises(RuntimeError, match="alarm"):
        with pose._power_session(pi.boot):
            pi.alarm.write_text("1")
            pose.health(pi.boot)
    assert pose._session_power is None
    pi.alarm.write_text("0")
    pi.alarm.with_name("name").write_text("unrelated device")
    with pytest.raises(RuntimeError, match="alarm"):
        pose.health(pi.boot)
