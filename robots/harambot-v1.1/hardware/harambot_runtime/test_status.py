"""The start-up check refuses a servo that reports a fault (register 65); in the loop the fault is printed once."""
from types import SimpleNamespace

from harambot_runtime.robot import Robot, VoltageGuard


class FakeServos:
    def __init__(self, replies):
        self.replies = replies

    def read_reg(self, sid, reg, n, tries=3):
        assert (reg, n) == (62, 4)
        return self.replies.get(sid)


def robot(replies):
    return SimpleNamespace(servos=FakeServos(replies), fault_seen=set())


def test_clean_servo_passes():
    assert Robot.check_status(robot({24: bytes([74, 30, 0, 0])}), 24, required=True) is None


def test_fault_status_refuses_the_start():
    why = Robot.check_status(robot({24: bytes([81, 30, 0, 0x08])}), 24, required=True)
    assert why and "24" in why and "0x08" in why


def test_fault_status_in_the_loop_is_printed_once(capsys):
    r = robot({24: bytes([81, 30, 0, 0x08])})
    assert Robot.check_status(r, 24) is None and Robot.check_status(r, 24) is None
    assert capsys.readouterr().out.count("servo 24 reports fault status 0x08") == 1


def test_low_voltage_and_silence_still_stop():
    assert "supply" in Robot.check_status(robot({24: bytes([60, 30, 0, 0])}), 24)
    assert "did not answer" in Robot.check_status(robot({}), 24, required=True)
    assert Robot.check_status(robot({}), 24) is None


def test_startup_has_no_voltage_grace_period():
    r = robot({24: bytes([58, 30, 0, 0])})
    assert Robot.check_status(r, 24, required=True, voltage_guard=VoltageGuard()) == "servo 24 supply 5.8 V < 6.6 V"


def test_high_temperature_still_stops_during_a_brief_dip():
    r = robot({24: bytes([58, 75, 0, 0])})
    assert Robot.check_status(r, 24, voltage_guard=VoltageGuard()) == "servo 24 at 75 C > 70 C"
