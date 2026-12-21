"""Simulated servo tests for the one-step climb posture exception."""
import time

import numpy as np
import pytest

from test_runtime import rig
from controller import OneStepClimb


@pytest.mark.parametrize("name", ["getup", "sitdown", "stair reach", "climb one"])
def test_name_cannot_exempt_a_posture(name):
    _, _, ctl = rig()
    ctl.torque_on()
    now = ctl.last_msg = time.monotonic()
    ctl.plan = (lambda t: np.zeros(22), 5, now, name)
    ctl.st.mode = "plan"
    ctl.imu.tilt = [6, 0, 7.75]
    ctl._step(now)
    assert ctl.st.mode == "hold"
    assert "tipped past 35" in ctl.st.note


def test_climb_crosses_posture_limit_and_finishes_in_hold():
    _, _, ctl = rig()
    ctl.torque_on()
    now = ctl.last_msg = time.monotonic()
    ctl.plan = (OneStepClimb(lambda t: np.zeros(22)), .15, now, "climb one")
    ctl.st.mode = "plan"
    for i, pitch in enumerate([0, 34, 36, 55, 67, 55, 36, 20, 0]):
        theta = np.deg2rad(pitch)
        ctl.imu.tilt = 9.81 * np.array([np.sin(theta), 0, np.cos(theta)])
        ctl._step(now + i * .02)
        assert ctl.st.mode == ("plan" if i < 8 else "hold"), ctl.st.note
    assert ctl.st.note == "climb one done"
