"""Forward roll checks without opening devices."""
import math

import pytest

from harambot_runtime.controller import ForwardRoll


def gravity(angle):
    pitch = math.radians(angle)
    return 0., -math.sin(pitch), -math.cos(pitch)


def test_roll_stops_on_the_measured_reversal_before_the_arm_sweep():
    roll = ForwardRoll()
    # 14:33:45. One 20 ms pause at the 580 ms reference frame.
    assert roll.hold(.58, .02, gravity(36.6))
    assert not roll.hold(.58, .02, gravity(43.6))
    for k, angle in enumerate([102.4, 108.4, 111.8, 112.9, 114., 112.8, 111.5, 110.7, 109., 104.9]):
        roll.hold(.70 + k * .02, .02, gravity(angle))
        assert roll.stalled == (k == 9)


@pytest.mark.parametrize("trajectory", [
    [98., 88., 99., 110., 130.],  # no established forward rotation over the hands
    [102., 114., 106., 113., 130.],  # slight dip, then over
    [103., 121., 111., 128., 145.],  # reached the far side of the check
    [103., 132., 165., 179., 196.],  # wraparound
])
def test_roll_allows_transient_pitch_dips_and_completed_turns(trajectory):
    roll = ForwardRoll()
    for k, angle in enumerate(trajectory):
        roll.hold(.72 + k * .02, .02, gravity(angle))
        assert not roll.stalled
