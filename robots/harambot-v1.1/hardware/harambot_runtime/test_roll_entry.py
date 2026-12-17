"""Forward roll correction tests with synthetic and recorded IMU samples."""
import math

import numpy as np
import pytest

from harambot_runtime.controller import ForwardRoll


def gravity(angle):
    pitch = math.radians(angle)
    return np.array([0., -math.sin(pitch), -math.cos(pitch)])


@pytest.mark.parametrize('pitch, rate', [(32.2, 3.9), (36.6, 4.3)])
def test_bend_fades_in_real_time_even_during_an_extra_reference_hold(pitch, rate):
    roll = ForwardRoll()
    base = np.zeros(19)
    hi = np.full(19, 2.)
    for k in range(14):
        assert roll.hold(.58 + max(0, k - 2) * .02, .02,
                         gravity(pitch if k < 2 else 44), (rate, 0., 0.)) == (k < 2)
        out = roll.arm_targets(base, -hi, hi)
        assert not base.any()
        assert np.all(out[:11] == 0) and np.all(out[16:] == 0)
        np.testing.assert_allclose(out[10:13], -out[13:16])
        assert 0. <= out[12] <= roll.ELBOW
        if k == 3:
            assert out[12] > .9 * roll.ELBOW
        if k >= 9:
            assert out is base


@pytest.mark.parametrize('pitch, rate', [(25., 4.), (38., 4.), (31.5, 4.87), (37., 6.), (37., -3.), (32., 0.)])
def test_no_extra_bend_when_not_a_slow_entry(pitch, rate):
    roll = ForwardRoll()
    roll.hold(.58, .02, gravity(pitch), (rate, 0., 0.))
    base = np.zeros(19)
    assert roll.arm_targets(base, None, None) is base


def test_joint_bounds_and_stall_take_priority():
    roll = ForwardRoll()
    base = np.zeros(19)
    hi = np.full(19, .01)
    for k in range(4):
        assert roll.hold(.58, .02, gravity(33), (4., 0., 0.))
        assert np.all(np.abs(roll.arm_targets(base, -hi, hi)) <= hi)
    assert not roll.hold(.58, .02, gravity(33), (4., 0., 0.))
    assert roll.stalled and roll.arm_targets(base, -hi, hi) is base


def test_delayed_load_limit_requires_assistance_and_preserves_a_tighter_limit():
    from harambot_runtime.current_limit import CurrentLimit

    roll = ForwardRoll()
    normal, tighter = CurrentLimit(12.), CurrentLimit(4.)
    assert roll.limit(normal, False) == (normal, False)
    assert roll.hold(.58, .02, gravity(36), (4.3, 0., 0.))
    for k in range(1, 24):
        assert roll.limit(normal, False) == (normal, False)
        roll.hold(.58 + (k - 1) * .02, .02, gravity(min(155, 40 + k * 7)), (4., 0., 0.))
    limit, enabled = roll.limit(normal, False)
    assert enabled and limit.amps == 7.
    assert roll.limit(tighter, True) == (tighter, True)
    assert ForwardRoll().limit(normal, False) == (normal, False)


def test_late_increase_in_rate_cannot_start_a_second_bend():
    roll = ForwardRoll()
    assert roll.hold(.58, .02, gravity(34), (6., 0., 0.))
    assert roll.hold(.58, .02, gravity(36), (4., 0., 0.))
    assert roll.bend_time is None


@pytest.mark.parametrize('cleared', [True, False])
def test_assisted_roll_must_continue_beyond_the_hands(cleared):
    roll = ForwardRoll()
    assert roll.hold(.58, .02, gravity(35), (4., 0., 0.))
    for k in range(1, 53):
        angle = 145 if cleared and k == 46 else min(131, 43 + 8 * k)
        roll.hold(.58 + (k - 1) * .02, .02, gravity(angle), (0., 0., 0.))
        assert roll.stalled == (not cleared and k >= 50)
