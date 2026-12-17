"""Forward roll phase, rollback and extension checks. No devices."""
import math

import numpy as np
import pytest

from harambot_runtime.controller import ForwardRoll
from harambot_runtime.current_limit import CurrentLimit


def gravity(angle):
    pitch = math.radians(angle)
    return np.array([0., -math.sin(pitch), -math.cos(pitch)])


def test_late_turn_repeats_at_most_four_nonconsecutive_frames():
    roll = ForwardRoll()
    roll.limit(None, False, 7.3)
    roll.limit(None, False, 6.4)
    ref = 1.02
    waits = []
    for _ in range(12):
        wait = roll.hold(ref, .02, gravity(135), reference=gravity(190))
        waits.append(wait)
        if not wait:
            ref += .02
    assert waits == [True, False] * 4 + [False] * 4
    assert roll.elapsed == pytest.approx(1.24)
    assert not roll.stalled


def test_on_time_or_already_inverted_roll_never_slows():
    roll = ForwardRoll()
    roll.limit(None, False, 7.3)
    roll.limit(None, False, 6.4)
    for i, pitch in enumerate([125, 140, 160, 172, 179, 184, 197, 200, 178]):
        assert not roll.hold(.92 + i * .02, .02, gravity(pitch), reference=gravity(pitch+15))
    assert roll.inverted
    assert not roll.hold(1.2, .02, gravity(145), reference=gravity(230))
    assert not roll.stalled


def test_rollback_requires_two_samples_and_permits_a_transient_dip():
    roll = ForwardRoll()
    for k, angle in enumerate([145, 172.6, 148, 166, 152, 141]):
        roll.hold(1.2 + k * .02, .02, gravity(angle))
        assert roll.stalled == (k == 5)


def test_voltage_window_and_cap_are_separate_from_stand_and_keep_stricter_limits():
    roll = ForwardRoll()
    normal, tighter = CurrentLimit(12.), CurrentLimit(4.)
    roll.hold(0., .02, gravity(0))
    assert roll.limit(normal, False, 7.3) == (normal, False)
    roll.hold(.2, .02, gravity(10))
    roll.limit(normal, False, 6.4)
    roll.hold(.58, .02, gravity(49))
    roll.limit(normal, False, 8.)
    z = np.zeros(19)
    hi = np.full(19, .05)
    shaped = roll.shape_targets(z, -hi, hi)
    assert shaped[4] == -shaped[9] == -.05
    assert np.count_nonzero(shaped) == 2 and not z.any()
    roll.hold(.74, .02, gravity(112))
    assert roll.limit(normal, False, 7.) == (roll.finish_limit, True)
    assert roll.limit(tighter, True, 7.) == (tighter, True)
    roll.hold(1.58, .02, gravity(285))
    assert roll.limit(normal, False, 7.) == (normal, False)


def test_normal_supply_and_missing_samples_leave_push_off_unchanged():
    for reading in (6.6, 7.3, 7.5, 8., 0., float('nan'), None):
        roll = ForwardRoll()
        roll.limit(None, False, reading)
        roll.hold(.58, .02, gravity(49))
        z = np.zeros(19)
        assert roll.shape_targets(z, None, None) is z
        roll.hold(.8, .02, gravity(123))
        assert roll.limit(None, False, 6.5) == (None, False)
        assert not roll.hold(1., .02, gravity(130), reference=gravity(175))
