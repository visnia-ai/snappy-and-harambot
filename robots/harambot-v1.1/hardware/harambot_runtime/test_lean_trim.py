"""LeanTrim against a robot that leans GAIN_PLANT deg per degree of ankle and stays where it is put."""
import numpy as np

from harambot_runtime.lean_trim import DEAD_BAND, LIMIT, RATE_MAX, LeanTrim, forward_lean

DT = 0.02


def gravity(lean_deg):
    a = np.radians(lean_deg)
    return np.array([0.0, -np.sin(a), -np.cos(a)])


def test_forward_lean_sign():
    assert abs(forward_lean(gravity(5.0)) - 5.0) < 1e-9 and abs(forward_lean(gravity(-3.0)) + 3.0) < 1e-9


def test_brings_a_poked_robot_back_and_stops_in_the_dead_band():
    for plant in (2.0, 4.0):  # deg of lean per deg of ankle, the measured range
        trim, offset = LeanTrim(1.0, DT), -4.4  # the poke left it 4.4 deg back
        leans = []
        for _ in range(int(15 / DT)):
            lean = offset + plant * trim.bias
            trim.step(gravity(lean), standing=True)
            leans.append(lean)
        leans = np.array(leans)
        assert abs(leans[-1] - 1.0) <= DEAD_BAND + 1e-6
        assert leans.max() <= 1.0 + DEAD_BAND  # no overshoot past the band
        assert np.abs(np.diff(leans)).max() <= plant * RATE_MAX * DT + 1e-9  # never faster than the cap
        assert leans[int(6 / DT)] > -1.0  # most of the way within 6 s


def test_holds_while_not_standing_inside_the_band_and_when_falling():
    trim = LeanTrim(1.0, DT)
    for g, standing in ((gravity(-4.0), False), (gravity(1.3), True), (gravity(-20.0), True)):
        assert trim.step(g, standing) == 0.0
    trim.step(gravity(-4.0), True)
    assert trim.bias > 0.0


def test_limit():
    trim = LeanTrim(1.0, DT)
    for _ in range(int(60 / DT)):
        trim.step(gravity(-8.0), True)
    assert trim.bias == LIMIT
