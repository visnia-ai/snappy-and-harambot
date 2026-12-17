"""Sensor-only checks for the shorter stand-to-backward-roll transition."""
from types import SimpleNamespace

import numpy as np
import pytest

from harambot_runtime.controller import ReverseRollEntry, RollStalled


def reference():
    return SimpleNamespace(dt=.02, ref_t=0., ref_act=np.zeros((303, 19)),
                           ctrl_lo=np.full(19, -1.), ctrl_hi=np.full(19, 1.),
                           action_for_targets=lambda x: x.copy())


def test_roll_enters_from_previous_targets_and_rebases_once():
    task = reference()
    curve = ReverseRollEntry()
    old = np.zeros(19)
    for k in range(48):
        task.ref_t = k * task.dt
        z = curve.step(task, old, np.zeros(3), [0., 1., 0.], old)
        if k < 12:
            assert z is None
            continue
        assert np.all(np.abs(z) <= 1.)
        np.testing.assert_allclose(z[:5], -z[5:10])
        np.testing.assert_allclose(z[10:13], -z[13:16])
        assert np.max(np.abs(z - old)) < .04
        old = z
    np.testing.assert_allclose(old, task.ref_act[140], atol=1e-10)
    task.ref_t = .96
    assert curve.step(task, old, np.zeros(3), [0., 1., 0.], old) is None
    assert task.ref_t == 3.
    np.testing.assert_array_equal(task.last_action, old)
    task.ref_t += .02
    assert curve.step(task, old, np.zeros(3), [0., 0., -1.], old) is None
    assert task.ref_t == 3.02


@pytest.mark.parametrize("g,rate,err", [([0., 0., -1.], 0., 0.), ([0., -1., 0.], 0., 0.),
                                         ([.24, .97, 0.], 0., 0.), ([0., 1., 0.], 1.6, 0.),
                                         ([0., 1., 0.], 0., .6)])
def test_wrong_pose_blocks_the_launch(g, rate, err):
    task = reference()
    task.ref_t = .96
    with pytest.raises(RollStalled):
        ReverseRollEntry().step(task, np.zeros(19), [rate, 0., 0.], g, np.full(19, err))
    assert task.ref_t == .96
