"""Simulation-only tests for learned balance, swing and release decisions."""
import numpy as np
import pytest

from scripts import train_balance_residuals as study
from scripts.eval_balance_residuals import holdout


def test_stand_observations_and_bounds():
    policy = study.StandPolicy(np.full(15, 50.))
    goal = np.zeros(19)
    q = goal.copy()
    result = policy.apply(goal, q, np.ones(3), np.array([.05, -.05, -1.]))
    assert np.max(np.abs(result)) <= .12
    np.testing.assert_array_equal(result[[1, 2, 4]], [.1, .12, .12])
    np.testing.assert_array_equal(result[[6, 7, 9]], [.1, -.12, -.12])
    assert not goal.any()
    assert not result[10:].any()
    assert not study.StandPolicy(policy.w).rates.any()


def test_release_is_bounded_and_zero_command_cannot_move_legs():
    for value in (-100., 0., 100.):
        actor = study.WalkPolicy(np.full(36, value))
        steps = actor.duration(.1, (.25, 0., .3), np.zeros(3), np.zeros(3))
        assert 1 <= steps <= study.studio_control.WALK_BRAKE_MAX
        q = np.arange(19, dtype=float)
        np.testing.assert_array_equal(actor.apply(q, .3, study.ZERO, study.ZERO, study.ZERO), q)


def test_scoring_and_splits():
    smooth = {"utility": 3., "jitter_cost": 0.}
    jittery = {**smooth, "jitter_cost": .01}
    assert study.reward(smooth, 0.) == study.reward(jittery, 0.)
    assert study.reward(smooth, .1) > study.reward(jittery, .1)
    assert study.reward({**smooth, "tail_rate": .25}, .1, True) < study.reward({**smooth, "tail_rate": .1}, .1, True)
    for task in ("stand", "walk"):
        training = {c.seed for i in range(12) for c in study.cases(task, 416000 + 100*i, 5)}
        dev = {c.seed for c in study.cases(task, 426000, 18)}
        trials = list(holdout(task, 815000, False))
        assert not training & dev and not (training | dev) & {c.seed for c in trials}
        assert len(trials) == len(set(trials))
        if task == "walk":
            assert sum(c.drive >= 1500 for c in trials) == 12


def test_missing_weights_cannot_be_scored_as_a_learned_variant():
    for kind in ("smooth", "learn_lift", "learn_stop"):
        with pytest.raises(ValueError, match="weights"):
            study.simulate((study.Case(1, "flat", "walk", drive=130, speed=.18), kind, None))
