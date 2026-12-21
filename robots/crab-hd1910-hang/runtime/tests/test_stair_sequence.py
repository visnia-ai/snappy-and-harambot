import time
import numpy as np
import pytest
from test_runtime import rig, Safety
from controller import OneStepClimb


def setup_stairs():
    _, _, ctl = rig(safety=Safety(write_gap_s=0, stagger_s=0))
    st = ctl.st
    st.mode = "hold"
    st.target = ctl.neutrals["down"].copy()
    st.q = st.target.copy()
    st.qd = np.zeros(22)
    st.ok = np.ones(22, bool)
    ctl.last_tick = time.monotonic()
    owner = object()
    assert ctl.stair_command("find", None, owner, lambda: True) == "Finding edge"
    assert ctl.snapshot()["stair_stage"] == "finding"
    return ctl, owner


def placed(ctl):
    seq = ctl.stairs
    st = ctl.st
    for i in range(600):
        st.q = st.target.copy()
        if i in (221,235):
            st.q[[10, 21]] += [-0.03, 0.03]
        if seq.note == "Check both pads":
            st.q[[8, 10, 19, 21]] += [0.023, 0.02, -0.023, -0.02]
        st.target = seq.tick(time.monotonic(), st.target, st.q, 23.0)
        if seq.stage == "placed":
            ctl.last_tick = time.monotonic()
            return seq.token
    pytest.fail("no placement")


def test_session_and_single_use():
    c, owner = setup_stairs()
    assert c.stair_command("climb", None, owner, lambda: True).startswith("requires")
    token = placed(c)
    assert c.stair_command("climb", token, object(), lambda: True).startswith(
        "requires"
    )
    assert c.stair_command("climb", "old", owner, lambda: True).startswith("requires")
    assert c.stair_command("climb", token, owner, lambda: True) == "Climbing one step"
    assert isinstance(c.plan[0], OneStepClimb)
    assert c.stairs.token is None and c.safety.torque_limit == 530
    assert c.stair_command("climb", token, owner, lambda: True).startswith("requires")
    c.release(owner)
    assert c.stairs is None and c.st.mode == "hold"


@pytest.mark.parametrize("reason", ["timeout", "contact"])
def test_withdraw(reason):
    c, owner = setup_stairs()
    token = placed(c)
    if reason == "timeout":
        c.stairs.deadline = time.monotonic() - 1
    else:
        c.st.q = c.st.target.copy()
    assert c.stair_command("climb", token, owner, lambda: True).startswith("requires")
    for i in range(240):
        c.st.target = c.stairs.tick(time.monotonic(), c.st.target, c.st.q, 20.0)
        assert c.stairs.stage in ("withdrawing", "finished")
        if c.stairs.stage == "finished":
            break
    assert c.stairs.stage == "finished" and c.stairs.token is None
    np.testing.assert_allclose(c.st.target, c.neutrals["down"], atol=0.001)


@pytest.mark.parametrize("distance", [None, True, 10.5, 50, "15"])
def test_invalid_film_distance(distance):
    ctl, owner = setup_stairs()
    ctl.hold()
    assert ctl.stair_command("film", None, owner, lambda: True, distance).startswith(
        "choose"
    )
    assert ctl.st.mode == "hold" and ctl.stairs is None


def test_film_owner_loss_cancels_walk():
    ctl, owner = setup_stairs()
    ctl.hold()
    ctl.st.target = ctl.neutrals["down"].copy()
    ctl.last_tick = time.monotonic()
    assert (
        ctl.stair_command("film", None, owner, lambda: True, 15) == "Walking to stair"
    )
    assert ctl.snapshot()["stair_stage"] == "approaching"
    assert len(ctl.stairs.walk) == 120
    ctl.release(owner)
    assert ctl.stairs is None and ctl.st.mode == "hold"


def test_claw_fold_and_staggered_rear_transfer():
    from stair_probe.sequence import P, shape_transfer

    def delta(i):
        return shape_transfer(i, P[i].copy()) - P[i]

    np.testing.assert_array_equal(delta(295), 0)
    np.testing.assert_allclose(delta(325)[6:11], -delta(325)[17:22])
    assert delta(325)[9] < -0.9 and delta(325)[10] < 0
    assert delta(329)[5] < 0 < delta(329)[16]
    assert delta(336)[15] < 0 and delta(336)[4] == 0
    assert delta(340)[15] < 0 < delta(340)[4]
    np.testing.assert_array_equal(delta(365), 0)
    np.testing.assert_allclose(delta(588)[[7, 18]], [-0.29, -0.29])


def test_retry_starts_from_adjusted_claws_and_blends_back():
    from stair_probe.sequence import P, Sequence, shape_transfer

    seq = Sequence(object())
    seq.bridge, seq.i, seq.pull = 32, 415, 11
    last = shape_transfer(414, P[414].copy())
    for target in np.linspace(last, P[364], 18)[1:]:
        last = seq.climb(last, last, 0, np.zeros(22))
        np.testing.assert_allclose(last, target)
    assert seq.i == 365 and seq.retries == 1
