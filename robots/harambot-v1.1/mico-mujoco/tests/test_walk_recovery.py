"""Verify the fitted Walk controller, including recovery and the stop that follows."""
import json

import numpy as np
import pytest

from mico.env import ACT_JOINTS
from mico.hardware_control import robot
from mico.skills import make_sim
from mico.walk_recovery import WalkRecovery, _weights
from scripts.eval_walk_recovery import ROOT, scenarios, trial


def test_release_frees_the_legs_with_the_gait_rate_limit():
    env = make_sim(hardware_fitted=True)
    ctrl = env.body_control
    zero = np.zeros(3)
    step = ctrl.walk_command(np.array([.22, 0., 0.]), True)
    ctrl.apply(ctrl.previous, zero, np.array([0., 0., -1.]), 7.4,
               applied_state="walk", state="walk", walk_command=step, run_stopping=False)
    ctrl.walk_command(zero, False)
    before = ctrl.previous.copy()
    request = before + .3
    result = ctrl.apply(request, zero, np.array([0., 0., -1.]), 7.4,
                        applied_state="stand", state="stand", walk_command=zero, run_stopping=False)
    delta = result - before
    np.testing.assert_allclose(delta[:robot.N_LEG], robot.WALK_LEG_MAX_STEP)
    assert 0 < delta[robot.N_LEG] < delta[0]
    np.testing.assert_array_equal(ctrl.raw, request)
    env.close()


def test_moderate_response_depends_on_lean_and_swing_leg():
    policy = WalkRecovery()
    neutral = np.zeros(len(ACT_JOINTS))
    policy.brace_ticks = 14
    assert policy.brace(neutral, 0., np.zeros(3), [0., 0., -1.]) is neutral
    first, second = [policy.brace(neutral, phase, np.zeros(3), [0., -.24, -.97]) for phase in (.25, .75)]
    for joint in ("left_hip_pitch", "right_hip_pitch"):
        i = ACT_JOINTS.index(joint)
        assert first[i] * second[i] < 0
    assert first[ACT_JOINTS.index("left_shoulder_pitch")] == -first[ACT_JOINTS.index("right_shoulder_pitch")] > 0
    np.testing.assert_array_equal(neutral, 0.)
    for _ in range(14):
        result = policy.brace(neutral, 0., np.zeros(3), [0., -.24, -.97])
    assert result is neutral


def test_catch_holds_the_gait_and_restarts_from_the_latest_command():
    env = make_sim(hardware_fitted=True)
    ctrl = env.body_control
    recovery = ctrl.walk_recovery
    recovery.motion = np.tile(env.default_act, (20, 1))
    request = np.array([.18, 0., 0.])
    np.testing.assert_array_equal(ctrl.walk_command(request, True), 0.)
    for _ in range(40):
        ctrl.apply(env.default_act, np.zeros(3), np.array([0., 0., -1.]), 7.4, applied_state="walk",
                   state="walk", walk_command=np.zeros(3), run_stopping=False)
    assert not recovery.active
    fresh = np.array([.12, 0., .3])
    recovery.heading_error = 1.
    command = ctrl.walk_command(fresh, True)
    assert 0 < command[0] < fresh[0] and command[2] > 0
    assert recovery.realign_ticks == 0
    np.testing.assert_array_equal(fresh, [.12, 0., .3])
    recovery.motion = np.tile(env.default_act, (20, 1))
    ctrl.apply(env.default_act, np.zeros(3), np.array([0., 0., -1.]), 7.4,
               applied_state="getup", state="getup", walk_command=None, run_stopping=False)
    assert not recovery.active and not recovery.history
    env.close()


def test_no_stale_yaw_or_walk_when_stopped_mid_catch():
    env = make_sim(hardware_fitted=True)
    ctrl = env.body_control
    ctrl.walk_recovery.motion = np.tile(env.default_act, (20, 1))
    for _ in range(60):
        command = ctrl.walk_command(np.zeros(3), False)
        np.testing.assert_array_equal(command, 0.)
        ctrl.apply(env.default_act, np.array([0., 0., .15]), np.array([0., 0., -1.]), 7.4,
                   applied_state="stand", state="stand", walk_command=command, run_stopping=False)
    assert not ctrl.walk_recovery.active and not ctrl.walk_recovery.realign_ticks
    assert ctrl.walk_recovery.heading_error == 0.
    env.close()


def test_controller_motion_library_matches_the_plant():
    env = make_sim(hardware_fitted=True)
    data = _weights()
    assert len(data["targets"]) == len(data["ticks"]) == len(data["policy_4.bias"])
    assert len(data["targets"]) == len(data["intermediate_4.bias"])
    assert np.all(data["ticks"] > 0)
    assert np.all(data["targets"] >= env.ctrl_lo) and np.all(data["targets"] <= env.ctrl_hi)
    env.close()


def test_intermediate_catch_needs_matching_impulse_directions_and_imu_motion(monkeypatch):
    from mico import walk_recovery

    joints = np.zeros(len(ACT_JOINTS))

    def replay(second, gyro, vertical=-1.):
        samples = iter(((.45, 0.), second))
        def network(name, features):
            if name == "sense":
                return next(samples)
            assert name == "intermediate"
            return np.array([1.])
        monkeypatch.setattr(walk_recovery, "_predict", network)
        recovery = WalkRecovery()
        for rate in (0., 0., 0., 0., gyro):
            gravity = (0., (1. - vertical**2)**.5, vertical)
            recovery.observe((rate, 0., 0.), gravity, joints, joints, joints, (.22, 0., 0.), .2)
        return recovery.active

    assert not replay((-.9, 0.), .6)
    assert not replay((.9, 0.), 0.)
    assert not replay((.9, 0.), .6, -.95)
    assert replay((.9, 0.), .6)


def test_sweep_pairs_bearings_and_preserves_no_push_control():
    jobs = list(scenarios(["flat"], ["walk"], 1, 5678, 8, True, [0., .1, .25, 1.5]))
    assert len(jobs) == 25
    assert all(jobs[j][5] == jobs[j+8][5] == jobs[j+16][5] for j in range(1, 9))


@pytest.mark.parametrize("terrain,seed,delay,phase,angle,push", [
    ("flat", 82944, 16, 0, 0., 0.),  # Prior failure after release.
    ("rough", 82950, 8, 12, 0., 0.),
    ("flat", 82940, 8, 0, 90., .1),
    ("flat", 82945, 8, 6, 0., .25),
    ("flat", 82944, 16, 0, 315., .25),  # A late rebound should stay on the walking brace.
    ("flat", 181170, 8, 0, -39.18, .9),
    ("flat", 82941, 10, 6, 0., 1.5),
    ("flat", 82940, 8, 0, 180., 1.5),
])
def test_walk_recovers_and_then_stops(terrain, seed, delay, phase, angle, push):
    manifest = ROOT / "runs/studio_policies.json"
    if not manifest.exists():
        pytest.skip("No local Studio policies")
    runs = json.loads(manifest.read_text())
    paths = {task: str(manifest.parent / runs[task]) for task in ("walk", "getup")}
    if not all((manifest.parent / runs[k] / "model.zip").exists() for k in paths):
        pytest.skip("No local Walk or Get Up checkpoint")
    row = trial(paths, (terrain, "walk", seed, delay, phase, angle, push), .22)
    assert row["passed"] and row["tracked"] and row["stopped"], row
    assert row["fall"] is None and row["settle_s"] <= 3.
    if push >= .9:
        assert row["hand"] and row["response"] <= .06 and row["turn_deg"] < 15.
    else:
        assert row["response"] is None
