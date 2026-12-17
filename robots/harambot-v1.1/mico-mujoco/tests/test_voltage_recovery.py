"""Compare the fitted CPU write with the phone's voltage-aware recovery on identical inputs."""

import numpy as np
import pytest

from mico.hardware_control import robot
from mico.skills import make_sim


def test_fitted_recovery_uses_the_same_budget_and_writes_as_the_phone():
    env = make_sim(hardware_fitted=True)
    try:
        ctrl = env.body_control
        q = ctrl.q.copy()
        g = np.array([0.0, -0.96, -0.28])
        gyro = np.zeros(3)
        desired = q + 0.12
        normal, policy = robot.sit_current_limiter(), robot.RecoveryLimit()
        for i, volts in enumerate([7.2] * 16 + [6.5, 6.8, 7.1, 7.2]):
            actor = "pushup" if not i else "fours_up"
            previous = ctrl.previous.copy()
            write = ctrl.apply(
                desired, gyro, g, volts, applied_state=actor, state="fours_up", walk_command=None, run_stopping=False
            )
            limited = robot.limit_targets(previous, desired, policy_state="fours_up")
            cap, enabled = policy.select(None if not i else actor, g, volts, normal, False)
            expected, asked, allowed = cap.apply(limited, q, ctrl.dq, slice(None), volts, limit=enabled)
            assert ctrl.recovery_limit.budget_a == policy.budget_a
            assert ctrl.amps == pytest.approx((asked, allowed))
            np.testing.assert_allclose(write, expected, atol=1e-12)
            if not i:
                assert asked == allowed and policy.budget_a == 0.0
            else:
                assert 0.0 < allowed <= policy.budget_a < asked
        env.reset(seed=12)
        assert env.body_control.recovery_limit.steps == 0
    finally:
        env.close()


def test_supply_model_accounts_for_the_shared_leg_feed():
    from scripts.eval_voltage_recovery import Supply
    from types import SimpleNamespace

    supply = Supply(["left_hip_pitch", "left_knee", "right_knee"], 7.2, (0.1, 0.2, 0.06, 0.05))
    env = SimpleNamespace(cfg=SimpleNamespace(servo_kp=36.8, servo_kd=0.03), servo_gain=np.ones(3))
    torque, amps = supply.drive(env, np.array([0.15, 0.0, 0.0]), np.zeros(3), np.zeros(3))
    assert torque[0] > 0 and not torque[1:].any()
    assert supply.v[0] < supply.v[1] < supply.v[2] < 7.2
    np.testing.assert_allclose(supply.v, 7.2 - amps * np.array([0.35, 0.3, 0.1]), atol=1e-6)


def test_fitted_descent_delays_legs_only_when_starting_low():
    env = make_sim(hardware_fitted=True)
    try:
        for voltage in (7.2, 7.7):
            env.reset(seed=10)
            ctrl = env.body_control
            start = ctrl.previous.copy()
            target = start + 0.15
            for step in range(10):
                out = ctrl.apply(
                    target,
                    np.zeros(3),
                    np.array([0.0, 0.0, -1.0]),
                    voltage,
                    applied_state="pushup_down",
                    state="pushup_down",
                    walk_command=None,
                    run_stopping=False,
                )
                assert np.all(out[robot.N_LEG :] > start[robot.N_LEG :])
                if voltage == 7.2 and step < 9:
                    np.testing.assert_array_equal(out[: robot.N_LEG], start[: robot.N_LEG])
                else:
                    assert np.all(out[: robot.N_LEG] > start[: robot.N_LEG])
    finally:
        env.close()
