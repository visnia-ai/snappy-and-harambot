"""The stress tests' own parts: the supply models, the runtime's voltage rule, the supply guard, the floor and
the scripts. Each rule is given a case it must catch."""
import copy
import math

import numpy as np
import pytest

from mico import plant as plant_model
from mico import stress
from mico.env import ACT_JOINTS
from mico.servo import HD1910_M6
from mico.stability import oscillation
from mico.supply import BURST_FLOOR_V, FLOOR_V, GRACE_RESERVE_A, GRACE_STEPS, MIN_BUDGET_A, SupplyGuard

N = len(ACT_JOINTS)


class Clock:
    """What Plant.drive reads from an environment."""

    def __init__(self, kp=36.8, kd=.03):
        self.cfg = type("cfg", (), dict(servo_kp=kp, servo_kd=kd))()
        self.servo_gain = np.ones(N)
        self.duty_limit = 1.
        self.model = type("model", (), dict(opt=type("opt", (), dict(timestep=.002))()))()
        self.data = type("data", (), dict(time=0.))()


def stalled(plant, error, steps=1, env=None):
    env = env or Clock()
    bus = 0.
    for _ in range(steps):
        _, bus = plant.drive(env, np.full(N, error), np.zeros(N), np.zeros(N))
        env.data.time += .002
    return bus, env


def test_nominal_plant_is_the_fitted_model():
    env = copy.deepcopy(stress._world("flat", 3.))
    twin = copy.deepcopy(env)
    env.reset(seed=3)
    twin.reset(seed=3)
    twin.plant = plant_model.nominal(N, open_circuit_v=twin.cfg.supply_voltage)
    rng = np.random.default_rng(0)
    for _ in range(60):
        action = rng.uniform(-.3, .3, env.action_space.shape)
        env.step(action)
        twin.step(action)
    assert np.abs(env.data.qpos - twin.data.qpos).max() < 1e-8
    assert twin.peak_a == pytest.approx(env.peak_a, abs=1e-8)


def test_stiff_rail_does_not_sag_and_a_resistive_one_does():
    stiff = plant_model.nominal(N, open_circuit_v=7.4)
    soft = plant_model.nominal(N, open_circuit_v=7.4, series_ohm=.1)
    high, _ = stalled(stiff, .5)
    low, _ = stalled(soft, .5)
    assert stiff.bus_v == 7.4
    assert soft.bus_v == pytest.approx(7.4 - .1 * low)
    assert low < high


def test_a_lead_lowers_its_own_servo_and_the_reading_taken_from_it():
    plain = plant_model.nominal(N, open_circuit_v=7.4)
    lead = np.zeros(N)
    lead[3] = .25
    wired = plant_model.nominal(N, open_circuit_v=7.4, lead_ohm=lead)
    env_a, env_b = Clock(), Clock()
    error = np.zeros(N)
    error[[3, 4]] = .5  # two stalled servos, one of them behind a lead
    for _ in range(10):
        torque_a, bus_a = plain.drive(env_a, error, np.zeros(N), np.zeros(N))
        torque_b, bus_b = wired.drive(env_b, error, np.zeros(N), np.zeros(N))
    stall = 7.4 * .97 / HD1910_M6["R"]
    assert torque_b[4] == pytest.approx(torque_a[4])  # the neighbour on the stiff rail is as strong as before
    assert torque_b[3] == pytest.approx(torque_a[3] / (1 + .25 * .97**2 / HD1910_M6["R"]))
    assert bus_a - bus_b == pytest.approx(.97 * stall * (1 - 1 / (1 + .25 * .97**2 / HD1910_M6["R"])))
    drop = .25 * .97 * stall / (1 + .25 * .97**2 / HD1910_M6["R"])
    readings = []
    for i in range(N):  # the runtime reads one servo's register per step
        readings.append(wired.voltage(.02 * (i + 1)))
        for _ in range(10):
            wired.drive(env_b, error, np.zeros(N), np.zeros(N))
    assert readings[3] == pytest.approx(round(7.4 - drop, 1))
    assert all(r == 7.4 for i, r in enumerate(readings) if i != 3)
    assert plain.voltage(.02) == 7.4


def test_a_low_reading_is_checked_again_on_the_same_servo():
    lead = np.zeros(N)
    lead[0] = .45  # more than any lead drawn: the first servo reads 6.3 V stalled, the rail 7.0 V
    wired = plant_model.nominal(N, open_circuit_v=7.0, lead_ohm=lead)
    env = Clock()
    error = np.zeros(N)
    error[0] = .5
    now = 0.
    seen = []
    for _ in range(6):
        for _ in range(10):
            wired.drive(env, error, np.zeros(N), np.zeros(N))
        now += .02
        seen.append(wired.voltage(now))
    assert all(v < plant_model.V_STOP_SOFT for v in seen) and wired.poll == 0
    assert wired.stop == pytest.approx(.02 + plant_model.V_STOP_GRACE)
    assert wired.bus_v == 7.0  # the rail itself never sagged


def test_only_the_second_splits_draw_leads():
    rng = lambda: np.random.default_rng(5)
    a, b = plant_model.sample(rng(), N, "stress", seed=1), plant_model.sample(rng(), N, "stress", seed=1, leads=True)
    assert not a.lead_ohm.any() and .10 <= b.lead_ohm.min() and b.lead_ohm.max() <= .30
    assert plant_model.sample(rng(), N, "mild", seed=1, leads=True).lead_ohm.max() <= .20
    for name in ("kt", "resistance", "stiffness", "backlash", "gyro_bias", "tilt_bias"):  # the other draws stay
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert (a.open_circuit_v, a.series_ohm, a.missed_cycle) == (b.open_circuit_v, b.series_ohm, b.missed_cycle)
    assert set(stress.LEAD_SPLITS) == {"dev2", "heldout2"}


def test_bench_supply_folds_back_at_its_limit():
    bench = plant_model.sample(np.random.default_rng(1), N, source="bench")
    assert bench.open_circuit_v == 7.4 and bench.limit_a == 10. and bench.trip_a is None
    bus, _ = stalled(bench, .5)  # nineteen stalled servos ask for far more
    assert bus == pytest.approx(10., abs=.05)
    assert bench.bus_v < 5. and bench.limited_s > 0
    light, _ = stalled(bench, .003)
    assert light < 10. and bench.bus_v > 7.


def test_battery_keeps_to_the_pack_and_trips_like_its_bms():
    rng = np.random.default_rng(2)
    packs = [plant_model.sample(rng, N, source="battery") for _ in range(200)]
    volts = np.array([p.open_circuit_v for p in packs])
    assert volts.min() >= 6.6 and volts.max() <= 8.4 and volts.min() < 6.8 and volts.max() > 8.2
    healthy = [plant_model.sample(rng, N, "mild") for _ in range(50)]
    assert min(p.open_circuit_v for p in healthy) >= 7.4 and {p.source for p in healthy} == {"battery"}
    pack = plant_model.nominal(N, open_circuit_v=8.4, series_ohm=.02, trip_a=25.)
    bus, env = stalled(pack, .5, steps=9)
    assert bus > 25. and pack.trip is None  # 18 ms over the trip current
    stalled(pack, .5, steps=2, env=env)
    assert pack.trip is not None


def readings(plant, volts, start=0.):
    """One reading per 20 ms control step."""
    for i, v in enumerate(volts):
        plant._tick_v, plant._tick_n = v, 1
        plant.voltage(start + .02 * i)
    return plant.stop


def test_runtime_voltage_rule():
    rule = lambda volts: readings(plant_model.nominal(N), volts)  # noqa: E731
    assert rule([7.4, 6.5, 6.5, 6.5, 6.5, 7.0]) is None  # 80 ms from the first low reading is not reached
    assert rule([7.4, 6.5, 6.5, 6.5, 6.5, 6.5]) == pytest.approx(.10)
    assert rule([7.4, 6.5, 6.5, 6.7, 6.5, 6.5, 6.5]) is None  # a recovery restarts the grace period
    assert rule([7.4, 5.7]) == pytest.approx(.02)  # below 5.8 V at once
    assert rule([6.6] * 20) is None


def test_supply_guard_regulates_to_the_nominal_voltage():
    guard = SupplyGuard()
    assert guard.update(8.4, 0.) == pytest.approx(7.4 / 8.4)
    assert guard.budget_a == 20.  # a full pack gives the BMS's whole rating
    assert guard.update(7.4, 0.) == 1.
    assert guard.update(6.8, 0.) == 1.  # a weak battery is not helped by a cap


def test_supply_guard_budgets_for_the_measured_sag():
    guard = SupplyGuard()
    for _ in range(40):
        guard.update(7.4, 1.)
    assert guard.rest_v == pytest.approx(7.4, abs=.01)
    guard.update(6.6, 8.)  # 0.8 V lost at an estimated 8 A, and the reading is not yet under the runtime's minimum
    slope = .8 / (8. - 1.25)
    assert guard.slope == pytest.approx(slope, rel=.02)
    burst = (7.4 - BURST_FLOOR_V) / slope + 1.25
    assert guard.budget_a == guard.brace_budget_a == pytest.approx(burst, rel=.03)  # a burst may dip
    guard.update(6.5, 10.)  # a low reading: the runtime's 80 ms have started, so the rail must come back
    reserve = (7.4 - FLOOR_V) / guard.slope + 1.25
    assert guard.low_steps == 1 and guard.reserve_a >= GRACE_RESERVE_A
    assert guard.budget_a == pytest.approx(reserve, rel=.03) and guard.budget_a < 10.
    assert guard.brace_budget_a == pytest.approx(burst, rel=.03)  # a catch on this rail has the reserve to go on
    guard.update(6.5, 10.)
    assert guard.low_steps == GRACE_STEPS and guard.brace_budget_a == pytest.approx(burst, rel=.03)
    guard.update(6.5, 10.)  # until the third low reading
    assert guard.brace_budget_a == guard.budget_a == pytest.approx(reserve, rel=.03)
    guard.update(7.0, 5.)
    assert guard.low_steps == 0 and guard.budget_a > 10.
    weak = SupplyGuard()
    for _ in range(40):
        weak.update(6.9, 1.)
    weak.update(6.5, 6.)  # a rail with little reserve gives a catch no grace either
    assert weak.reserve_a < GRACE_RESERVE_A
    assert weak.brace_budget_a == weak.budget_a == pytest.approx(max(MIN_BUDGET_A, weak.reserve_a))
    stiff = SupplyGuard()
    for _ in range(200):
        stiff.update(7.4, 12.)  # a rail that never sags frees the whole supply limit
    assert stiff.budget_a == 20.
    bench = SupplyGuard(source="bench")
    assert bench.budget_a == pytest.approx(10.)  # the supply's own limit (0.85 of it stalled the rolls)


def test_supply_guard_declares_a_low_battery_and_recovers_with_hysteresis():
    guard = SupplyGuard(low_battery_a=7.)
    for _ in range(40):
        guard.update(7.4, 1.)
    assert not guard.low_battery and guard.reserve_a > 7.
    for _ in range(9):
        guard.update(6.9, 1.)
    assert not guard.low_battery  # not on a few readings
    for _ in range(40):
        guard.update(6.9, 1.)
    assert guard.low_battery and guard.reserve_a < 7.
    for _ in range(40):
        guard.update(7.1, 1.)  # 8.75 A: over the limit, under 1.3 times it
    assert guard.low_battery
    for _ in range(40):
        guard.update(7.3, 1.)
    assert not guard.low_battery
    assert not SupplyGuard().low_battery_a  # off unless asked for


def test_supply_guard_keeps_light_moves_until_the_battery_is_nearly_empty():
    guard = SupplyGuard(low_battery_a=5.5)
    for _ in range(40):
        guard.update(6.9, 1.)  # (6.9 - 6.65) / .06 + 1.25 = 5.4 A of reserve
    assert guard.low_battery and not guard.empty
    assert guard.declines("kick") and guard.declines("move") and not guard.declines("dance")
    for _ in range(40):
        guard.update(6.7, 1.)  # 2.1 A
    assert guard.empty and guard.declines("dance") and guard.declines("chest_beat")
    off = SupplyGuard()
    for _ in range(40):
        off.update(6.7, 1.)
    assert not off.declines("dance") and not off.declines("kick")


def test_regulated_servo_is_as_strong_on_a_full_pack_as_at_nominal():
    full, nominal = plant_model.nominal(N, open_circuit_v=8.4), plant_model.nominal(N, open_circuit_v=7.4)
    env = Clock()
    env.duty_limit = 7.4 / 8.4
    capped, _ = full.drive(env, np.full(N, .5), np.zeros(N), np.zeros(N))
    reference, _ = nominal.drive(Clock(), np.full(N, .5), np.zeros(N), np.zeros(N))
    free, _ = plant_model.nominal(N, open_circuit_v=8.4).drive(Clock(), np.full(N, .5), np.zeros(N), np.zeros(N))
    assert np.allclose(capped, reference) and np.all(free > 1.1 * reference)
    assert reference[0] == pytest.approx(HD1910_M6["kt"] * 7.4 * plant_model.MAX_PWM / HD1910_M6["R"])


def test_field_is_reproducible_bounded_and_under_the_robot():
    def build(seed):
        env = copy.deepcopy(stress._world("field", 3.))
        env.reset(seed=seed)
        facts = stress.write_field(env, np.random.default_rng([seed, 12]))
        return env, facts

    a, facts = build(5)
    b, _ = build(5)
    c, _ = build(6)
    assert np.array_equal(a.model.hfield_data, b.model.hfield_data)
    assert not np.array_equal(a.model.hfield_data, c.model.hfield_data)
    assert 0 <= facts["slope_deg"] <= 2.5 and 4 <= facts["relief_mm"] <= 16
    heights = a.model.hfield_data.reshape(a.model.hfield_nrow[0], -1) * stress.FIELD_ELEVATION
    assert heights[:, :heights.shape[1] // 2].max() == 0.  # the half outside the patch stays level
    assert heights.max() < .5
    feet, body, _, head = a._contacts()
    assert not body and not head
    for _ in range(100):
        a.step(np.zeros(a.action_space.shape))
    assert a._base_rotation()[2, 2] > .97 and a._contacts()[0].all()


@pytest.mark.parametrize("family", stress.FAMILIES)
def test_scripts_are_fixed_by_the_seed_and_end_at_rest(family):
    seed = stress.seed_of("dev", family, 7)
    first, again = (stress.plan(family, np.random.default_rng([seed, 11])) for _ in range(2))
    assert first == again
    assert stress.plan(family, np.random.default_rng([seed + 1, 11])) != first
    commands = [e for e in first["events"] if e[1] == "command"]
    if commands:
        assert not any(commands[-1][2])  # the last command stops the robot
    assert all(deadline <= first["seconds"] for _, _, deadline in first["skills"])
    assert all(0 <= e[0] < first["seconds"] for e in first["events"])


def test_splits_do_not_share_seeds():
    ends = [{stress.seed_of(split, f, i) for f in stress.FAMILIES for i in (0, 9999)} for split in stress.SPLITS]
    assert all(len(seeds) == 2 * len(stress.FAMILIES) for seeds in ends)
    assert all(max(a) < min(b) for a, b in zip(ends, ends[1:]))


def test_supply_stop_ends_the_trial_for_later_scores():
    falls, states = [(3., "head or torso contact", "walk")], ["stand"] * 500
    stop = stress._stopped(dict(voltage_stop_s=1.5, bms_trip_s=None), falls, states)
    assert stop == 1.5 and falls[0] == (1.5, "low-voltage stop", "stand")
    assert stress._stopped(dict(voltage_stop_s=2., bms_trip_s=.5), [], states) == .5
    assert stress._stopped(dict(voltage_stop_s=None, bms_trip_s=None), [], states) == math.inf
    assert stress._stopped({}, [], states) == math.inf


def test_jitter_frames_agree_with_the_report():
    t = np.arange(200) * .02
    angles = np.zeros((200, 2))
    angles[50:90, 0] = np.radians(2.) * np.where(np.arange(40) % 2, 1., -1.)  # 25 Hz chatter for 0.8 s
    angles[:, 1] = np.radians(20.) * np.sin(2 * math.pi * 1.2 * t)  # a stride, not jitter
    report, hit = oscillation(angles, ["a", "b"], .02, frames=True)
    assert report == oscillation(angles, ["a", "b"], .02)
    assert report["failed"] and report["joint"] == "a"
    assert hit[55:85].all() and not hit[:45].any() and not hit[95:].any()
    assert report["seconds"] == pytest.approx(hit.sum() * .02)
