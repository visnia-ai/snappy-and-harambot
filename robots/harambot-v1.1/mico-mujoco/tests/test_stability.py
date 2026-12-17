"""Motion detectors use angular displacement, not target velocity alone."""
import numpy as np
import pytest

from mico.stability import ContactMonitor, effort, motor_demand, oscillation, settled
from mico.servo import HD1910_M6, motor_torque


def measure(degrees):
    return oscillation(np.deg2rad(degrees)[:, None], ["ankle"])


def test_posture_budget_is_local_and_preserves_servo_margin():
    from mico.hardware_control import robot
    from scripts.eval_stability import posture_limiter

    before = robot.sit_current_limiter().amps
    high, low = posture_limiter(20.), posture_limiter(10.)
    assert high.amps == pytest.approx(12.)
    assert low.amps == pytest.approx(6.)
    assert robot.sit_current_limiter().amps == before


@pytest.mark.parametrize("budget", [0., -1., np.nan, np.inf])
def test_invalid_posture_budget_cannot_disable_limiter(budget):
    from scripts.eval_stability import posture_limiter

    with pytest.raises(ValueError):
        posture_limiter(budget)


@pytest.mark.parametrize("trace", [
    np.zeros(200),
    np.linspace(-160, 160, 10),
    [0, 20, -20, 10, 10, 10],
    [0, .9, 0, .9, 0]*20,
    60*np.sin(np.arange(100)*2*np.pi/25),
])
def test_smooth_movement_or_one_correction_is_not_jitter(trace):
    assert not measure(trace)["failed"]


@pytest.mark.parametrize("period", [2, 4, 6])
def test_rapid_repeated_reversals(period):
    a = 2*np.cos(2*np.pi*np.arange(40)/period)
    result = oscillation(np.deg2rad(np.c_[np.zeros(len(a)), a]), ["knee", "ankle"])
    assert result["failed"] and result["joint"] == "ankle"
    assert result["start_s"] == 0
    assert result["peak_deg"] == pytest.approx(4.)
    assert .6 < result["seconds"] < .81


def test_burst_after_quiet_hold_is_localized_and_not_counted_twice():
    result = measure([0]*50+[3, 0, 3, 0, 3, 0, 3, 0]+[0]*80)
    assert result["failed"] and result["start_s"] == .98
    assert result["seconds"] == .16


def test_plateaus_do_not_hide_reversals():
    assert measure([0, 2, 2, 0, 0, 2, 2, 0])["failed"]


def test_invalid_sample_fails_loudly():
    with pytest.raises(ValueError):
        measure([0, np.nan, 0])


def test_completion_requires_a_long_enough_hold():
    assert not settled(*[np.zeros(99)]*3)
    assert settled(*[np.zeros(100)]*3)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_settling_checks_joint_torso_and_drift_separately(axis):
    values = np.zeros((3, 150))
    values[axis, :50] = 2
    assert settled(*values)
    values[axis, -6:] = 2
    assert not settled(*values)


@pytest.mark.parametrize("state", ["somersault", "reverse_somersault", "getup", "sitting"])
def test_intentional_floor_contact(state):
    monitor = ContactMonitor(.02)
    for _ in range(25):
        assert monitor.update(state, state, True, False) is None


@pytest.mark.parametrize("state", ["stand", "walk", "fours_up", "somersault", "reverse_somersault"])
def test_rescue_cannot_erase_a_fall(state):
    assert ContactMonitor(.02).update(state, "getup", False, False) == "unexpected getup"


def test_head_contact_even_when_sitting_and_debounce():
    m = ContactMonitor(.02)
    for hit in [True, True, False, True, True]:
        assert m.update("sitting", "sitting", True, hit) is None
    assert m.update("sitting", "sitting", True, True)


def test_static_hold_draws_power_even_with_no_shaft_work():
    tau = np.full((500, 2), HD1910_M6["kt"])
    v = np.zeros_like(tau)
    assert effort(tau, v, .002)["work_j"] == 0.
    demand = motor_demand(tau, v, .002, 7.4)
    assert demand["energy_j"] == pytest.approx(2*HD1910_M6["R"])
    assert demand["peak_a"] == pytest.approx(demand["energy_j"]/7.4)


def test_demand_reconstructs_pwm_input_and_short_peak():
    v = np.zeros((20, 2))
    v[1] = [1., -2.]
    goal = np.zeros_like(v)
    goal[1] = [1., -1.]
    tau = motor_torque(np, goal, 0., v, 36.8, 7.4, kd=.03)
    demand = motor_demand(tau, v, .002, 7.4)
    expected = .97 * np.abs(tau[1]).sum()/HD1910_M6["kt"]
    assert demand["peak_a"] == pytest.approx(expected)
    assert demand["peak_20ms_a"] == pytest.approx(expected/10)
    assert demand["energy_j"] == pytest.approx(7.4*expected*.002)


def test_regeneration_does_not_cancel_neighbor():
    tau, velocity = np.array([[.1, .1]]), np.array([[5., -5.]])
    assert effort(tau, velocity, .002)["work_j"] == pytest.approx(.001)
    assert motor_demand(tau, velocity, .002, 7.4)["mean_w"] > .5


def example(seed, completed, energy):
    return dict(task="somersault", seed=seed, terrain="flat", delay_ms=12, push=0., duration=10.,
                completed=completed, fall=None if completed else "unexpected getup", quiet=completed,
                motion=dict(failed=False, peak_deg=0.), command=dict(failed=False, peak_deg=0.),
                passed=completed, demand=dict(energy_j=energy, peak_a=10., peak_20ms_a=8.))


def test_comparison_rejects_mismatched_trials_and_duplicates():
    from scripts.compare_stability import compare
    r = example(3, True, 50)
    for other in ([], [r, r], [dict(r, seed=4)], [dict(r, delay_ms=16)], [dict(r, push=.1)]):
        with pytest.raises(ValueError):
            compare([r], other)


def test_shortened_fall_cannot_earn_an_energy_gain():
    from scripts.compare_stability import compare
    old = [example(1, True, 10), example(2, True, 100)]
    new = [example(1, True, 11), example(2, False, 2)]
    result = compare(old, new)["somersault"]
    assert result["matched_completions"] == 1
    assert result["original"]["energy_j"] == 10 and result["candidate"]["energy_j"] == 11
    assert result["new_falls"] and result["lost_completions"]
    assert "energy_j" in result["regressions"]


def test_slowdown_is_opt_in_and_counts_extra_stopping_distance():
    from scripts.eval_stability import schedule
    from scripts.compare_stability import compare
    direct, duration = schedule("run", 1, 10, .45)
    ramp, end = schedule("run", 1, 10, .45, .3)
    assert duration == end and len(direct) == 2 and len(ramp) == 17
    assert ramp[-1][0] == pytest.approx(10.3) and ramp[-1][2] == [0., 0., 0.]
    assert np.all(np.diff([cmd[0] for _, _, cmd in ramp]) < 0.)
    a = dict(example(3, True, 20), task="run", run_speed=.45, stop_m=.2)
    b = dict(a, stop_m=.3)
    assert "stop_m" in compare([a], [b])["run"]["regressions"]
    with pytest.raises(ValueError):
        compare([a], [dict(b, run_speed=.55)])


def test_scenario_matrix_triples_every_existing_condition_then_adds_the_new_surfaces():
    from scripts.eval_stability import BODY, SKATE, DELAYS, scenarios
    from mico.stand_balance import STAND
    suite = list(scenarios())
    trials = [r for r in suite if r[0] not in STAND]
    assert len(suite) == len(set(suite)) == 2340
    assert len(trials) == len(set(trials)) == 1740
    assert len(set((t, f, d, s) for t, f, d, s, _ in trials)) == len(trials)
    original = list(scenarios(BODY+SKATE, ("flat", "rough"), seeds=2))
    assert len(original) == 310 and set(original) <= set(trials)
    assert len([r for r in trials if r[1] in ("flat", "rough")]) == 3*len(original)
    for t, f, d, *_ in original:
        assert len([r for r in trials if r[:3] == (t,f,d)]) == 6
    assert all(f=="flat" for t,f,*_ in trials if t in SKATE)
    for task in BODY+("avoid",):
        for floor in (("obstacles",) if task=="avoid" else ("soft", "obstacles")):
            for delay in DELAYS:
                pushes = [p for t,f,d,s,p in trials if (t,f,d)==(task,floor,delay)]
                assert len(pushes) == 6 and set(pushes) == {0., .1, -.1}


def test_stationary_upright_collision_is_a_regression():
    from scripts.compare_stability import compare
    before = dict(example(4, True, 10), task="avoid", terrain="obstacles", collision_s=None)
    after = dict(before, collision_s=3.12, completed=False, passed=False)
    summary = compare([before], [after])["avoid"]
    assert summary["candidate"]["collisions"] == 1
    assert "collisions" in summary["regressions"]
