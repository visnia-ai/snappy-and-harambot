"""The Pi runtime's push response and rise hold (hardware/harambot_runtime/shove.py) against the simulator's own."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mico import hardware_control, stand_catch  # noqa: F401  (hardware_control puts the runtime on the path)
from mico.env import ACT_JOINTS, stress_tuned
from mico.skills import RUN_PUSH_SPEED, SkillController
from mico.stand_catch import StandCatch
from harambot_runtime import shove
from test_fitted_options import actor, fitted, pushed

UPRIGHT = np.array([0., 0., -1.])


def test_the_runtime_has_the_simulators_numbers_and_templates():
    tuned = stress_tuned()
    assert shove.PUSH_WALK == tuned["stand_push_walk"] and shove.BRACE_RATE == tuned["stand_brace_rate"]
    assert shove.STAND_CROUCH == tuned["stand_crouch"]
    assert shove.RUN_PUSH_SPEED == RUN_PUSH_SPEED and shove.ROLL_SCALE == stand_catch.ROLL_SCALE
    assert {(state, part, band) for state, parts, band in shove.RISE_HOLD for part in parts} == set(tuned["state_hold"])
    graded = json.loads(Path(stand_catch.__file__).with_name("stand_catch_graded.json").read_text())["templates"]
    copied = json.loads(Path(shove.__file__).with_name("shove_templates.json").read_text())
    assert all(copied[key] == graded[key] for key in ("strength", "bearing", "rates"))


def test_the_runtime_reads_the_shoves_the_simulators_detector_reads():
    rng = np.random.default_rng(0)
    catch, reader = StandCatch(graded=True), shove.ShoveReader()
    catch.WEAKEST = catch.FULL = np.inf  # read only: no motion starts
    reads = 0
    for _ in range(300):
        quiet = rng.integers(0, 14)
        burst = rng.normal(0., rng.choice([.1, .5, 2.]), (rng.integers(1, 6), 2))
        for pitch, roll in [*np.zeros((quiet, 2)), *burst]:
            gyro, before = np.array([pitch, roll, 0.]), catch.reads
            catch.update(gyro, UPRIGHT, True)
            read = reader.update(gyro, UPRIGHT, True)
            assert (read is not None) == (catch.reads != before)
            if read is not None:
                assert read == catch.read
                reads += 1
    assert reads > 50
    reader.update(np.array([1., 0., 0.]), UPRIGHT, False)
    assert reader.samples is None and reader.quiet == 0  # anything but a neutral Stand starts over


class Runtime:
    """The parts of harambot_runtime.controller.Controller that PushWalk uses, with the simulator's ranges."""

    def __init__(self, sim):
        self.tasks = {name: SimpleNamespace(vx_range=cfg.vx_range, vy_range=cfg.vy_range, phase=0.)
                      for name, cfg in sim.configs.items() if name in sim.policies}
        self.state, self.command, self.run_stopping = "stand", np.zeros(3), False

    @property
    def current(self):
        return self.tasks["run" if self.state == "run" else "walk"]

    def set_command(self, command):
        self.command = np.array(command, dtype=float)
        if not np.any(np.abs(self.command) > 1e-3):
            self.state = "stand"
        elif self.command[0] > .3 and "run" in self.tasks:
            run = self.tasks["run"]
            self.command[:2] = np.clip(self.command[:2], *zip(run.vx_range, run.vy_range))
            self.state = "run"
        else:
            self.command[0] = np.clip(self.command[0], *self.tasks["walk"].vx_range)
            self.state = "walk"


@pytest.mark.parametrize("policies", [("walk",), ("walk", "run")])
def test_the_runtime_gives_the_simulators_command_for_every_shove(policies):
    env = fitted(**{key: stress_tuned()[key] for key in ("catch_graded", "catch_weakest", "stand_push_walk")})
    try:
        sim = SkillController(env, {name: actor() for name in policies})
        for strength in (.2, .3, .35, .4, .45, .5, .8, 1.2):
            for bearing in (0., 15., 45., 90., 135., 165., 180., -30., -90., -150.):
                wanted, state, phase = pushed(env, sim, strength, bearing), sim.state, env.phase
                ctl, walker = Runtime(sim), shove.PushWalk(env.dt, reader=SimpleNamespace(
                    update=lambda *_: (strength, bearing), reset=lambda: None))
                assert walker.step(ctl, np.zeros(3), UPRIGHT, True) is False
                np.testing.assert_allclose(ctl.command, wanted, atol=1e-12)
                assert ctl.state == state
                if wanted.any():
                    assert ctl.current.phase == phase and walker.stepping is not None
    finally:
        env.close()


def test_the_runtime_walk_ends_like_the_simulators_and_leaves_a_series_alone():
    reads = iter([(.4, 0.), (.4, 0.), (.5, 0.)])
    walker = shove.PushWalk(.02, reader=SimpleNamespace(update=lambda *_: next(reads), reset=lambda: None))
    ctl = Runtime(SimpleNamespace(configs=dict(walk=SimpleNamespace(vx_range=(-.1, .25), vy_range=(-.08, .08)),
                                                run=SimpleNamespace(vx_range=(0., .65), vy_range=(0., 0.))),
                                  policies=("walk", "run")))
    turning, calm = np.array([.5, 0., 0.]), np.zeros(3)
    walker.time = 10.
    walker.step(ctl, calm, UPRIGHT, True)
    assert ctl.state == "walk"
    for _ in range(50):
        assert walker.step(ctl, turning, UPRIGHT, False) is False and ctl.state == "walk"  # past 0.6 s, still turning
    assert walker.step(ctl, calm, UPRIGHT, False) is True and ctl.state == "stand" and walker.rest == 30
    for _ in range(30):
        walker.rest = max(0, walker.rest - 1)
    walker.step(ctl, calm, UPRIGHT, True)  # 1 s after the last read: one of a series
    assert ctl.state == "stand" and not ctl.command.any()
    walker.time += 5.
    walker.step(ctl, calm, UPRIGHT, True)
    assert ctl.state == "run" and ctl.command[0] == pytest.approx(.4)
    for _ in range(29):
        assert walker.step(ctl, turning, UPRIGHT, False) is False and ctl.state == "run"
    walker.step(ctl, turning, UPRIGHT, False)  # a run gets its 0.6 s and no more
    assert not ctl.command.any() and walker.stepping is None
    walker.stepping, ctl.command = [0, np.array([.2, 0., 0.])], np.array([.1, 0., 0.])
    assert walker.step(ctl, calm, UPRIGHT, False) is False and walker.stepping is None  # the operator took over


def test_the_rise_hold_waits_out_small_reversals_of_leg_targets_in_fours_up_only():
    joints = [dict(name=name) for name in ACT_JOINTS]
    hold = shove.ReversalHold(joints)
    knee, yaw, arm = (ACT_JOINTS.index(name) for name in ("left_knee", "left_hip_yaw", "left_elbow"))
    zero = np.zeros(len(joints))
    up = zero + .02
    assert hold.apply("fours_up", zero, up) is not None and np.array_equal(hold.apply("fours_up", zero, up), up)
    back = up - .02  # a 0.02 rad reversal: under the 0.035 band
    written = hold.apply("fours_up", up, back)
    assert written[knee] == up[knee] and written[yaw] == back[yaw] and written[arm] == back[arm]
    assert hold.apply("fours_up", up, up - .05)[knee] == pytest.approx(up[knee] - .05)  # a larger one is written
    assert np.array_equal(hold.apply("stand", up, back), back) and np.array_equal(hold.apply(None, up, back), back)
    # The same rule as the simulator's fitted loop.
    rng, sim_heading, held_any = np.random.default_rng(1), zero.copy(), False
    hold, previous, band = shove.ReversalHold(joints), zero.copy(), shove.ReversalHold(joints).bands["fours_up"]
    for _ in range(400):
        target = previous + rng.normal(0., .03, len(joints))
        step = target - previous
        held = (step * sim_heading < 0.) & (np.abs(step) <= band)
        sim_heading = np.where(held | (step == 0.), sim_heading, np.sign(step))
        before, previous = previous, hold.apply("fours_up", previous, target)
        np.testing.assert_array_equal(previous, np.where(held, before, target))
        held_any |= held.any()
    assert held_any
