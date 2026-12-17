"""Standing still: the still_* terms count only while told to stand, a [curriculum] ramps a term's weight through
training, and `stillness` tells a robot that stands still from one that shuffles."""

import numpy as np
import pytest

from robogym.evaluate import stillness
from robogym.robot import load_robot
from robogym.tasks import TERMS, Env, load_task

STILL = ("still_joints", "still_base", "still_feet", "still_action")


@pytest.fixture(scope="module")
def robot(crab_mini):
    return load_robot(crab_mini, n_variants=2)


def test_still_terms_count_only_while_told_to_stand(robot):
    task = load_task("walk-v4-still")
    env = Env(robot, task, 8, seed=2, evaluate=True)
    env.reset()
    walk = np.array([[1.0, 0, 0]] * 4 + [[0, 0, 0]] * 4)
    rng = np.random.default_rng(1)
    seen = {k: np.zeros(8) for k in STILL}
    for _ in range(40):                                 # everyone shaken the same way: only the command differs
        env.set_commands(walk)
        env.step(np.tile(rng.normal(0, 1.0, robot.n), (8, 1)))
        for k in STILL:
            seen[k] += TERMS[k](env)
    for k in STILL:
        assert (seen[k][:4] == 0).all(), k              # walking: not counted
        assert (seen[k][4:] > 0).all(), k               # standing and moving: counted
    env.close()

    env = Env(robot, task, 4, seed=2, evaluate=True)    # held at the standing pose, standing still costs ~nothing
    env.reset()
    env.set_commands(np.zeros((4, 3)))
    for _ in range(50):
        env.step(np.zeros((4, robot.n)))
    assert TERMS["still_joints"](env).max() < 0.01 and TERMS["still_feet"](env).max() < 0.2
    assert TERMS["still_action"](env).max() == 0.0
    env.close()


def test_curriculum_ramps_a_weight_through_training(robot, tmp_path):
    task = load_task("walk-v4-still")
    start, end, floor = task["curriculum"]["still_joints"]
    env = Env(robot, task, 4, seed=0)
    assert env.weight_share("still_joints") == 1.0      # outside training: the full weight
    assert env.weight_share("pose") == 1.0              # a term without a ramp
    for progress, want in ((0.0, floor), (start, floor), ((start + end) / 2, (1 + floor) / 2), (end, 1.0), (1.0, 1.0)):
        env.training_progress = progress
        assert env.weight_share("still_joints") == pytest.approx(want)
    assert env.pop_stats()["curriculum/still_joints"] == 1.0
    env.close()

    # the reward uses the share: two identical worlds, one early in training, one at the end
    early, late = Env(robot, task, 4, seed=5), Env(robot, task, 4, seed=5)
    early.training_progress, late.training_progress = 0.0, 1.0
    early.reset(), late.reset()
    for e in (early, late):
        e.command[:] = 0.0                              # standing: the still_* terms count
        e.cmd_timer[:] = 1e9
    rng = np.random.default_rng(3)
    for _ in range(10):
        a = rng.normal(0, 0.5, (4, robot.n))
        _, r_early, _, _ = early.step(a)
        _, r_late, _, _ = late.step(a)
        cost = sum(task["rewards"][k] * TERMS[k](late) for k in STILL)
        assert r_late - r_early == pytest.approx((1 - floor) * cost, rel=1e-6, abs=1e-9)
    early.close(), late.close()

    bad = tmp_path / "bad.toml"
    bad.write_text('name = "bad"\n[rewards]\nalive = 1.0\n[curriculum]\npose = [0.1, 0.5]\n')
    with pytest.raises(ValueError, match="pose"):
        Env(robot, load_task(str(bad)), 2)
    bad.write_text('name = "bad"\n[rewards]\nalive = 1.0\n[curriculum]\nalive = [0.6, 0.5]\n')
    with pytest.raises(ValueError, match="start <= end"):
        Env(robot, load_task(str(bad)), 2)


def test_stillness_tells_standing_still_from_shuffling(robot):
    task = load_task("walk-v4-still")
    rng = np.random.default_rng(0)
    still = stillness(robot, task, lambda obs: np.zeros((len(obs), robot.n), np.float32), seconds=3.0, worlds=2,
                      walk_s=1.0)
    shaky = stillness(robot, task, lambda obs: rng.normal(0, 1.5, (len(obs), robot.n)).astype(np.float32),
                      seconds=3.0, worlds=2, walk_s=1.0)
    assert [c["label"] for c in still["cases"]] == ["stand", "stop", "walk"]
    s, j = still["cases"][0], shaky["cases"][0]
    assert s["window_s"] == pytest.approx(1.5, abs=0.03) and s["falls"] == 0
    assert s["joint_speed_rms_rad_s"] < 0.05 and s["drift_m"] < 0.005 and s["touchdowns_per_s"] < 1.0
    assert j["joint_speed_rms_rad_s"] > 10 * s["joint_speed_rms_rad_s"]
    assert j["action_rate_rms"] > 0.1 and s["action_rate_rms"] == 0.0
