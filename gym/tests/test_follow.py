"""A [target] task (tasks/follow-target.toml): the policy is shown the spot while the camera has it in view (and the
command worked out from it, with `show_command`); the command the rewards track walks forward after the spot; the spot leads in training; and the evaluation
tells a policy that follows from one that stands."""

import numpy as np
import pytest

from robogym.evaluate import evaluate_task
from robogym.robot import load_robot
from robogym.tasks import Env, load_task, observation_layout


@pytest.fixture(scope="module")
def robot(crab_mini):
    return load_robot(crab_mini, n_variants=2)


def test_the_spot_is_seen_in_view_and_the_command_follows_it(robot):
    task = load_task("follow-target")
    layout = observation_layout(robot, task)
    assert layout[-1] == ["target_in_heading_frame_heights", 2]
    env = Env(robot, task, 5, seed=1, evaluate=True, auto_reset=False)
    env.reset_to(np.tile(robot.settled_qpos, (5, 1)))
    h, n = robot.home_height, robot.n
    spots = np.array([[4 * h, 0.0], [3 * h, 2 * h], [0.0, 4 * h], [-4 * h, 0.0], [0.5 * h, 0.0]])
    env.set_target(spots)                              # ahead, ahead and left, beside, behind, closer than `keep`
    obs = env.observe()
    cmd_at = 6 + 3 * n
    shown = np.asarray(env.command) / env.cmd_scale_np                                # `show_command`: the worked-out
    assert np.allclose(obs[:, cmd_at:cmd_at + 3], shown, atol=1e-5)                   # command is an input too
    hidden = Env(robot, dict(task, target=dict(task["target"], show_command=False)), 5, seed=1, evaluate=True,
                 auto_reset=False)
    hidden.reset_to(np.tile(robot.settled_qpos, (5, 1)))
    hidden.set_target(spots)
    assert np.allclose(hidden.observe()[:, cmd_at:cmd_at + 3], 0.0)                   # without it they read zero
    hidden.close()
    assert np.allclose(obs[[0, 1, 4], -2:], spots[[0, 1, 4]] / h, atol=0.05)          # in view (home faces +x)
    assert np.allclose(obs[[2, 3], -2:], 0.0)                                         # out of the camera's view
    c = np.asarray(env.command)
    assert c[0, 0] > 0 and abs(c[0, 2]) < 0.05                                        # ahead: forward
    assert c[1, 0] > 0 and c[1, 2] > 0                                                # ahead and left: and turning left
    assert np.allclose(c[:, 1], 0.0)                                                  # never sideways
    assert np.allclose(c[[2, 3, 4]], 0.0)                                             # unseen, or close enough: stand
    assert (c >= env.cmd_lo_np - 1e-9).all() and (c <= env.cmd_hi_np + 1e-9).all()
    env.close()


def test_the_spot_leads_in_training_only(robot):
    task = load_task("follow-target")
    h = robot.home_height
    for evaluate, moves in ((False, True), (True, False)):
        env = Env(robot, task, 64, seed=3, evaluate=evaluate)
        env.reset()
        first = np.asarray(env.spot_xy).copy()
        base = np.asarray(env.sim.base_pos)[:, :2].copy()
        start = np.linalg.norm(first - base, axis=1) / h
        assert (start > 1.4).all() and (start < 4.1).all()
        assert (np.abs(np.asarray(env._spot_from_base()[3])) < np.radians(31)).all()  # within the cone, dead ahead
        for _ in range(int(6.0 / robot.dt)):
            env.step(np.zeros((64, robot.n)))
        gone = np.linalg.norm(np.asarray(env.spot_xy) - first, axis=1)
        assert (gone.max() > 1e-6) == moves
        if moves:                                      # the robot stands: the spot waits `far` heights off, no further
            far = np.linalg.norm(np.asarray(env.spot_xy) - np.asarray(env.sim.base_pos)[:, :2], axis=1) / h
            assert far.max() < task["target"]["far"] + 0.2
        env.close()


def test_the_evaluation_fails_a_policy_that_stands(robot):
    task = dict(load_task("follow-target"),
                evaluate_follow=dict(seconds=4.0, worlds=1, start=2.5, paths={"straight": [1.0, 0.0, 0.0]}))
    report = evaluate_task(robot, task, lambda obs: np.zeros((len(obs), robot.n)))
    assert report["kind"] == "follow" and report["followed"] == 0.0
    assert report["cases"][0]["end_gap_h"] == pytest.approx(task["target"]["far"], abs=0.3)
    assert report["cases"][0]["path_share"] < 0.8      # the spot had to wait for it
