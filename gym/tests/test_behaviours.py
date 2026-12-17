"""The five behaviour tasks' machinery, on crab-mini (the HD-1910 crab's joint and body names): getting up from lying
on the back or a side (start banks, the getup terms), a task's own standing pose and contact groups (claws held up),
terrain (the height field, starts on it, heights against it, the per-band evaluation), an object to reach and grasp
(its placement, the observation, the reach and pinch terms, the evaluation), and style moves (the move input, the
style evaluation). Every task in gym/tasks loads and builds an environment for the robots it suits."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from robogym import starts
from robogym.evaluate import evaluate, evaluate_reach, evaluate_skill, evaluate_style, evaluate_terrain, evaluate_task
from robogym.robot import ROOT, load_robot
from robogym.scene import Terrain
from robogym.tasks import TERMS, Env, load_task, observation_layout
from robogym.xp import NumpyXP

ZERO = None


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    """Pose banks go to a folder of the test's own."""
    monkeypatch.setattr(starts, "CACHE", tmp_path / "cache")


@pytest.fixture(scope="module")
def robot(crab_mini):
    return load_robot(crab_mini, n_variants=2)


def zero(robot):
    return lambda obs: np.zeros((len(obs), robot.n), np.float32)


def up_of(qpos, b):
    x, y = qpos[:, b + 4], qpos[:, b + 5]
    return 1.0 - 2.0 * (x * x + y * y)


# ---------------------------------------------------------------------------------------------- getting up
def test_lying_banks_lie_the_way_they_are_named(robot):
    b = robot.base_qpos
    back = starts.make_lying(robot, "back", n=8, batch=32)
    assert back.shape == (8, robot.model.nq) and (up_of(back, b) < -0.6).all()
    left = starts.make_lying(robot, "side_left", n=8, batch=32)
    w, x, y, z = (left[:, b + k] for k in range(3, 7))
    assert (2 * (y * z + w * x) < -0.6).all()                  # the base's left axis points down
    assert np.allclose(back[:, b:b + 2], 0.0)


def test_getup_terms_count_how_far_along_it_is(robot):
    task = load_task("getup")
    task["start"]["bank_size"] = 8
    env = Env(robot, task, 2, seed=0, evaluate=True)
    env.reset()
    for _ in range(10):
        env.step(np.zeros((2, robot.n)))
    standing = {k: TERMS[k](env) for k in ("upright", "rise", "home_pose", "stood")}
    assert standing["upright"] == pytest.approx(1.0, abs=0.01) and standing["rise"] == pytest.approx(1.0, abs=0.05)
    assert (standing["home_pose"] > 0.9).all() and (standing["stood"] == 1.0).all()
    back = starts.make_lying(robot, "back", n=2, batch=32)
    env.reset_to(back)
    env.step(np.zeros((2, robot.n)))
    assert (TERMS["upright"](env) < -0.6).all() and (TERMS["rise"](env) == 0).all()
    assert (TERMS["home_pose"](env) == 0).all() and (TERMS["stood"](env) == 0).all()
    env.close()


def test_getup_trains_from_lying_and_is_judged_from_each_start(robot):
    task = load_task("getup")
    task["start"]["bank_size"] = 8
    for case in task["evaluate"]["case"]:
        case["worlds"] = 2
    env = Env(robot, task, 32, seed=1)
    env.reset()
    up = up_of(env.sim.qpos, robot.base_qpos)
    assert (up < -0.6).any() and (up > 0.9).any()             # on its back and standing among the starts
    env.close()
    report = evaluate_skill(robot, task, zero(robot), seconds=1.0)
    assert [c["start"] for c in report["cases"]] == ["back", "side_left", "side_right", "fallen"]
    assert report["cases"][0]["success_rate"] == 0.0           # doing nothing, it stays on its back
    assert "worst_rms_over_rated" in report


# ---------------------------------------------------------------------------------------------- a task's own pose
def test_task_home_moves_the_action_centre_the_observation_and_the_start(robot):
    task = load_task("walk-claws-up")
    env = Env(robot, task, 2, seed=0, evaluate=True)
    k = robot.joints.index("LF_J1_joint")
    assert env.home_np[k] == pytest.approx(-0.6) and robot.home[k] != pytest.approx(-0.6)
    obs = env.reset()
    n = robot.n
    assert np.abs(obs[:, 6:6 + n]).max() < 0.05                # starts in the task's pose: joint inputs about it
    for _ in range(5):
        env.step(np.zeros((2, n)))
    assert np.abs(env.sim.joint_pos[:, k] - env.home_np[k]).max() < 0.1
    assert env.robot.contacts["arms"].stop - env.robot.contacts["arms"].start == 2
    env.close()


def test_arm_contact_ends_a_claws_up_episode_and_lifted_terms_measure_the_pads(robot):
    task = load_task("walk-claws-up")
    env = Env(robot, task, 2, seed=0, evaluate=True)
    env.reset()
    env.step(np.zeros((2, robot.n)))
    lifted = env.lifted_feet
    assert [robot.feet[i] for i in lifted] == ["LF_claw_pad", "RF_claw_pad"]
    assert (TERMS["lifted_contact"](env) == 0).all() and (TERMS["lifted_height"](env) > 0.5).all()
    a = np.zeros((2, robot.n))
    for j, v in (("LF_J1_joint", 4), ("RF_J1_joint", 4), ("LF_J2_joint", -4), ("RF_J2_joint", 4)):
        a[:, robot.joints.index(j)] = v                         # arms driven down into the floor
    ended = False
    for _ in range(60):
        _, _, term, _ = env.step(a)
        ended |= bool(term.any())
    assert ended
    env.close()
    # still_feet counts the gait feet only: with the claws up, standing on the legs' toes costs nothing
    env = Env(robot, task, 1, seed=0, evaluate=True)
    env.reset()
    env.set_commands([[0.0, 0.0, 0.0]])
    env.step(np.zeros((1, robot.n)))
    env.contact[:] = [[True, True, False, True, True, False]]
    assert TERMS["still_feet"](env)[0] == 0.0
    env.close()


# ---------------------------------------------------------------------------------------------- terrain
def test_terrain_heights_match_the_height_field_mujoco_collides_with():
    cfg = {"length": 2.0, "cell": 0.02, "seed": 3, "band": [
        {"kind": "rough", "width": 0.8, "amplitude": 0.02}, {"kind": "steps", "width": 0.8, "risers": [0.01, 0.02]},
        {"kind": "ramp", "width": 0.8, "slope_deg": 15.0, "rise": 0.05, "flat": 0.2}]}
    T = Terrain(cfg)
    assert T.heights.min() == 0.0 and T.top == pytest.approx(T.heights.max())
    spec = mujoco.MjSpec()
    floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    T.add_to(spec, floor)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pts = np.random.default_rng(0).uniform([-0.95, -1.15], [0.95, 1.15], (100, 2))
    gid = np.zeros(1, np.int32)
    ray = np.array([1.0 - mujoco.mj_ray(m, d, np.array([x, y, 1.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)
                    for x, y in pts])
    assert np.abs(ray - T.height_at(NumpyXP(), pts)).max() < 0.002     # bilinear against MuJoCo's triangles


def test_terrain_starts_on_the_ground_and_heights_are_measured_from_it(robot):
    task = load_task("walk-terrain")
    env = Env(robot, task, 32, seed=0)
    env.reset()
    for _ in range(25):
        env.step(np.zeros((32, robot.n)))
    assert env.terrain is not None and (env.ground > 0.005).any()      # some start on raised ground
    assert np.abs(env.base_z - robot.home_height).max() < 0.4 * robot.home_height
    assert not env.terminated.any()
    flat = Env(robot, load_task("walk-v4"), 2, seed=0)
    assert flat.terrain is None and flat.robot is robot and (flat.base_z == flat.sim.base_pos[:, 2]).all()
    flat.close(), env.close()
    report = evaluate_terrain(robot, task, zero(robot), seconds=2.0, worlds=2)
    bands = [b["name"] for b in task["terrain"]["band"]]
    assert [c["band"] for c in report["commands"]] == [b for b in bands for _ in task["evaluate_terrain"]["commands"]]
    ramp = next(c for c in report["commands"] if c["kind"] == "ramp")
    assert ramp["band_top_m"] == pytest.approx(0.06, abs=0.002) and ramp["reached_top"] == 0.0
    assert report["kind"] == "terrain" and "worst_rms_over_rated" in report


# ---------------------------------------------------------------------------------------------- reach and grasp
def test_the_object_is_placed_beside_the_robot_and_seen_from_its_base(robot):
    task = load_task("reach-grasp")
    env = Env(robot, task, 16, seed=0)
    obs = env.reset()
    o, b, n0 = env.object, env.robot.base_qpos, robot.model.nq
    assert env.robot.model.nq == n0 + 7 and env.obs_dim == obs.shape[1]
    assert observation_layout(robot, task)[-1] == ["object_in_base_frame_heights", 3]
    rel = obs[:, -3:] * robot.home_height                      # the object from the base, in the base's frame
    assert (rel[:, 0] > o.x[0] - 0.01).all() and (rel[:, 0] < o.x[1] + 0.01).all()
    assert (np.abs(rel[:, 1]) > o.y[0] - 0.01).all() and (np.abs(rel[:, 1]) < o.y[1] + 0.01).all()
    assert (rel[:, 1] > 0).any() and (rel[:, 1] < 0).any()     # both sides
    env.step(np.zeros((16, robot.n)))
    d = np.linalg.norm(env.grasp_pos - env.object_pos[:, None], axis=2).min(1)
    far, near = task["params"]["reach_far"], task["params"]["reach_near"]   # the task's (stage 2: near 3 cm)
    assert np.allclose(TERMS["reach"](env), 0.5 * np.exp(-d ** 2 / far ** 2) + 0.5 * np.exp(-d ** 2 / near ** 2))
    assert (TERMS["pinch"](env) == 0).all() and (TERMS["lift_object"](env) == 0).all()
    env.close()


def test_pinch_needs_the_finger_pressing_with_the_object_between_the_jaws(robot):
    task = load_task("reach-grasp")
    env = Env(robot, task, 2, seed=0, evaluate=True)
    env.reset()
    env.step(np.zeros((2, robot.n)))
    env.object_pos = env.grasp_pos[:, 0].copy()                # the object at the left claw's grasp point
    env.finger_touch = np.array([[0.0, 0.0], [0.5, 0.0]])      # ... the left finger pressing in world 1 only
    assert TERMS["pinch"](env).tolist() == [0.0, 1.0]
    env.object_rest_z = float(env.object_pos[:, 2].min()) - 0.03     # as if lifted 3 cm off the floor, so held
    assert TERMS["lift_object"](env).tolist() == [0.0, 1.0]
    env.close()
    report = evaluate_reach(robot, task, zero(robot), seconds=0.5, worlds=4)
    assert [c["label"] for c in report["cases"]] == ["left", "right"] and report["cases"][0]["grasped"] == 0.0
    assert report["kind"] == "reach" and "worst_rms_over_rated" in report


# ---------------------------------------------------------------------------------------------- style moves
def test_moves_follow_the_move_input(robot):
    task = load_task("expressive")
    env = Env(robot, task, 2, seed=0, evaluate=True)
    assert observation_layout(robot, task)[-1] == ["move_index", 1] and env.move_names == ["wave", "dance"]
    obs = env.reset()
    env.set_move([0, 1])
    k = robot.joints.index("LF_J1_joint")
    refs = []
    for _ in range(50):                                         # a second: one beat of the 1 Hz clock
        obs, _, _, _ = env.step(np.zeros((2, robot.n)))
        refs.append(env.style_ref[:, k] - env.home_np[k])
    refs = np.array(refs)
    assert obs[:, -1].tolist() == [0.0, 1.0]
    assert np.allclose(refs[:, 0], 0.5)                         # the wave holds the left arm up
    assert refs[:, 1].max() - refs[:, 1].min() > 0.3           # the dance swings it
    env.close()
    report = evaluate_style(robot, task, zero(robot), seconds=2.0, worlds=2)
    assert [c["label"] for c in report["cases"]] == ["wave", "dance"]
    assert all(c["swing_share"] > 0.3 for c in report["cases"]) and "worst_rms_over_rated" in report


# ---------------------------------------------------------------------------------------------- every task
@pytest.mark.parametrize("name", ["getup", "walk-claws-up", "walk-terrain", "reach-grasp", "expressive"])
def test_behaviour_tasks_build_and_step(robot, name):
    task = load_task(name)
    if "start" in task:
        task["start"]["bank_size"] = 8
    env = Env(robot, task, 4, seed=0)
    obs = env.reset()
    assert obs.shape == (4, env.obs_dim)
    for _ in range(3):
        obs, rew, term, trunc = env.step(np.random.default_rng(0).normal(0, 0.5, (4, robot.n)))
    assert np.isfinite(rew).all() and np.isfinite(obs).all()
    stats = env.pop_stats()
    assert all(f"term/{k}" in stats for k in task["rewards"])
    env.close()


def test_evaluate_task_picks_the_evaluation_that_suits_the_task(robot):
    walk = evaluate_task(robot, load_task("walk-v4"), zero(robot), seconds=1.6, quick=True)
    assert "kind" not in walk and walk["commands"][0]["label"] == "stand" and "feet_duty" in walk["commands"][0]


def test_a_run_resumes_from_another_tasks_policy(crab_mini, tmp_path):
    """walk-terrain fine-tunes the flat walk: a resume starts with value-only updates (no actor gradient to log)."""
    from robogym.ppo import TrainConfig, train

    first = tmp_path / "flat"
    train(TrainConfig(robot=crab_mini, task="walk-v4-still", run=str(first), n_worlds=16, iterations=1,
                      eval_every=100, clips=False, stream_worlds=0))
    second = tmp_path / "terrain"
    train(TrainConfig(robot=crab_mini, task="walk-terrain", run=str(second), n_worlds=16, iterations=2,
                      eval_every=100, clips=False, stream_worlds=0, resume=str(first / "model.pt")))
    history = json.loads((second / "history.json").read_text())
    assert len(history) == 2 and history[0]["grad_actor"] == 0.0 and history[0]["grad_critic"] > 0


def test_a_robot_is_offered_only_the_tasks_whose_joints_and_bodies_it_has(robot):
    from robogym.tasks import unmet_needs

    crab = {"joints": set(robot.joints), "bodies": {robot.model.body(b).name for b in range(robot.model.nbody)}}
    biped = {"joints": {"left_hip_pitch", "neck_yaw"}, "bodies": {"torso"}}
    for name in ("getup", "walk-claws-up", "walk-terrain", "reach-grasp", "expressive"):
        assert unmet_needs(load_task(name), {}, set(), crab) == [], name
    assert "joint 'LF_J1_joint'" in unmet_needs(load_task("walk-claws-up"), {}, set(), biped)
    assert "body 'LF_palm_link'" in unmet_needs(load_task("reach-grasp"), {}, set(), biped)
    assert unmet_needs(load_task("walk-biped-style"), {}, set(), crab)            # Mico's arms, neck and tail
    assert unmet_needs(load_task("getup"), {}, set(), biped) == []               # any robot gets up


def test_claw_open_pays_for_opening_the_nearest_claw_near_the_object(robot):
    task = load_task("reach-grasp")
    task["rewards"]["claw_open"] = 0.5
    task["params"]["finger_joints"] = ["LF_J4_joint", "RF_J4_joint"]
    env = Env(robot, task, 2, seed=0, evaluate=True)
    env.reset()
    env.step(np.zeros((2, robot.n)))
    k = robot.joints.index("LF_J4_joint")
    env.object_pos = env.grasp_pos[:, 0].copy() + np.array([0.0, 0.0, 0.03])      # 3 cm off the left grasp point
    env.finger_touch = np.zeros((2, 2))
    closed = TERMS["claw_open"](env)
    env.sim.qpos[1, robot.qpos_adr[k]] = -0.5                    # world 1 opens its left finger
    opened = TERMS["claw_open"](env)
    assert closed[1] < 0.05 and opened[1] == pytest.approx(np.exp(-0.03 ** 2 / 0.05 ** 2), rel=0.05)
    env.close()


def test_a_live_getup_session_starts_lying_from_each_case_in_turn(robot):
    """Robot Studio's live drive of a get-up policy: standing (an evaluation world's start) leaves it nothing to do,
    so each reset puts it down as the next evaluation case does (back, left, right, fallen)."""
    from robogym.studio_adapter import LiveEnv
    task = load_task("getup")
    task["start"]["bank_size"] = 8
    for case in task["evaluate"]["case"]:
        case["worlds"] = 2
    live = LiveEnv(robot, task, randomize=False)
    ups = []
    for _ in range(4):
        live.reset()
        ups.append(float(up_of(live.env.sim.qpos, robot.base_qpos)[0]))
    assert ups[0] < -0.6                                       # first on its back
    assert all(u < 0.5 for u in ups)                           # never standing
    walk = LiveEnv(robot, load_task("walk-v4"), randomize=False)
    walk.reset()
    assert float(up_of(walk.env.sim.qpos, robot.base_qpos)[0]) > 0.9   # a walk still starts standing
