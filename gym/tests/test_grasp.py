"""An item handed over into a claw ([item], [stages]; tasks/grasp-carry.toml): the claw's pieces cut from its parts,
the collision bits that let the item meet only those, the person's hand (a mocap weld, on both CPU paths), the stage
reference and the walking commands' gate, the hand-over itself with no policy at all, its evaluation, and a resumed
network widened for the stage input. On crab-hd1910-hang, whose design must be built (its out/), else skipped."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from robogym import starts
from robogym.evaluate import evaluate_task
from robogym.ppo import ActorCritic, widen_inputs
from robogym.robot import ROOT, load_robot
from robogym.scene import BODY_BIT, ITEM_BIT, PARK, convex_pieces, scene_robot
from robogym.sim import BatchSim
from robogym.tasks import TERMS, Env, load_task, observation_layout

BUILT = (ROOT.parent / "robots/crab-hd1910-hang/out/mjcf/crab_hd1910.xml").exists()
needs_crab = pytest.mark.skipif(not BUILT, reason="crab-hd1910-hang is not built (robots/crab-hd1910-hang/out)")


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(starts, "CACHE", tmp_path / "cache")


@pytest.fixture(scope="module")
def crab():
    return load_robot("crab-hd1910-hang", n_variants=2)


def zero(robot):
    return lambda obs: np.zeros((len(obs), robot.n), np.float32)


# ---------------------------------------------------------------------------------------------- the claw's pieces
def box_mesh(lo, hi):
    """A closed box's 8 corners and 12 triangles."""
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def test_convex_pieces_cut_a_part_into_slabs_that_fill_it():
    v, f = box_mesh([0, 0, 0], [0.01, 0.05, 0.004])
    pieces = convex_pieces(v, f, axis=1, sign=1.0, start=0.02, slab=0.006)
    assert len(pieces) == 1 + 5                                     # up to 2 cm in one, then 6 mm slabs to 5 cm
    spans = sorted((p[:, 1].min(), p[:, 1].max()) for p in pieces)
    assert spans[0] == pytest.approx((0.0, 0.02))
    assert all(a == pytest.approx(b) for (_, b), (a, _) in zip(spans[:-1], spans[1:]))   # slabs meet, no gap
    assert spans[-1][1] == pytest.approx(0.05)
    for p in pieces:                                               # each slab spans the whole cross-section
        assert np.ptp(p[:, 0]) == pytest.approx(0.01) and np.ptp(p[:, 2]) == pytest.approx(0.004)
    flipped = convex_pieces(v - [0, 0.05, 0], f, axis=1, sign=-1.0, start=0.02, slab=0.006)
    assert len(flipped) == len(pieces)                             # a mirrored claw's jaws run along -y


# ---------------------------------------------------------------------------------------------- the scene
@needs_crab
def test_the_item_meets_the_claw_only_through_its_pieces(crab):
    task = load_task("grasp-carry")
    sr = scene_robot(crab, task)
    m = sr.model
    item = [g for g in range(m.ngeom) if m.geom(g).name.startswith("rg_item_") and m.geom_bodyid[g] ==
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rg_item")]
    assert len(item) == 2

    def meets(a, b):
        return bool((m.geom_contype[a] & m.geom_conaffinity[b]) or (m.geom_contype[b] & m.geom_conaffinity[a]))
    for name in ("RF_palm_link", "RF_finger_link"):
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
        pieces = [g for g in geoms if m.geom(g).name.startswith("rg_item_")]
        hulls = [g for g in geoms if g not in pieces]
        assert len(pieces) > 5 and all(m.geom_contype[g] == ITEM_BIT and m.geom_conaffinity[g] == 0 for g in pieces)
        assert all(meets(i, g) for i in item for g in pieces)
        assert not any(meets(i, g) for i in item for g in hulls)   # the hull would fill the jaws
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    body_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == base and m.geom_contype[g]]
    assert all(m.geom_contype[g] & BODY_BIT for g in body_geoms) and any(meets(item[0], g) for g in body_geoms)
    assert meets(item[0], floor if floor >= 0 else 0)
    # nothing else changed for the robot: the left claw's hulls meet the floor and the other limbs as before
    lpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "LF_palm_link")
    g0 = next(g for g in range(crab.model.ngeom) if crab.model.geom_bodyid[g] == lpalm)
    g1 = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == lpalm)
    assert (crab.model.geom_contype[g0], crab.model.geom_conaffinity[g0]) == (m.geom_contype[g1], m.geom_conaffinity[g1])
    it = sr.extras["item"]
    assert 0.005 < it.closed_gap < 0.012 and it.jaw_axis[1] == -1.0     # the right claw's jaws run along -y


def hand_model():
    xml = """<mujoco><option timestep="0.005"/><worldbody><body name="hand" mocap="true" pos="0 0 1"/>
    <body name="b" pos="0 0 1"><freejoint/><geom type="box" size=".01 .01 .01" mass="0.03"/></body>
    <body name="arm"><joint name="j" type="hinge" axis="0 0 1"/><geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"
    mass="0.05"/></body></worldbody>
    <equality><weld body1="b" body2="hand" solref="0.02 1" relpose="0 0 0 1 0 0 0"/></equality>
    <actuator><position joint="j" kp="2"/></actuator></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def test_the_hand_holds_and_lets_go_on_the_rollout_path():
    """A robot without BAM's servos steps through mujoco.rollout: the hand's pose and hold go in with the controls."""
    from types import SimpleNamespace

    m = hand_model()
    r = SimpleNamespace(model=m, home=np.zeros(1), limits=np.array([[-3.0, 3.0]]), noload_rad_s=np.array([np.nan]),
                        dt=0.02, qpos_adr=np.array([7]), dof_adr=np.array([6]), settled_qpos=np.r_[0, 0, 1, 1, 0, 0, 0, 0],
                        sensor={"touch": slice(0, 0)}, feet=[], bam=None, decimation=4, base_qpos=0, base_dof=0,
                        model_hash="x", n=1)
    sim = BatchSim(r, 2, nthread=1, variants=False)
    sim.set_mocap(None, 0, np.array([[0.1, 0, 1], [0.1, 0, 1]]), np.array([[1.0, 0, 0, 0]] * 2))
    sim.set_equality([1], 0, False)                                # world 1: let go
    for _ in range(25):
        sim.step(np.zeros((2, 1)))
    assert sim.qpos[0, :3] == pytest.approx([0.1, 0, 1], abs=0.005)           # held, moved with the hand
    assert sim.qpos[1, 2] < 0.6                                                # dropped
    sim.set_free_body([1], 0, 0, np.array([0.0, 0.2, 1.5, 1, 0, 0, 0]))
    assert sim.qpos[1, :3] == pytest.approx([0.0, 0.2, 1.5]) and (sim.qvel[1, :6] == 0).all()
    assert sim.qpos[0, :3] == pytest.approx([0.1, 0, 1], abs=0.005)           # the other world untouched
    sim.close()


# ---------------------------------------------------------------------------------------------- stages
@needs_crab
def test_stage_reference_command_gate_and_observation(crab):
    task = load_task("grasp-carry")
    env = Env(crab, task, 2, evaluate=True, auto_reset=False)
    assert observation_layout(env.robot, task)[-1] == ["stage_index_and_time", 2]
    obs = env.reset()
    J = {j: k for k, j in enumerate(env.robot.joints)}
    offer = env.stage_poses["offer"]
    env.set_commands([[1.0, 0, 0], [1.0, 0, 0]])
    for _ in range(int(0.5 / env.robot.dt)):                      # half way through the offer's first key (1 s)
        obs, *_ = env.step(np.zeros((2, env.robot.n), np.float32))
    ref = env.style_ref[0]
    j0 = J["RF_J0_joint"]
    mid = 0.5 * (env.home_np[j0] + offer[j0])                     # a smoothstep is half way at half time
    assert ref[j0] == pytest.approx(mid, abs=0.03)
    assert (env.command == 0).all()                               # no walking before the grip and walk_s after it
    assert obs[0, -2:] == pytest.approx([0.0, 0.5 / 3.0], abs=0.02)
    env.set_stage(1, np.array([True, False]))
    assert env.stage_from[0] == pytest.approx(ref)                # the grip starts from where the offer had got to
    assert env.stage.tolist() == [1, 0]
    for _ in range(int(3.0 / env.robot.dt)):
        env.set_commands([[1.0, 0, 0], [1.0, 0, 0]])
        env.step(np.zeros((2, env.robot.n), np.float32))
    assert env.command[0, 0] > 0 and env.command[1, 0] == 0       # walking 2.8 s after the grip; the other waits
    carry = env.stage_poses["carry"]
    assert env.style_ref[0, J["RF_J0_joint"]] == pytest.approx(carry[J["RF_J0_joint"]])


@needs_crab
def test_the_hand_over_works_with_no_policy_and_is_evaluated(crab):
    """The stage reference alone shuts the claw on the item and holds it once the hand has let go; the evaluation
    reports it so."""
    task = load_task("grasp-carry")
    env = Env(crab, task, 2, evaluate=True, auto_reset=False)
    env.reset()
    for k in range(int(5.5 / env.robot.dt)):
        if k == int(3.0 / env.robot.dt):
            env.set_stage(1)
        _, _, term, _ = env.step(np.zeros((2, env.robot.n), np.float32))
        assert not term.any()
    assert env.item_placed.all() and env.item_released.all() and not env.item_dropped.any()
    assert (np.linalg.norm(env.item_pos - env.grip_pos, axis=1) < 0.015).all()
    assert (TERMS["grip"](env) == 1).all() and (TERMS["item_held"](env) > 0.5).all()
    assert (TERMS["finger_load"](env) > 0).all()
    report = evaluate_task(crab, task, zero(crab), seconds=8.0, quick=True)
    assert report["kind"] == "grasp" and report["placed"] == 1.0 and report["gripped"] == 1.0
    assert report["drops"] == 0 and len(report["cases"]) == len(report["commands"])


@needs_crab
def test_the_item_waits_parked_and_a_drop_ends_the_episode(crab):
    task = load_task("grasp-carry")
    env = Env(crab, task, 1, evaluate=True, auto_reset=False)
    env.reset()
    assert env.item_pos[0] == pytest.approx(PARK, abs=0.01)
    for k in range(int(7.0 / env.robot.dt)):       # open, the lower (fixed) jaw carries it until the arm lifts
        if k == int(3.0 / env.robot.dt):
            env.set_stage(1)
        a = np.zeros((1, env.robot.n), np.float32)
        if k > int(3.0 / env.robot.dt):
            a[0, env.finger_index] = 0.6 / env.action_scale_np[env.finger_index]     # hold the claw open: no grip
        _, _, term, _ = env.step(a)
        if term.any():
            break
    assert env.item_dropped.all() and term.all()


# ---------------------------------------------------------------------------------------------- resuming
def test_a_widened_network_acts_as_before_whatever_the_new_inputs(tmp_path):
    torch.manual_seed(0)
    old = ActorCritic(10, 3, (16, 16))
    old.norm.update(torch.randn(64, 10) * 3 + 1)
    state = {k: v.clone() for k, v in old.state_dict().items()}
    robot = type("R", (), {})()
    wide_state = widen_inputs(state, 12, tmp_path / "model.pt", robot, {})
    wide = ActorCritic(12, 3, (16, 16))
    wide.load_state_dict(wide_state)
    x = torch.randn(5, 10)
    for extra in (torch.zeros(5, 2), torch.randn(5, 2) * 10):
        xx = torch.cat([x, extra], 1)
        assert torch.allclose(wide.act_mean(xx), old.act_mean(x), atol=1e-6)
        assert torch.allclose(wide.value(xx), old.value(x), atol=1e-6)
    with pytest.raises(ValueError):
        widen_inputs(state, 8, tmp_path / "model.pt", robot, {})


@needs_crab
def test_a_resume_refuses_a_network_whose_inputs_are_not_the_start_of_the_tasks(crab, tmp_path):
    import json

    (tmp_path / "policy.json").write_text(json.dumps({"observation": [["gyro", 3], ["something else", 74]]}))
    state = ActorCritic(77, crab.n, (16,)).state_dict()
    with pytest.raises(ValueError, match="not the start"):
        widen_inputs(state, 79, tmp_path / "model.pt", crab, load_task("grasp-carry"))
    ours = observation_layout(crab, load_task("grasp-carry"))[:-1]
    (tmp_path / "policy.json").write_text(json.dumps({"observation": ours}))
    assert widen_inputs(state, 79, tmp_path / "model.pt", crab, load_task("grasp-carry"))["norm.mean"].shape == (79,)


# ---------------------------------------------------------------------------------------------- Robot Studio
@needs_crab
def test_studio_gives_the_commands_draws_the_item_and_hands_over_into_its_world():
    """Robot Studio's live drive for grasp-carry: keys 1 and 2 give the operator's commands (offer, grip), each frame
    carries the item's boxes where they are, and the skills mode hands the crab from the claws-up walk's world (no
    item) into the grasp's (with one) where it stands."""
    from types import SimpleNamespace

    import robogym.studio_adapter as sa

    robot = sa.RobogymRobot(ROOT.parent / "robots/crab-hd1910-hang/robot.toml")
    robot._skills = {"claws up": "walk-claws-up-smooth2", "grasp": "grasp-carry"}
    keys = {c.label: c for c in robot.controls if c.group == "Command"}
    assert keys["offer"].keys == ["1"] and keys["grip"].send == {"type": "stage", "stage": 1}
    assert keys["grip"].tasks == ["grasp-carry"]
    zero = SimpleNamespace(act=lambda obs: np.zeros(robot.rg.n))
    store = SimpleNamespace(task=lambda run: run, best=lambda run: {"file": "policy.onnx", "label": "it 1"},
                            load=lambda run, f: zero)
    session = sa.RobogymLiveSession(robot, store)
    session.handle({"type": "skills", "runs": {"walk-claws-up-smooth2": "walk-claws-up-smooth2",
                                               "grasp-carry": "grasp-carry"}})
    for _ in range(5):
        f = session.step()
    assert "items" not in f
    before = np.array(f["qpos"])
    session.handle({"type": "skill", "task": "grasp-carry"})
    f = session.frame()
    assert np.allclose(before, f["qpos"]) and f["items"] == []                # (parked: the person keeps it)
    assert f["item"] == {"mode": "between_jaws", "state": "waiting"}
    assert session.env.env.sim.qpos[0, session.env.env.item_qadr + 2] == pytest.approx(PARK[2], abs=0.01)
    for _ in range(int(2.5 / robot.rg.dt)):
        f = session.step()
    assert "told to offer" in f["status"] and "in the claw" in f["status"]
    assert session.handle({"type": "stage", "stage": 1})
    for _ in range(int(2.0 / robot.rg.dt)):
        f = session.step()
    assert "told to grip" in f["status"] and "held by the claw" in f["status"]
    assert np.linalg.norm(np.array(f["items"][0]["pos"]) - np.array(session.env.env.grip_pos[0])) < 0.02
    assert f["item"]["state"] == "held"


@needs_crab
def test_studio_s_item_panel_says_where_it_is_held_and_hands_it_over_again():
    """Robot Studio's Item panel: I hands the item over again (both grasp tasks); grasp-seek's person holds it at the
    trained box's centre until the panel says where (inside the box or out of it, or a random spot in it), the ghost
    showing that spot before the hand-over, in every skill's world; grasp-carry's goes into the claw, with no spot."""
    from types import SimpleNamespace

    import robogym.studio_adapter as sa

    robot = sa.RobogymRobot(ROOT.parent / "robots/crab-hd1910-hang/robot.toml")
    robot._skills = {"grasp": "grasp-carry", "take": "grasp-seek"}
    item = [c for c in robot.controls if c.group == "Item"]
    assert [c.keys for c in item] == [["i"]] and set(item[0].tasks) == {"grasp-carry", "grasp-seek"}
    zero = SimpleNamespace(act=lambda obs: np.zeros(robot.rg.n))
    store = SimpleNamespace(task=lambda run: run, best=lambda run: {"file": "policy.onnx", "label": "it 1"},
                            load=lambda run, f: zero)
    session = sa.RobogymLiveSession(robot, store)
    session.handle({"type": "skills", "runs": {"grasp-carry": "grasp-carry", "grasp-seek": "grasp-seek"}})
    assert session.frame()["item"] == {"mode": "between_jaws", "state": "waiting"}
    front = load_task("grasp-seek")["item"]["hand"]["front"]
    spot = [0.16, 0.02, 0.08, 10.0]                     # ahead, right, up (m), turn (deg): short of the box, lower
    session.handle({"type": "item_spot", "spot": spot})  # (given in the grasp: kept for the take's world)
    assert session.env.env.item_spot is None
    session.handle({"type": "skill", "task": "grasp-seek"})
    f = session.frame()["item"]
    assert f["state"] == "waiting" and f["spot"] == pytest.approx(spot)
    assert f["box"] == [front["x"], sorted(-v for v in front["y"]), front["z"], [-20.0, 20.0]]
    for _ in range(int(3.0 / robot.rg.dt)):
        f = session.step()
        if f["item"]["state"] != "waiting":
            break
        ghost = f["item"]["ghost"]["pos"]
    assert f["item"]["state"] == "in_hand" and np.linalg.norm(np.array(f["items"][0]["pos"]) - ghost) < 0.005
    e = session.env.env
    yaw = float(np.arctan2(*(lambda w, x, y, z: (2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))(*e.sim.base_quat[0])))
    d = np.array(f["items"][0]["pos"][:2]) - np.asarray(e.sim.base_pos)[0, :2]
    ahead, left = d[0] * np.cos(yaw) + d[1] * np.sin(yaw), -d[0] * np.sin(yaw) + d[1] * np.cos(yaw)
    assert (ahead, -left, f["items"][0]["pos"][2]) == pytest.approx(spot[:3], abs=0.005)
    session.handle({"type": "item_spot", "random": True})
    lo, hi = np.array(f["item"]["box"]).T
    assert (lo <= session.frame()["item"]["spot"]).all() and (session.frame()["item"]["spot"] <= hi).all()
    session.handle({"type": "new_item"})                  # I: back in the person's hand, the take from the start
    f = session.frame()
    assert f["item"]["state"] == "waiting" and f["items"] == [] and "told to take 0.0 s ago" in f["status"]


# ---------------------------------------------------------------------------------------------- taking it itself
@needs_crab
def test_held_in_front_the_camera_reports_it_late_and_noisy_inside_its_view(crab):
    """grasp-seek: the person holds the item ahead of the crab inside [item.hand] front, level and across the robot;
    the camera reports its position in the base's frame latency_s late, at rate_hz, within its noise, and only while
    it is inside the field of view."""
    task = load_task("grasp-seek")
    env = Env(crab, task, 9, evaluate=True, auto_reset=False)
    assert observation_layout(env.robot, task)[-1] == ["item_seen_base_heights_age_seen", 5]
    obs = env.reset()
    env._place_in_front(np.ones(9, bool))                                     # as placed, before any physics:
    q = np.asarray(env.sim.qpos)[:, env.item_qadr + 3:env.item_qadr + 7]
    assert np.allclose(q[:, 1:3], 0.0)                                         # level, turned about z only,
    from robogym.tasks import _yaw
    to_right = 2 * np.arctan2(q[:, 3], q[:, 0]) - _yaw(np, np.asarray(env.sim.base_quat)) + np.pi / 2
    assert (np.cos(to_right) > 0.99).all()                                     # its x (the blade) to the robot's right
    env.reset()
    while not env.item_placed.all():
        obs, *_ = env.step(np.zeros((9, env.robot.n), np.float32))
    for _ in range(int(0.3 / env.robot.dt)):
        obs, *_ = env.step(np.zeros((9, env.robot.n), np.float32))
    f = task["item"]["hand"]["front"]
    rel = np.array([np.asarray(env.cam_hist[-1])[w] for w in range(9)])      # now, in the base's frame
    z_up = env.item_pos[:, 2]
    assert (z_up >= f["z"][0] - 0.01).all() and (z_up <= f["z"][1] + 0.01).all()
    assert (rel[:, 0] > f["x"][0] - 0.02).all() and (rel[:, 1] < f["y"][1] + 0.02).all()
    err = np.linalg.norm(env.cam_pos - rel, axis=1)
    dist = np.linalg.norm(rel - np.array(task["camera"]["pos"]), axis=1)
    assert (err < 4 * (0.004 * np.sqrt(3) + 0.03 * dist)).all()               # within four sigma of its noise
    assert (obs[:, -1] == 1.0).all() and (obs[:, -5:-2] * env.h == pytest.approx(env.cam_pos, abs=1e-5))
    # out of view: the item held behind the crab is not seen; its last sighting just ages
    env.cam_origin = env.cam_origin + np.array([1.0, 0.0, 0.0])               # (the camera moved ahead of it)
    for _ in range(int(0.5 / env.robot.dt)):
        obs, *_ = env.step(np.zeros((9, env.robot.n), np.float32))
    assert (obs[:, -1] == 0.0).all() and (obs[:, -2] == 1.0).all()


@needs_crab
def test_once_both_jaws_have_held_it_the_hand_lets_go_and_the_crab_carries_it(crab):
    task = load_task("grasp-seek")
    env = Env(crab, task, 2, evaluate=True, auto_reset=False)
    env.reset()
    while not env.item_placed.all():
        env.step(np.zeros((2, env.robot.n), np.float32))
    assert (env.stage == 0).all() and not env.item_released.any()
    env.grip_timer[0] = 0.62                    # (world 0 as if both jaws had pressed on it for 0.62 s)
    import robogym.tasks as tasks_module

    real = tasks_module._gripping
    tasks_module._gripping = lambda e: np.array([True, False])
    try:
        env.step(np.zeros((2, env.robot.n), np.float32))
    finally:
        tasks_module._gripping = real
    assert env.item_released.tolist() == [True, False] and env.stage.tolist() == [1, 0]


@needs_crab
def test_the_grasp_reflex_shuts_the_claw_when_the_camera_puts_the_item_in_it(crab):
    task = load_task("grasp-seek")
    env = Env(crab, task, 2, evaluate=True, auto_reset=False)
    env.reset()
    while not env.item_placed.all():
        env.step(np.zeros((2, env.robot.n), np.float32))
    fi = env.finger_index
    for _ in range(3):
        env.step(np.zeros((2, env.robot.n), np.float32))
    assert (env.style_ref[:, fi] > 0.5).all() and (env.reflex_t < 0).all()       # open while it is not in reach
    from robogym.tasks import to_frame
    grip_b = to_frame(env.xp, env.sim.base_quat, env.grip_pos - env.sim.base_pos)
    env.reach_est[0] = grip_b[0]                       # world 0: the camera puts the item right at the grip point
    env.cam_age[:] = 0.1
    env.cam_cfg["rate_hz"] = 1e-3                      # (no new sighting overwrites it)
    for _ in range(int(0.3 / env.robot.dt)):
        env.step(np.zeros((2, env.robot.n), np.float32))
        env.cam_age[:] = 0.1
    assert env.style_ref[0, fi] == pytest.approx(0.0, abs=1e-6) and env.style_ref[1, fi] > 0.5
    for _ in range(int(1.2 / env.robot.dt)):           # no grip came (the item is not really there): it opens again
        env.step(np.zeros((2, env.robot.n), np.float32))
        env.cam_age[:] = 0.1
    assert env.reflex_t[0] < 1.0


def test_a_reach_table_interpolates_its_solves():
    """robogym/reach.py's table: trilinear between grid points, exact on them, clamped outside."""
    from robogym.reach import ReachTable
    from robogym.xp import NumpyXP

    shape = (3, 2, 2)
    pts = np.stack(np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    table = np.stack([pts @ [1.0, 2.0, 3.0], pts[:, 0] ** 2], 1)          # linear in one column, not in the other
    T = ReachTable(NumpyXP(), table, [0, 0, 0], [1, 1, 1], shape)
    assert T(pts) == pytest.approx(table)
    q = T(np.array([[0.25, 0.5, 0.5], [2.0, -1.0, 0.5]]))
    assert q[0, 0] == pytest.approx(0.25 + 1.0 + 1.5) and q[0, 1] == pytest.approx(0.5 * 0.25)
    assert q[1, 0] == pytest.approx(1.0 + 0.0 + 1.5, abs=0.01)             # clamped to the grid


@needs_crab
def test_the_take_stage_reaches_where_the_camera_sees_the_item(crab):
    """grasp-seek's reach: the table puts the claw's grip point on points of the item's box (within 9 mm), and once
    the camera has seen the item the arm's reference goes there, the grip point following it."""
    from robogym.tasks import to_frame

    task = load_task("grasp-seek")
    env = Env(crab, task, 9, evaluate=True, auto_reset=False)
    g = task["stages"]["reach"]["grid"]
    pts = np.stack(np.meshgrid(*[np.linspace(a, b, n) for a, b, n in zip(g["lo"], g["hi"], g["shape"])],
                               indexing="ij"), -1).reshape(-1, 3)
    f = task["item"]["hand"]["front"]
    box = (pts[:, 0] >= f["x"][0] - 1e-6) & (pts[:, 0] <= f["x"][1] + 1e-6) & (pts[:, 1] >= f["y"][0] - 1e-6) & \
        (pts[:, 1] <= f["y"][1] + 1e-6) & (pts[:, 2] >= f["z"][0] - 0.0955 - 1e-6) & (pts[:, 2] <= f["z"][1] - 0.0955 + 1e-6)
    err = env.reach_error_m[box]                                               # the item's box, standing 95.5 mm up
    assert box.sum() > 10 and np.median(err) < 0.005 and err.max() < 0.016
    env.reset()
    closest = np.full(9, np.inf)
    for k in range(int(3.5 / env.robot.dt)):                 # placed at 1.1 s, seen, 3 cm short, in by about 2.7 s
        env.step(np.zeros((9, env.robot.n), np.float32))
        if k == int(1.8 / env.robot.dt):
            seen = np.asarray(env.reach_est)
            true = np.asarray(to_frame(env.xp, env.sim.base_quat, env.item_pos - env.sim.base_pos))
            err = np.linalg.norm(seen - true, axis=1)                          # the estimate, a few sightings in
            assert (env.reach_t >= 0).all() and np.median(err) < 0.01 and err.max() < 0.025
        closest = np.minimum(closest, np.linalg.norm(env.item_pos - env.grip_pos, axis=1))
    # the claw got to it, with no policy, in most of the box (the rest within 3 cm: the table's error, the servos'
    # sag under the arm's weight, the camera's noise; a policy corrects them)
    assert np.median(closest) < 0.015 and (closest < 0.015).sum() >= 5 and closest.max() < 0.035


@needs_crab
def test_in_training_an_item_not_taken_in_time_ends_the_episode(crab):
    task = load_task("grasp-seek")
    env = Env(crab, task, 1, auto_reset=False)                     # training (evaluate=False)
    env.reset()
    env.stage_t[:] = 0.0
    a = np.zeros((1, env.robot.n), np.float32)
    a[0, env.finger_index] = 0.0
    ended = None
    for k in range(int(9.0 / env.robot.dt)):
        env.reflex_t[:] = -1.0                                     # (keep the claw open: never take it)
        _, _, term, _ = env.step(a)
        if term[0]:
            ended = k * env.robot.dt
            break
    limit = task["stages"]["take_within_s"]
    assert ended is not None and env.item_placed[0] and env.stage[0] == 0
    assert float(env.item_placed_at[0]) + limit - 0.05 <= ended <= float(env.item_placed_at[0]) + limit + 0.1


@needs_crab
def test_a_scripted_stage_ignores_the_policy(crab):
    """grasp-seek's take is the reference's alone ([stages] scripted): any action then is as none."""
    task = load_task("grasp-seek")
    envs = [Env(crab, task, 1, evaluate=True, auto_reset=False) for _ in range(2)]
    for e in envs:
        e.reset()
    for _ in range(25):
        for e, a in zip(envs, (0.0, 3.0)):
            e.step(np.full((1, crab.n), a, np.float32))
    assert (envs[0].stage == 0).all() and np.allclose(envs[0].sim.qpos, envs[1].sim.qpos)


@needs_crab
def test_adopt_makes_a_run_of_another_task_from_a_trained_network(crab, tmp_path, monkeypatch):
    """robogym adopt: a grasp-carry network (79 inputs) as a grasp-seek run (84), unchanged on its own inputs, exported
    for grasp-seek, with its config and an evaluation (here a stand-in: the real one takes half a minute)."""
    import json
    from types import SimpleNamespace

    import robogym.evaluate as ev
    from robogym.cli import cmd_adopt
    from robogym.evaluate import load_policy

    src = tmp_path / "carry"
    src.mkdir()
    torch.manual_seed(0)
    net = ActorCritic(79, crab.n, (32, 32))
    net.norm.update(torch.randn(64, 79))
    torch.save(net.state_dict(), src / "model.pt")
    (src / "config.json").write_text(json.dumps({"robot": "crab-hd1910-hang", "task": "grasp-carry", "hidden": [32, 32]}))
    (src / "policy.json").write_text(json.dumps({"observation": observation_layout(crab, load_task("grasp-carry"))}))
    monkeypatch.setattr(ev, "evaluate_task", lambda robot, task, policy: {"kind": "none", "task": task["name"]})
    run = tmp_path / "seek"
    cmd_adopt(SimpleNamespace(source=str(src), task="grasp-seek", run=str(run)))
    cfg, meta = json.loads((run / "config.json").read_text()), json.loads((run / "policy.json").read_text())
    assert cfg["task"] == "grasp-seek" and cfg["adopted_from"] == str(src) and cfg["iterations"] == 0
    assert meta["observation"][-1] == ["item_seen_base_heights_age_seen", 5]
    obs = np.random.default_rng(1).normal(size=(4, 84)).astype(np.float32)
    old = net.act_mean(torch.from_numpy(obs[:, :79])).detach().numpy()
    assert load_policy(run / "policy.onnx")(obs) == pytest.approx(old, abs=1e-4)   # the camera's inputs unused
    assert json.loads((run / "report.json").read_text())["iteration"] == 0
