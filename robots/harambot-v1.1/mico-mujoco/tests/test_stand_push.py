"""Body shoves must load the physics model and elicit a sensor-driven response."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mico.env import ACT_JOINTS, PUSH_HEIGHT, PUSH_SECONDS
from mico.mirror import mirror_action
from mico.skills import SkillController, make_sim
from mico.stand_catch import StandCatch


@pytest.fixture
def env():
    world = make_sim(hardware_fitted=True)
    yield world
    world.close()


def test_push_integral_moment_and_cleanup(env, monkeypatch):
    import mujoco

    m, d, torso = env.model, env.data, env.torso_id
    before = d.qvel.copy()
    existing = np.array([.1, -.2, .3, -.01, .02, -.03])
    d.xfrc_applied[torso] = existing
    loads = []
    integrate = mujoco.mj_step

    def observe(model, data):
        wrench = data.xfrc_applied[torso] - existing
        point = data.xpos[torso] + PUSH_HEIGHT * data.xmat[torso].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(wrench[3:], np.cross(point - data.xipos[torso], wrench[:3]), atol=1e-12)
        loads.append(wrench.copy())
        integrate(model, data)

    monkeypatch.setattr(mujoco, "mj_step", observe)
    # A ball on the ground cannot change the impulse. Use this trial's actual robot mass.
    m.body_mass[torso] *= 1.1
    impulse = np.array([.15, -.20])
    controller = SkillController(env, {"walk": object()})
    controller.push(impulse)
    np.testing.assert_array_equal(d.qvel, before)
    dt = m.opt.timestep
    count = round(PUSH_SECONDS / dt)
    for _ in range(count + 1):
        env._physics_step()
        np.testing.assert_array_equal(d.xfrc_applied[torso], existing)
    loads = np.array(loads)
    np.testing.assert_allclose(loads[:, :3].sum(axis=0) * dt,
                               m.body_mass[env.robot_body_ids].sum() * np.r_[impulse, 0.], atol=1e-12)
    assert 0 < loads[0, 0] < loads[count // 2, 0]
    np.testing.assert_allclose(loads[:-1, 0], loads[-2::-1, 0], atol=1e-12)
    assert np.abs(loads[:, 3:]).max() > .001
    np.testing.assert_array_equal(loads[-1], 0.)
    assert not np.array_equal(d.qvel, before)


def test_overlapping_pushes_add_and_reset_cancels_the_remainder(env):
    env.push([.25, 0.])
    env._physics_step()
    remaining = env._push_forces.copy()
    env.push([0., .25])
    np.testing.assert_array_equal(env._push_forces[:-1, 0], remaining[:, 0])
    assert env._push_forces[-1, 0] == 0.
    assert (env._push_forces[:, 1] > 0).all()
    env.reset(seed=0)
    assert not len(env._push_forces)
    np.testing.assert_array_equal(env.data.xfrc_applied, 0.)


@pytest.mark.parametrize("bad", [[np.nan, 0], [1., np.inf], [1], [1, 2, 3]])
def test_invalid_push_cannot_poison_the_world(env, bad):
    with pytest.raises(ValueError):
        env.push(bad)
    assert not len(env._push_forces)


@pytest.mark.parametrize("left", [-1, 1])
def test_stand_reacts_to_imu_without_push_message_and_cancels_on_walk(env, left):
    pose = env.body_control.stand_pose
    neutral = env.default_act.copy()
    vertical = np.array([0., 0., -1.])
    for _ in range(20):
        assert pose.apply("stand", neutral, neutral, gyro=np.zeros(3), gravity=vertical) is neutral
    # The gyro alone must be sufficient. No access to the applied force or velocity.
    brace = pose.apply("stand", neutral, neutral, gyro=[.5, 0., 0.], gravity=vertical)
    assert pose.recovery and not pose.recovery[0]
    assert brace[ACT_JOINTS.index("left_shoulder_pitch")] > neutral[ACT_JOINTS.index("left_shoulder_pitch")]
    step = pose.apply("stand", brace, neutral, gyro=[.2, left * 2., 0.], gravity=vertical)
    assert pose.recovery[0] and np.sign(pose.recovery[2]) == left
    knees = [ACT_JOINTS.index(side + "_knee") for side in ("left", "right")]
    lift = abs(step[knees] - neutral[knees])
    assert np.sign(lift[0] - lift[1]) == left
    assert np.all(env.ctrl_lo <= step) and np.all(step <= env.ctrl_hi)
    assert pose.apply("walk", step, neutral, gyro=[.2, 2., 0.], gravity=vertical) is neutral
    assert pose.recovery is None


def test_stand_returns_to_the_policy_after_recovery(env):
    pose = env.body_control.stand_pose
    neutral = env.default_act.copy()
    target = neutral
    for tick in range(70):
        rate = 1.8 if tick == 15 else 0.
        target = pose.apply("stand", target, neutral, gyro=[rate, 0., 0.], gravity=[0., 0., -1.])
        if tick == 15:
            assert pose.recovery[0]
            assert not np.array_equal(target, neutral)
    assert target is neutral and pose.recovery is None


def test_fast_tip_during_a_gesture_preserves_the_commanded_shoulder(env):
    pose = env.body_control.stand_pose
    pose.levels = (1., *pose.NEUTRAL[1:])
    neutral = env.default_act.copy()
    vertical = np.array([0., 0., -1.])
    target = neutral
    for _ in range(40):
        target = pose.apply("stand", target, neutral, gyro=np.zeros(3), gravity=vertical)
    shoulder = ACT_JOINTS.index("left_shoulder_roll")
    result = pose.apply("stand", target, neutral, gyro=[1., -1., 0.], gravity=[-.12, -.15, -.98])
    assert pose.recovery[0]
    assert result[shoulder] == target[shoulder]
    assert np.all(env.ctrl_lo <= result) and np.all(result <= env.ctrl_hi)
    pose.enable(False)
    assert pose.recovery is None


def test_studio_big_push_braces_and_moves_a_leg_before_impact():
    pytest.importorskip("studio.robot")
    from mico.studio_adapter import MicoRobot

    robot = MicoRobot()
    live = robot.live_session(None)
    # A constant actor cannot produce the corrective movements itself.
    live.skills = SkillController(live.env, {"walk": SimpleNamespace(act=lambda obs: np.zeros(len(ACT_JOINTS)))})
    for _ in range(75):
        live.step()
    env = live.env
    message = next(c["send"] for c in robot.manifest()["controls"] if "b" in c["keys"])
    assert message == {"type": "push", "strength": 1.5}
    before = env.data.qvel.copy()
    q = env.data.qpos[env.act_qpos].copy()
    assert live.handle(message)
    np.testing.assert_array_equal(env.data.qvel, before)
    assert env.body_control.stand_pose.recovery is None
    frames = [live.step() for _ in range(8)]
    assert any("recovery step" in f.get("status", "") for f in frames)
    movement = np.abs(env.data.qpos[env.act_qpos] - q)
    assert max(movement[:10]) > np.radians(8)
    assert max(movement[10:16]) > np.radians(15)
    _, body, _, head = env._contacts()
    assert not body and not head
    env.close()


def test_hand_brace_requires_a_steady_start_and_two_consistent_samples():
    catch = StandCatch()
    vertical = (0., 0., -1.)

    def observe(x=0., y=0., enabled=True):
        return catch.update((x, y, 0.), vertical, enabled)

    def settle():
        for _ in range(catch.READY_TICKS):
            assert observe() is None

    assert observe(.6) is None and observe(1.9) is None  # not settled
    settle()
    assert observe(.6) is None and observe(-1.9) is None  # rebound
    settle()
    assert observe(.6) is None and observe(.7) is None  # slower tip
    settle()
    assert observe(.6) is None and observe(1.9) is not None
    assert catch.bearing == 0
    assert observe(enabled=False) is None and catch.bearing is None
    settle()
    assert observe(0., .25) is None and observe(0., 1.) is not None
    assert catch.bearing == 90
    assert catch.update((0., 0., 0.), (0., 1., 0.), True) is None
    assert catch.bearing is None


def test_directional_braces_are_mirrored_bounded_and_finite(env):
    motions = env.body_control.stand_catch.motions
    for angle, targets in motions.items():
        assert targets.shape[1] == len(ACT_JOINTS)
        assert np.all(env.ctrl_lo <= targets) and np.all(targets <= env.ctrl_hi)
        if 0 < angle < 180:
            np.testing.assert_array_equal(mirror_action(targets), motions[-angle])


@pytest.mark.parametrize("interrupt", ["walk", "pose", "reset"])
def test_hand_brace_relinquishes_control_immediately(env, interrupt):
    ctrl = env.body_control
    still = (0., 0., -1.)

    def command(rate, state="stand"):
        return ctrl.apply(env.default_act, np.array([rate, 0., 0.]), np.array(still), 7.4,
                          applied_state=state, state=state, walk_command=np.zeros(3), run_stopping=False)

    for _ in range(12):
        command(0.)
    command(.6)
    command(1.9)
    assert ctrl.stand_catch.bearing == 0
    if interrupt == "reset":
        env.reset(seed=0)
    elif interrupt == "pose":
        ctrl.stand_pose.levels = (1., *ctrl.stand_pose.NEUTRAL[1:])
        command(0.)
    else:
        command(0., "walk")
    assert env.body_control.stand_catch.bearing is None
    assert env.body_control.stand_catch.tick == 0


@pytest.mark.parametrize("direction", range(0, 360, 45))
def test_full_big_push_settles_without_getup(direction):
    from scripts.eval_stand_catch import ROOT, trial

    manifest = ROOT / "runs/studio_policies.json"
    if not manifest.exists():
        pytest.skip("No local Studio policies")
    runs = json.loads(manifest.read_text())
    paths = {task: str(manifest.parent / runs[task]) for task in ("walk", "getup")}
    if not all((manifest.parent / runs[k] / "model.zip").exists() for k in paths):
        pytest.skip("No local Walk or Get Up checkpoint")
    row = trial(paths, "flat", 0, 10, direction)
    assert row["passed"] and row["fall"] is None, row
    assert row["push_mps"] == 1.5 and row["bearing_deg"] is not None
    assert row["recovered_s"] <= 3. and not row["leg_contact"], row
