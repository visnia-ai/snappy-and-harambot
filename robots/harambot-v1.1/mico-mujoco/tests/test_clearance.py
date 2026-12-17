import mujoco
import numpy as np
import pytest

from mico.clearance import ClearanceGuard
from mico.env import ACT_JOINTS, SCENE_XML


@pytest.fixture(scope="module")
def guard():
    return ClearanceGuard(mujoco.MjModel.from_xml_path(str(SCENE_XML)), ACT_JOINTS)


def test_guard_boxes_touch_only_each_other(guard):
    m = guard.m
    boxes = [g for g in range(m.ngeom) if "_guard_" in m.geom(g).name]
    assert boxes and m.npair > 0
    assert not m.geom_contype[boxes].any() and not m.geom_conaffinity[boxes].any()
    for a, b in zip(guard.g1, guard.g2):  # every pair joins two limbs, never two links of one
        sa, sb = (m.body(m.geom_bodyid[g]).name.split("_")[0] for g in (a, b))
        arm = lambda g: any(k in m.body(m.geom_bodyid[g]).name for k in ("arm", "forearm"))  # noqa: E731
        assert sa != sb or arm(a) != arm(b)


def test_keyframes_keep_the_clearance(guard):
    m = guard.m
    for k in range(m.nkey):
        assert not len(guard.violations(m.key_qpos[k][guard.qadr])), m.key(k).name


def test_hip_roll_waits_for_the_arm(guard):
    m = guard.m
    J = {j: i for i, j in enumerate(ACT_JOINTS)}
    stand = m.key_qpos[m.key("stand").id][guard.qadr].copy()
    # Arms down: the leg rolls out into its hand and is held back short of the joint limit, on the hip only.
    guard.reset(stand)
    q = stand.copy()
    q[J["left_hip_roll"]] = m.jnt_range[m.joint("left_hip_roll").id][1]
    q[J["right_knee"]] = 0.3  # an unrelated joint moves as asked
    out = guard.filter(q)
    assert 0.05 < out[J["left_hip_roll"]] < q[J["left_hip_roll"]] - 0.05
    assert out[J["right_knee"]] == pytest.approx(0.3)
    assert not len(guard.violations(out))
    # Arm out first: the same roll goes all the way.
    guard.reset(stand)
    arm = stand.copy()
    arm[J["left_shoulder_roll"]] = 0.6
    arm = guard.filter(arm)
    q = arm.copy()
    q[J["left_hip_roll"]] = m.jnt_range[m.joint("left_hip_roll").id][1]
    assert guard.filter(q)[J["left_hip_roll"]] == pytest.approx(q[J["left_hip_roll"]])


def test_guard_never_comes_closer_than_the_clearance(guard):
    m = guard.m
    rng = np.random.default_rng(0)
    lo = np.array([m.jnt_range[m.joint(j).id][0] for j in ACT_JOINTS])
    hi = np.array([m.jnt_range[m.joint(j).id][1] for j in ACT_JOINTS])
    q = m.key_qpos[m.key("walk_ready").id][guard.qadr].copy()
    guard.reset(q)
    for _ in range(200):  # a random walk through the joint ranges
        q = guard.filter(np.clip(q + rng.normal(0, 0.15, len(q)), lo, hi))
        assert not len(guard.violations(q))
