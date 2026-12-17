"""The scripted salute (mico/salute.py): its pose reaches the temple target clear of the head, the blend starts and
ends at zero, and the swing from walk_ready to the pose touches nothing."""
import mujoco
import numpy as np

from mico.env import ACT_JOINTS, SCENE_XML
from mico.salute import ARM, DURATION, HEAD_CLEARANCE, RAISE_S, act_indices, pose_at, salute_pose, thrown_pose, weight


def test_salute_pose_reaches_the_temple_clear_of_the_head():
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    home = m.key("walk_ready").qpos.copy()
    pose, miss, gap = salute_pose(m, home)
    assert miss < 0.003, f"hand {miss * 1e3:.1f} mm from the temple target"
    assert gap > HEAD_CLEARANCE - 0.0005, f"hand {gap * 1e3:.1f} mm off the head"
    adr = [m.joint(n).qposadr[0] for n in ARM]
    lo, hi = np.array([m.joint(n).range for n in ARM]).T
    assert np.all(pose >= lo) and np.all(pose <= hi)
    d = mujoco.MjData(m)
    arm_bodies = {m.body(b).id for b in ("right_upper_arm", "right_forearm")}
    for w in np.linspace(0, 1, 21):
        d.qpos[:] = home
        d.qpos[adr] = home[adr] + w * (pose - home[adr])
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            bodies = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
            assert not (bodies & arm_bodies and c.dist < 0), f"swing touches at blend {w:.2f}"


def test_salute_throw_moves_the_hand_out_and_away_from_the_head():
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    home = m.key("walk_ready").qpos.copy()
    temple, thrown = salute_pose(m, home)[0], thrown_pose(m, home)[0]
    pose, miss, gap = thrown_pose(m, home)
    assert gap > 0.04, f"thrown hand only {gap * 1e3:.1f} mm off the head"
    assert np.allclose(pose_at(0.0, temple, thrown), temple) and np.allclose(pose_at(DURATION, temple, thrown), thrown)


def test_salute_weight_and_indices():
    assert weight(0.0) == 0.0 and weight(RAISE_S + 0.1) == 1.0 and weight(DURATION) == 0.0
    assert [ACT_JOINTS[i] for i in act_indices(ACT_JOINTS)] == list(ARM)
