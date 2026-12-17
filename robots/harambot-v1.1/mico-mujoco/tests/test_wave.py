"""The scripted wave (mico/wave.py): its poses are inside the joint limits, the hand stays clear of the head over the
whole swing, the raise from walk_ready touches nothing, and the blend and swing start and end smoothly."""
from pathlib import Path

import mujoco
import numpy as np

from mico.env import ACT_JOINTS, SCENE_XML
from mico.wave import (ARM, DURATION, HEAD_CLEARANCE, IN, OUT, RAISE_S, WAVE_S, act_indices, pose_at, swing,
                       weight)


def _arm_contacts(m, d):
    arm = {m.body(b).id for b in ("right_upper_arm", "right_forearm")}
    return [c for c in d.contact[:d.ncon] if {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} & arm and c.dist < 0]


def _hand_head_gap(m, d):
    hand, head = m.geom("right_hand_collision").id, m.geom("head_collision").id
    p, c = d.geom_xpos[hand], d.geom_xpos[head]
    u = (c - p) / np.linalg.norm(c - p)
    reach = float(np.abs(d.geom_xmat[hand].reshape(3, 3).T @ u) @ m.geom_size[hand])
    return float(np.linalg.norm(p - c) - reach - m.geom_size[head][0])


def test_wave_poses_inside_limits_and_clear_of_the_head():
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    home = m.key("walk_ready").qpos.copy()
    adr = [m.joint(n).qposadr[0] for n in ARM]
    lo, hi = np.array([m.joint(n).range for n in ARM]).T
    for pose in (OUT, IN):
        assert np.all(pose >= lo) and np.all(pose <= hi)
    # the whole swing, OUT to IN, and the raise from walk_ready to OUT (as the blend weight rises)
    poses = [OUT + s * (IN - OUT) for s in np.linspace(0, 1, 21)]
    poses += [home[adr] + w * (OUT - home[adr]) for w in np.linspace(0, 1, 21)]
    for k, pose in enumerate(poses):
        d.qpos[:] = home
        d.qpos[adr] = pose
        mujoco.mj_forward(m, d)
        assert not _arm_contacts(m, d), f"arm touches at pose {k}: {pose}"
        if k < 21:
            gap = _hand_head_gap(m, d)
            assert gap > HEAD_CLEARANCE, f"hand {gap * 1e3:.1f} mm off the head at swing {k / 20:.2f}"
            hand = d.geom_xpos[m.geom("right_hand_collision").id]
            head = d.geom_xpos[m.geom("head_collision").id]
            assert hand[2] > head[2] - 0.05, "the waving hand should be up beside the head"


def test_wave_timing_and_indices():
    assert weight(0.0) == 0.0 and weight(RAISE_S) == 1.0 and weight(DURATION) == 0.0
    assert swing(RAISE_S) == 0.0 and abs(swing(RAISE_S + WAVE_S - 1e-9)) < 1e-6
    assert np.allclose(pose_at(0.0), OUT) and np.allclose(pose_at(DURATION), OUT)
    t = np.linspace(0, DURATION, 2001)
    rolls = np.array([pose_at(x)[1] for x in t])
    assert np.max(np.abs(np.diff(rolls))) < 0.01, "the swing must not jump"
    crossings = np.sum(np.diff(np.sign(rolls - (OUT[1] + IN[1]) / 2)) != 0)
    assert crossings == 2 * round(WAVE_S / (WAVE_S / 3)), "three side-to-side waves"
    assert [ACT_JOINTS[i] for i in act_indices(ACT_JOINTS)] == list(ARM)


def test_wave_in_the_skill_controller():
    """From standing, the controller waves (the arm follows the script), stays upright and returns to stand."""
    import json

    import pytest
    from mico.skills import FALLBACK_OF, POLICY_OF, STATES, SkillController, load_policy, make_sim
    assert "wave" in STATES and POLICY_OF["wave"] == "walk" and FALLBACK_OF["wave"] == "posture"
    runs = Path(__file__).resolve().parents[1] / "runs"
    try:
        walk = runs / json.loads((runs / "default_policies.json").read_text())["walk"]
        policies = {"walk": load_policy(walk)}
    except (FileNotFoundError, KeyError, ValueError) as e:
        pytest.skip(f"no walk policy here: {e}")
    env = make_sim(seed=1, randomize=True)
    sc = SkillController(env, policies, randomize=True)
    for _ in range(100):
        sc.step()
    sc.wave()
    assert sc.state == "wave"
    idx, t0, ups, peak = act_indices(ACT_JOINTS), sc.time, [], 0.0
    while sc.time < t0 + DURATION + 1.0:
        r = sc.step()
        ups.append(r["up"])
        if sc.state == "wave" and RAISE_S + 0.2 < sc.time - t0 < RAISE_S + WAVE_S:
            peak = max(peak, float(env.data.qpos[env.act_qpos][idx][1]))
    assert sc.state == "stand" and env.target_override is None
    assert min(ups) > 0.95, "tilted over while waving"
    assert peak > IN[1] - 0.08, "the arm never swung in"
