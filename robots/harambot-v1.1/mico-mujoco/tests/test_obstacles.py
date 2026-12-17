"""Physics, sensing and command handoffs on the two additional CPU surfaces."""
import mujoco
import numpy as np
import pytest

from mico.avoidance import depth_scan, ObstacleSteering
from mico.football import place_ball
from mico.skills import make_sim, SkillController
from mico.terrain import BLOCKS, description, SOLREF_SOFT, SOLIMP_SOFT


class Zero:
    def act(self, _):
        return np.zeros(19)


@pytest.mark.parametrize("kind", ["soft", "obstacles"])
def test_skill_changes_ball_and_reset_preserve_the_scene(kind):
    e = make_sim(terrain=kind, hardware_fitted=True)
    view = description(e)
    assert e.model.nq == 26 and not e.reference_problems and not e.model.nhfield
    ctl = SkillController(e, {"walk":Zero(), "kick":Zero()})
    ctl.kick()
    place_ball(e)
    assert description(e) == view and e.model.nq == 33
    assert np.isfinite(ctl.step()["up"])
    assert e.cfg.terrain == kind
    assert np.isfinite(e.reset(seed=7)[0]).all()
    assert description(e)["kind"] == kind
    e.close()


def test_mat_changes_actual_contacts_without_removing_fitted_servo_timing():
    e = make_sim(seed=12, terrain="soft", hardware_fitted=True)
    assert 4 <= e.delay_substeps <= 8 and description(e)["soft"]
    assert e.model.geom_priority[e.floor_id] > max(e.model.geom_priority[e.foot_geoms])
    for _ in range(10):
        e.step(np.zeros(19))
    contacts = [c for c in e.data.contact if e.floor_id in c.geom]
    assert contacts
    for contact in contacts:
        np.testing.assert_allclose(contact.solref, SOLREF_SOFT)
        np.testing.assert_allclose(contact.solimp, SOLIMP_SOFT)
    e.close()


@pytest.mark.parametrize("seed", [1, 13, 374, 400])
def test_depth_and_rendering_follow_rotated_collision_boxes(seed):
    e = make_sim(seed=seed, terrain="obstacles")
    view = description(e)
    assert len(view["blocks"]) == len(BLOCKS)
    for i, block in enumerate(view["blocks"]):
        pos, size = np.array(block["position"]), np.array(block["size"])
        geom = np.zeros(1, np.int32)
        distance = mujoco.mj_ray(e.model, e.data, pos+[0,0,1.], np.array([0.,0.,-1.]), None, 1, -1, geom)
        assert geom[0] == e.model.geom(f"block_{i}").id
        assert distance == pytest.approx(1.-size[2]/2)
        assert pos[2] == pytest.approx(size[2]/2)
        yaw = block["yaw"]
        np.testing.assert_allclose(e.data.geom_xmat[geom[0]][:2], [np.cos(yaw), -np.sin(yaw)])
    from mico.avoidance import ANGLES
    ranges = depth_scan(e)[np.abs(ANGLES) < .15]
    assert 1.3 < min(ranges[ranges > 0]) < 1.65
    e.reset(seed=seed)
    assert description(e) == view
    e.reset(seed=seed+1)
    assert description(e) != view
    e.close()


def test_blocks_really_collide_and_a_clear_scan_restores_the_original_command():
    e = make_sim(seed=37, terrain="obstacles")
    ctrl = ObstacleSteering()
    requested = np.array([.55,0.,0.])
    cmd = ctrl.command(e, requested)
    assert cmd[0] < requested[0] and cmd[2] != 0.
    np.testing.assert_array_equal(requested, [.55,0.,0.])
    e.data.mocap_pos[0] = [*e.data.qpos[:2], .12]
    mujoco.mj_forward(e.model, e.data)
    assert e.model.geom("block_0").id in e.data.contact.geom
    e.data.mocap_pos[:, 0] += 10.
    mujoco.mj_forward(e.model, e.data)
    assert np.all(depth_scan(e) < 0)
    e.phase = 0.
    for _ in range(80):
        cmd = ctrl.command(e, requested)
    np.testing.assert_array_equal(cmd, requested)
    e.close()


def test_steering_cannot_override_a_stop_or_a_trick():
    e = make_sim(terrain="obstacles", hardware_fitted=True)
    ctl = SkillController(e, {k:Zero() for k in ("walk", "run", "dance")})
    ctl.set_command([.55,0.,0.])
    ctl.step()
    assert ctl.state == "walk" and ctl.avoidance.interventions == 1
    ctl.set_command([0.,0.,0.])
    ctl.step()
    assert ctl.state == "stand" and not ctl.avoidance.turn
    np.testing.assert_array_equal(e.command, 0.)
    ctl.dance()
    ctl.step()
    assert ctl.state == "dance" and ctl.avoidance.interventions == 1
    e.close()


@pytest.mark.parametrize("occupied", [-1, 1])
def test_choose_free_space_beyond_the_first_block(occupied):
    from mico.avoidance import ANGLES, open_side
    ranges = np.full_like(ANGLES, -1.)
    ranges[abs(ANGLES) < .1] = 1.4
    ranges[(ANGLES*occupied > .3) & (ANGLES*occupied < 1.)] = .8
    assert open_side(ranges, .34) == -occupied
