"""Servo groups, a robot's own forward axis, and the biped walk's reward terms, on a tiny fixture robot."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from robogym.robot import load_robot
from robogym.tasks import TERMS, Env, load_task

TINY = str(Path(__file__).parent / "fixtures" / "tiny_biped.toml")


def test_servo_groups():
    """[[servo.group]] gives the tail its own position servo and ratings; BAM drives only the legs."""
    r = load_robot(TINY, n_variants=2)
    assert r.joints == ["left_hip", "right_hip", "tail_sway"]
    assert r.bam is not None and r.bam_joints.tolist() == [0, 1] and r.mixed_servos
    m = r.model
    assert m.actuator_biastype[0] == mujoco.mjtBias.mjBIAS_NONE            # BAM: a plain torque motor
    assert m.actuator_biastype[2] == mujoco.mjtBias.mjBIAS_AFFINE          # the tail: still a position servo
    assert np.allclose(r.rated_nm, [0.10, 0.10, 0.07]) and np.allclose(r.stall_nm, [0.52, 0.52, 0.2])
    v = r.variants[1]                                                       # randomised gain: the tail's only
    assert np.allclose(v.actuator_gainprm[:2, 0], m.actuator_gainprm[:2, 0])
    assert not np.isclose(v.actuator_gainprm[2, 0], m.actuator_gainprm[2, 0])


def test_mixed_servos_step_and_hold():
    """Both kinds of servo hold the standing pose through robogym's CPU sim."""
    r = load_robot(TINY, n_variants=1)
    env = Env(r, load_task("walk-biped"), 2, evaluate=True)
    env.reset()
    for _ in range(25):
        env.step(np.zeros((2, r.n)))
    assert np.isfinite(env.sim.state).all() and not env.terminated.any()
    assert np.abs(env.sim.joint_pos).max() < 0.2


def test_forward_axis():
    """forward = "-y": moving toward the base's -y reads as forward, toward its +x as left."""
    r = load_robot(TINY, n_variants=1)
    env = Env(r, load_task("walk-biped"), 2, evaluate=True)
    env.reset()
    s = env.sim
    s.state[:, s._q0 + r.base_qpos + 3: s._q0 + r.base_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
    v = s._v0 + r.base_dof
    s.state[:, v:v + 3] = [[0.0, -0.3, 0.0], [0.3, 0.0, 0.0]]
    s.state[:, v + 3:v + 6] = 0.0
    env.step(np.zeros((2, r.n)))
    assert env.lin_vel[0, 0] > 0.25 and abs(env.lin_vel[0, 1]) < 0.05
    assert env.lin_vel[1, 1] > 0.25 and abs(env.lin_vel[1, 0]) < 0.05


def test_biped_terms():
    e = SimpleNamespace(B=2, p={"phase_first": [0], "target_air_time_s": 0.2},
                        contact=np.array([[True, False], [True, False]]), moving=np.array([True, True]),
                        phase=np.array([0.5, 4.0]),                         # first half, second half of the cycle
                        first_contact=np.array([[True, False], [False, False]]),
                        landed_after=np.array([[0.35, 0.0], [0.0, 0.0]]),
                        sim=SimpleNamespace(joint_vel=np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])))
    assert TERMS["contact_phase"](e).tolist() == [1.0, 0.0]                 # left down in the first half only
    e.moving = np.array([False, False])
    assert TERMS["contact_phase"](e).tolist() == [0.5, 0.5]                 # standing: both feet down expected
    e.moving = np.array([True, True])
    assert np.allclose(TERMS["feet_air_time"](e), [0.15, 0.0])              # 0.35 s up, 0.2 s target
    assert np.allclose(TERMS["joint_vel"](e), [2 / 3, 0.0])


def test_action_bounds_clip_the_targets():
    """[action.bounds] keeps a joint's target inside the task's own range, narrower than the model's (the crabs'
    raised-arm tasks: the arm roll within +-180 deg); a pattern matching no joint is an error."""
    import pytest

    from robogym.tasks import action_bounds

    r = load_robot(TINY, n_variants=1)
    base = load_task("walk-biped")
    bounded = dict(base, action=dict(base.get("action", {}), bounds={"tail_sway": [-0.05, 0.05]}))
    lo, hi = action_bounds(r, bounded)
    k = r.joints.index("tail_sway")
    assert (lo[k], hi[k]) == (-0.05, 0.05) and np.allclose(lo[:k], r.limits[:k, 0])
    ends = []
    for task in (base, bounded):
        env = Env(r, task, 1, evaluate=True)
        env.reset()
        a = np.zeros((1, r.n))
        a[0, k] = 4.0                                   # as far as an action goes
        for _ in range(40):
            env.step(a)
        ends.append(float(env.sim.joint_pos[0, k]))
    assert ends[0] > 0.2 and ends[1] < 0.06            # unbounded it swings on; bounded it stops at 0.05
    with pytest.raises(ValueError, match="match no joint"):
        action_bounds(r, dict(base, action={"bounds": {"no_such_joint": [0.0, 1.0]}}))


def test_transition_starts_and_floor_grace(tmp_path):
    """Transitions between skills: a task can start some episodes in another task's standing pose (pose_of:<task>)
    or the robot's own (robot_home) though it stands in its own [home], and [termination] floor_contact_grace_s lets
    a start with a part on the floor lift it before that ends the episode."""
    from robogym.tasks import unmet_needs

    r = load_robot(TINY, n_variants=1)
    k = r.joints.index("left_hip")
    other = tmp_path / "bent.toml"
    other.write_text('name = "bent"\n[home]\nleft_hip = 0.3\n[rewards]\nalive = 1.0\n')
    base = load_task("walk-biped")
    task = dict(base, home={"left_hip": -0.2},
                start={"states": {"robot_home": 1.0, f"pose_of:{other}": 1.0}, "joint_noise": 0.0})
    assert unmet_needs(task, {}, set()) == []
    env = Env(r, task, 64, seed=3)
    env.reset()
    hips = np.round(np.asarray(env.sim.joint_pos[:, k]), 1)
    assert set(hips.tolist()) <= {0.0, 0.3} and {0.0, 0.3} <= set(hips.tolist())   # both starts, not the task's -0.2
    term = dict(base.get("termination", {}), floor_contact=["head"], floor_contact_grace_s=1.0)
    env = Env(r, dict(base, termination=term), 1, evaluate=True)
    assert env.term_cfg["floor_contact_grace_s"] == 1.0


def test_no_tilt_limit_at_180_degrees():
    """[termination] max_tilt_deg = 180 is no tilt limit: a robot flat on its back, whose float32 gravity z reads just
    over 1.0 on the GPU, is not ended for it (2026-10-21: getup tasks were reset on their backs on Warp)."""
    r = load_robot(TINY, n_variants=1)
    base = load_task("walk-biped")
    env = Env(r, dict(base, termination={"max_tilt_deg": 180.0, "min_height": 0.0}), 4, evaluate=True)
    env.reset()
    env.gravity = np.tile(np.array([0.0, 0.0, 1.0000001], dtype=np.float32), (4, 1))
    assert not np.asarray(env._terminated()).any()
    env.term_cfg["max_tilt_deg"] = 179.0
    assert np.asarray(env._terminated()).all()


def test_tumble_disturbance_knocks_worlds_over():
    """[disturb] tumble_every_s knocks each world over now and then (sim.tumble: a spin about its forward or left
    axis, tumble_spin rad/s, and tumble_lift heights/s up), for training a robot to recover or get up."""
    r = load_robot(TINY, n_variants=1)
    base = load_task("walk-biped")
    task = dict(base, disturb={"tumble_every_s": [0.02, 0.05], "tumble_spin": 6.0, "tumble_lift": 1.0, "sensor_noise": False})
    env = Env(r, task, 8, seed=1)
    env.reset()
    peak = np.zeros(8)
    for _ in range(4):                                  # (the ground damps a spin within a step or two: the peak)
        env.step(np.zeros((8, r.n)))
        peak = np.maximum(peak, np.abs(np.asarray(env.sim.qvel)[:, r.base_dof + 3:r.base_dof + 5]).max(1))
    assert (peak > 2.0).all()


def test_a_world_gone_non_finite_does_not_poison_the_command_focus(crab_mini):
    """A world whose simulation blew up is ended and restarted; its NaN speed must not reach the running tracking
    error the focused commands are drawn from (2026-11-03: one did, and every later draw failed on the GPU)."""
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task

    robot = load_robot(crab_mini, n_variants=2)
    env = Env(robot, load_task("walk-v3"), 8, seed=0)
    env.reset()
    env.focus_dir[:] = 0                                # every world practising forward, at a forward command
    env.command[:] = [0.1, 0.0, 0.0]
    env.cmd_age[:] = 2.0
    env.vel_avg[3] = np.nan
    env._track_focus()
    assert np.isfinite(env.focus_error).all()
    env._sample_commands(np.ones(8, bool))
    assert np.isfinite(env.command).all()
