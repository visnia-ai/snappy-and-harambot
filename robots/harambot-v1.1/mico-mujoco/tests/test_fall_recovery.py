"""A posture match alone must never pass the fall-to-Recovery gate."""

from types import SimpleNamespace

import numpy as np
import pytest

from mico.fall_recovery import FallPlant, Feedback, stand_tail


def supported_plant():
    plant = FallPlant.__new__(FallPlant)
    q = np.zeros(19)
    up = np.array([0., .9, .436])
    plant.feedback = Feedback(q, q.copy(), np.zeros(3), -up)
    plant.data = SimpleNamespace(qpos=np.r_[0., 0., .118, np.zeros(23)], qvel=np.zeros(25), sensordata=np.zeros(3))
    plant.recovery = SimpleNamespace(nearest_reference_time=lambda q, g: 0., ref_act=q[None, :])
    plant.held = 0
    plant.seconds = 0.
    plant.dt = .02
    return plant


def test_handoff_requires_four_loaded_contacts_for_full_dwell():
    plant = supported_plant()
    for _ in range(15):
        assert not plant.handoff_ready(np.ones(4), 0.)
    assert not plant.handoff_ready(np.ones(4), .2)
    assert plant.held == 0
    for _ in range(15):
        assert not plant.handoff_ready(np.ones(4), 0.)
    assert plant.handoff_ready(np.ones(4), 0.)
    assert not plant.handoff_ready(np.array([1., 1., 1., .01]), 0.)
    with pytest.raises(RuntimeError, match="requires verified four-point support"):
        stand_tail(plant, "fours", 1., impact=False)


def test_handoff_resets_for_contact_loss_between_control_samples():
    plant = supported_plant()
    for _ in range(15):
        assert not plant.handoff_ready(np.ones(4), 0.)
    q = plant.feedback.q
    up = -plant.feedback.gravity
    plant.env = SimpleNamespace(n_substeps=2, delay_substeps=0, act_qpos=np.arange(7, 26), zero_offset=q.copy(),
                                gyro_adr=0, _set_ctrl=lambda: None, _physics_step=lambda: None,
                                _base_rotation=lambda: np.array([np.zeros(3), np.zeros(3), up]))
    plant.target, plant.lo, plant.hi = q.copy(), q - 1., q + 1.
    plant.robot = SimpleNamespace(limit_targets=lambda previous, desired, **kwargs: desired)
    plant.smoothing = SimpleNamespace(update=lambda *args, **kwargs: None)
    plant.quantize = lambda target: target
    plant.loads = lambda: (np.array([1., 1., .01, 1.]), 0., 0.)
    plant.step(q, verify=True)
    assert plant.held == 0
    assert not plant.handoff_ready(np.ones(4), 0.)


def test_entry_loses_dwell_on_a_single_unloaded_physics_step():
    from mico.fall_recovery import SupportedEntry
    monitor = SupportedEntry.__new__(SupportedEntry)
    monitor.held = 15
    monitor.loads = lambda: (np.ones(4), 0., 0.)
    monitor.check_substep()
    assert monitor.held == 15
    monitor.loads = lambda: (np.array([.8, .8, .8, .1]), 0., 0.)
    monitor.check_substep()
    assert monitor.held == 0


def test_getup_plan_is_paired_only_with_its_final_run(tmp_path):
    from mico.skills import getup_entry
    from mico.fall_recovery import SupportedEntry
    (tmp_path/"getup_entry.json").write_text('{"model":"sample","dt":0.02}')
    assert getup_entry(tmp_path, "getup", "ckpt_1_steps.zip") is None
    assert getup_entry(tmp_path, "walk", "model.zip") is None
    plan = getup_entry(tmp_path, "getup", "model.zip")
    with pytest.raises(ValueError, match="matching model"):
        SupportedEntry(SimpleNamespace(model_id="different"), plan)
