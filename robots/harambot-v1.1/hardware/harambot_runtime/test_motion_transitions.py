"""Operator release, recovery and forward roll checks. No devices or network."""
import io
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from harambot_runtime import robot, studio_control as control
from harambot_runtime.controller import Controller, ForwardRoll, RollStalled
from harambot_runtime.test_timing_hold import Rig


def gravity(degrees):
    pitch = math.radians(degrees)
    return np.array([0., -math.sin(pitch), -math.cos(pitch)])


@pytest.fixture
def driving(monkeypatch):
    clock = [10.]
    monkeypatch.setattr(control.time, "monotonic", lambda: clock[0])
    reader, writer = os.pipe()
    session = control.ControlSession(reader, io.StringIO())
    walk = SimpleNamespace(phase=.24, dt=.02, gait_period=.5, vx_range=(-.1, .25),
                           vy_range=(-.08, .08), wz_range=(-.6, .6))
    ctl = SimpleNamespace(state="stand", tasks={"walk": walk}, command=control.ZERO)

    def set_command(cmd):
        ctl.command = cmd
        ctl.state = "walk" if any(cmd) else "stand"

    def tick(direction=None, **extra):
        clock[0] += .02
        packet = {"type": "heartbeat", "direction": direction, **extra}
        os.write(writer, json.dumps(packet).encode() + b"\n")
        return session.update(ctl, None, None)

    ctl.set_command = set_command
    try:
        for _ in range(control.WALK_ACCEL_STEPS):
            tick(dict(drive=1., turn=-.4))
        assert ctl.command == pytest.approx((.25, 0., -.24))
        yield session, ctl, tick, clock
    finally:
        os.close(reader)
        os.close(writer)


@pytest.mark.parametrize("phase", np.arange(25) / 25)
def test_forward_release_tapers_both_axes_and_hands_over_once(driving, phase):
    session, ctl, tick, _ = driving
    ctl.tasks["walk"].phase = phase
    samples = [ctl.command]
    for _ in range(control.WALK_BRAKE_MAX):
        released = tick()
        samples.append(ctl.command)
        if released:
            break
        assert ctl.state == "walk" and session.walk_stopping
    assert released and ctl.state == "stand" and ctl.command == control.ZERO
    assert not session.walk_stopping and not tick()
    assert len(samples) >= control.WALK_BRAKE_STEPS
    forward, _, yaw = np.array(samples).T
    assert np.all(np.diff(forward) < 0) and np.all(np.diff(yaw) > 0)
    assert np.abs(np.diff(forward)).max() < .04
    assert abs(math.remainder(phase + (len(samples) - 2) / 25, .5)) <= .021


def test_steering_resumes_from_current_speed_during_braking(driving):
    session, ctl, tick, _ = driving
    for _ in range(6):
        assert not tick()
    previous = ctl.command[0]
    assert not tick(dict(drive=1., turn=0.))
    assert previous < ctl.command[0] < .25 and not session.walk_stopping


@pytest.mark.parametrize("event", ["stale", "disconnect", "stop", "timing"])
def test_immediate_stops_interrupt_braking(driving, event):
    session, ctl, tick, clock = driving
    assert not tick() and session.walk_stopping
    if event == "stale":
        clock[0] += control.WALK_TIMEOUT + .01
        assert session.update(ctl, None, None)
    elif event == "disconnect":
        assert tick(disconnected=True)
    elif event == "timing":
        ctl.set_command(control.ZERO)
        session.set_timing_hold(ctl, active=True)
        tick()
    else:
        with pytest.raises(KeyboardInterrupt):
            tick(type="stop")
        return
    assert not session.walk_stopping and ctl.command == control.ZERO


def test_roll_waits_for_forward_lean_only_at_the_tuck_and_only_for_80_ms():
    roll = ForwardRoll()
    assert not roll.hold(.56, .02, gravity(20))
    assert [roll.hold(.58, .02, gravity(32)) for _ in range(5)] == [True] * 4 + [False]
    assert roll.stalled
    roll = ForwardRoll()
    for _ in range(4):
        assert roll.hold(.58, .02, gravity(32))
    assert not roll.hold(.58, .02, gravity(39))
    assert not roll.stalled
    roll = ForwardRoll()
    assert not roll.hold(.58, .02, gravity(39))
    assert roll.hold(.58, .02, gravity(37))
    assert roll.hold(.58, .02, gravity(39))
    assert not roll.hold(.58, .02, gravity(42))
    assert not roll.hold(.60, .02, gravity(35))


def test_failed_roll_is_detected_before_the_arm_sweep():
    roll = ForwardRoll()
    for k, angle in enumerate([101, 100, 97]):  # Falling back before reaching inversion.
        roll.hold(.96 + k * .02, .02, gravity(angle))
        assert roll.stalled == (k == 2)
    roll = ForwardRoll()
    for k, angle in enumerate([114, 118, 130, 165, 190, 215, 227]):
        roll.hold(.96 + k * .02, .02, gravity(angle))
        assert not roll.stalled
    for k in range(3):
        roll.hold(1.02 + k * .02, .02, gravity(255))
    assert not roll.stalled


@pytest.mark.parametrize(("ref_t", "pitch", "writes"), [(.58, 25, 4), (.96, 100, 2)])
def test_stalled_roll_faults_before_another_write(monkeypatch, ref_t, pitch, writes):
    rig = Rig(monkeypatch, [.010] * 10)
    ctl = Controller.__new__(Controller)
    ctl.start = lambda *_: None
    ctl.task = ctl.state = "somersault"
    ctl.command, ctl.forward_roll = np.zeros(3), ForwardRoll()
    ctl.dt, ctl.time, ctl.down_for, ctl.ref_final_t = .02, 0., 0., 4.
    ctl.th = dict(standing_up=.93, standing_height=.15, fallen_up=.5, fallen_height=.11)
    ctl.measure = lambda *_: dict(up=-gravity(pitch)[2], height=.16, still=False)
    task = SimpleNamespace(ref_t=ref_t, observation=lambda *_: None, apply_action=lambda _: rig.pose)
    task.ref_gravity, task.ref_index = [gravity(160)], lambda: 0
    task.advance = lambda **_: setattr(task, "ref_t", task.ref_t + ctl.dt)
    ctl.tasks = {ctl.task: task}
    ctl.policies = {ctl.task: SimpleNamespace(act=lambda _: None)}
    rig.runtime.ctl = ctl
    rig.runtime.imu.read = lambda: (np.zeros(3), gravity(pitch))
    with pytest.raises(RollStalled):
        rig.runtime._run("stand")
    assert len(rig.writes) == writes
    assert rig.torque == [True, False]


def test_finish_damps_reversals_tracks_extension_and_resets():
    joints = [dict(name=f"joint{i}", lo=-1., hi=1.) for i in range(19)]
    for i, side in ((4, "left"), (9, "right")):
        joints[i]["name"] = side + "_ankle"
        joints[10 if i == 4 else 13]["name"] = side + "_shoulder_pitch"
    finish = robot.RecoveryFinish(joints)
    target = np.zeros(19)
    q = target.copy()
    assert finish.apply(target, q, gravity(5), .13) is target  # too late to begin
    q[10] = -.7
    assert finish.apply(target, q, gravity(35), .13) is target
    q[10] = 0.
    finish.apply(target, q, gravity(35), .13)
    next_target = np.full(19, .04)
    result = finish.apply(next_target, q, gravity(30), .13)
    np.testing.assert_allclose(result[:10], .01)
    np.testing.assert_allclose(result[10:], .04)
    np.testing.assert_allclose(next_target, .04)
    for _ in range(4):
        result = finish.apply(target, q, gravity(5), .13)
    assert result[4] - result[9] == pytest.approx(.08)
    for _ in range(4):
        result = finish.apply(target + .25, q, gravity(0), .18)
    assert not finish.offset and np.all(result[:10] >= .21)
    finish.reset()
    assert finish.previous is None and not finish.offset
    assert not robot.RecoveryFinish(joints, range(10)).enabled
