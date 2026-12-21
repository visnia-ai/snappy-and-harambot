"""Controller tests using a fake bus and a constant network, no policy directory required."""
from types import SimpleNamespace
import time

import numpy as np
import pytest

from test_runtime import rig, Safety
from neutral import BackRecovery


def recovery_rig():
    _,s,c = rig(safety=Safety(write_gap_s=0,stagger_s=0))
    assert c.torque_on()=="22 servos on"
    target = c.neutrals["down"].copy()
    s.read_state = lambda **kwargs: (s.to_raw(target),np.ones(c.n,bool))
    c.st.target = c.goal = target.copy()
    c.imu.tilt = [0.,0.,-9.81]
    p = SimpleNamespace(task="getup-calm-rail", name=BackRecovery.name, model_hash=c.model_hash,
        home=c.home.copy(), hz=50, style=None, hand=None, ref=None, steered=False, moves=[],
        meta={"observation":[["gravity",3]]}, act=lambda obs:np.zeros(c.n),
        clock_hz=0., reference_s=0., command_scale=np.full(3,1e-6), clip=4., filter=.3, scale=.5,
        blocks=["gravity"], bounds=np.c_[c.lo,c.hi], done=lambda t:False,base=lambda *args:target)
    c._load_policy = lambda path:p
    c.test_now = time.monotonic()
    def frames(count):
        for i in range(count):
            c.last_msg = c.test_now
            c._step(c.test_now)
            c.test_now += c.dt
    return c,p,frames


@pytest.mark.parametrize("reason", ["upright", "side", "unverified", "stale", "missing", "moving",
                                     "wrong_task", "wrong_name", "wrong_model", "no", "string",
                                     "timed", "script", "imu_override", "disconnected", "bad_home"])
def test_back_recovery_request_rejected(reason):
    c,p,frames = recovery_rig()
    frames(19)
    assert not c.snapshot()["back_ready"]
    frames(1)
    assert c.snapshot()["back_ready"] and c.snapshot()["neutral_pose"] is None
    opts = dict(confirm_recovery=True)
    if reason == "upright":
        c.imu.tilt = None
        frames(1)
    if reason == "side":
        c.imu.tilt = [0.,9.81,0.]
        frames(1)
    if reason == "unverified":
        c.imu_verified = False
    if reason == "stale":
        c.imu.age = lambda:.3
    if reason == "missing":
        c.st.ok[0] = False
    if reason == "moving":
        c.st.qd[0] = 2.
    if reason == "wrong_task":
        p.task = "walk-stride13"
    if reason == "wrong_name":
        p.name = "trial"
    if reason == "wrong_model":
        p.model_hash = "old"
    if reason == "no":
        opts.clear()
    if reason == "string":
        opts["confirm_recovery"] = "true"
    if reason == "timed":
        opts["duration_s"] = 2.
    if reason == "script":
        opts["open_loop"] = True
    if reason == "imu_override":
        opts["override_imu"] = True
    if reason == "disconnected":
        opts["current"] = lambda:False
    if reason == "bad_home":
        p.home[0] += .2
    assert not c.start_policy(p.name,**opts).startswith("to policy:")
    assert c.st.mode == "hold" and c.safety.torque_limit == 300 and not c.recovery


@pytest.mark.parametrize("action", ["hold","lower","stop","timeout","stale","disconnect","changed","finish"])
def test_no_automatic_roll_or_retry(action, monkeypatch):
    import controller
    c,p,frames = recovery_rig()
    monkeypatch.setattr(controller,"time",SimpleNamespace(monotonic=lambda:c.test_now, strftime=time.strftime))
    frames(24)
    start = c.st.target.copy()
    assert c.start_policy(p.name,confirm_recovery=True) == "to policy:"+p.name
    assert c.st.mode == "blend" and np.array_equal(start,c.st.target)
    if action == "changed":
        c.imu.tilt = None
        frames(1)
        assert c.st.mode == "hold" and c.safety.torque_limit == 300
        return
    frames(2)
    assert c.safety.torque_limit == 1000 and c.st.mode == "policy"
    assert "Hold" in c.pose("home")
    if action == "finish":
        c.imu.tilt = None
        frames(22)
        assert c.st.mode == "policy"  # not before the minimum duration
        frames(130)
        assert c.st.mode == "blend" and c.safety.torque_limit == 600
        frames(45)
        assert c.st.note == "done, returned down"
    elif action == "timeout":
        frames(305)
        assert "timed out" in c.st.note
    elif action == "stale":
        c.imu.age = lambda:.12
        frames(1)
        assert c.fault and "IMU" in c.fault
    elif action == "disconnect":
        c.last_msg = c.test_now - .55
        c._step(c.test_now)
        assert "link lost" in c.st.note
    else:
        getattr(c,action)()
    assert c.recovery is None and c.safety.torque_limit == 300
    assert c.st.mode == ("off" if action=="stop" else "hold")
    if action=="lower":
        assert c.lowering is not None
    frames(10)
    assert c.st.mode != "policy"


def test_observer_cannot_keep_recovery_alive_or_steer():
    c,p,frames = recovery_rig()
    frames(25)
    owner, observer = object(), object()
    c.start_policy(p.name,confirm_recovery=True,who=owner)
    frames(2)
    previous = c.last_msg
    c.set_command(1.,0.,0.,who=observer)
    c.release(observer)
    assert c.last_msg == previous and c.recovery and not c.command.any()
    c.release(owner)
    assert c.st.mode == "hold" and not c.recovery


def test_recovery_cannot_exceed_joint_or_vector_step():
    c,p,frames = recovery_rig()
    frames(25)
    c.start_policy(p.name,confirm_recovery=True)
    frames(2)
    c.rate = 20.
    q = c.st.target.copy()
    c._write(q+1.)
    assert np.linalg.norm(c.st.target-q) == pytest.approx(BackRecovery.combined_step)
    q = c.st.target.copy()
    c._write(q-np.eye(c.n)[0])
    assert np.max(abs(c.st.target-q)) == pytest.approx(.2)
