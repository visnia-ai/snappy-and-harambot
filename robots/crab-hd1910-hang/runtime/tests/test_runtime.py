"""The runtime against simulated servos (fake.py): units, group reads and writes, the safety layer, a policy.

    .venv/bin/python -m pytest robots/crab-hd1910-hang/runtime/tests -q"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from hardware import Servos, imu_rotation  # noqa: E402  (first: it finds hd1910.py)
import hd1910 as hd  # noqa: E402
from controller import Controller, Safety, smoothstep  # noqa: E402
from fake import FakeImu, FakePort  # noqa: E402

ROBOT = json.loads((HERE / "robot.json").read_text())
CAL = json.loads((HERE / "calibration.json").read_text())


def rig(sync_read=True, safety=None, verified=True, tilt=None):
    port = FakePort({c["id"]: c for c in CAL["joints"].values()}, sync_read=sync_read)
    s = Servos(hd.Bus(port), ROBOT["joints"], CAL["joints"])
    ctl = Controller(s, FakeImu(np.eye(3), tilt), ROBOT, verified, safety or Safety(stagger_s=0.001, write_gap_s=0.001))
    return port, s, ctl


def test_snapshot_separates_limits_from_fresh_servo_measurements():
    _, _, ctl = rig()
    empty = ctl.snapshot()
    assert empty["measured"]["servo_count"] == 0 and empty["measured"]["max_temp_c"] is None
    for i, (temp, volt) in enumerate([(25,7.3), (26,7.2), (45,6.9)]):
        ctl._health(i, dict(temp=temp,volt=volt,current_mA=0,load=0,status=0))
    ctl.health_times[2] -= ctl.safety.health_max_s + 1
    snap = ctl.snapshot()
    assert snap["limits"]["voltage_notice_v"] == snap["min_volt"] == 6.6
    assert snap["limits"]["temperature_cutoff_c"] == snap["max_temp"] == 55
    assert snap["measured"] == dict(servo_count=2,min_temp_c=25,max_temp_c=26,min_servo_v=7.2,max_servo_v=7.3,
                                    voltage_flag_count=0)


def test_raised_turn_and_heading_correction_are_local_and_bounded():
    from types import SimpleNamespace
    _,_,ctl=rig()
    ctl.policy=SimpleNamespace(name="walk-claws-up-bench1",task="walk-claws-up-glide")
    ctl.walk_gain=1.
    ctl.command=np.array([1.,0.,0.])
    for _ in range(50):
        steering=ctl._walk_command([0.,0.,1.])
    np.testing.assert_allclose(steering,[1.,0.,-.15])
    np.testing.assert_allclose(ctl.command,[1.,0.,0.])
    ctl.policy.task="walk-claws-up-glide2"
    assert ctl._walk_command()[0] == pytest.approx(.83)
    ctl.command[0] = .5
    assert ctl._walk_command()[0] == .5
    ctl.command[:]=[0.,0.,1.]
    np.testing.assert_allclose(ctl._walk_command([0.,0.,1.]),[0.,0.,.56])
    assert ctl.yaw_trim==0.
    ctl.command[:]=0.
    np.testing.assert_allclose(ctl._walk_command([0.,0.,1.]),np.zeros(3))
    ctl.walk_gain=1.
    ctl.policy.task="walk-stride13"
    ctl.command[:]=[1.,0.,1.]
    np.testing.assert_allclose(ctl._walk_command([0.,0.,1.]),ctl.command)


def test_units_round_trip():
    _, s, _ = rig()
    q = np.linspace(-1, 1, len(s.ids))
    assert np.allclose(s.to_rad(s.to_raw(q)), q, atol=1 / hd.COUNTS_PER_RAD)
    i = ROBOT["joints"].index("RF_J1_joint")             # zero reading 3140, direction +1
    assert s.to_raw(np.zeros(len(s.ids)))[i] == 3140
    k = ROBOT["joints"].index("LM_J2_joint")             # direction -1: + joint is a lower reading
    q = np.zeros(len(s.ids)); q[k] = 0.1
    assert s.to_raw(q)[k] < 2048


@pytest.mark.parametrize("sync", [True, False])
def test_read_state_sync_and_fallback(sync):
    _, s, _ = rig(sync_read=sync)
    raw, ok = s.read_state()
    assert ok.all() and s.sync_read_ok is sync
    assert np.allclose(s.to_rad(raw), 0, atol=1e-9)      # the fakes start at their zero readings


def test_writes_per_limb_with_gaps():
    port, s, _ = rig()
    groups = list(s.limbs.values())
    assert len(groups) == 6 and sorted(i for g in groups for i in g) == list(range(22))
    port.writes.clear()
    s.write_targets(np.zeros(22), groups, gap_s=0.003)
    w = [x for x in port.writes if x[1] == "sync_write"]
    assert len(w) == 6
    gaps = np.diff([x[0] for x in w])
    assert (gaps >= 0.0025).all()


def test_staggered_torque_on():
    port, s, ctl = rig(safety=Safety(stagger_s=0.01))
    port.writes.clear()
    t0 = time.monotonic()
    assert ctl.torque_on() == "22 servos on"
    assert time.monotonic() - t0 >= 21 * 0.01
    on = [x for x in port.writes if x[1] == "write" and x[2] == hd.TORQUE[0]]
    assert len(on) == 22 and (np.diff([x[0] for x in on]) >= 0.009).all()
    assert all(f.get(hd.TORQUE_LIMIT) == 300 for f in port.servos.values())
    assert ctl.st.mode == "hold"


def run_frames(ctl, n, t0=None):
    t = t0 or time.monotonic()
    for k in range(n):
        ctl._step(t + k * ctl.dt)
    return t + n * ctl.dt


def test_blend_reaches_pose_and_rate_limit():
    _, s, ctl = rig()
    ctl.torque_on()
    ctl.rate = 2.0
    ctl.pose("home", 0.3)
    t0, T = ctl.blend[3], ctl.blend[2]
    prev = ctl.st.target.copy()
    for k in range(1, int(T / ctl.dt) + 200):
        ctl._step(t0 + k * ctl.dt)
        assert np.abs(ctl.st.target - prev).max() <= 2.0 * ctl.dt + 1e-9      # never faster than the rate limit
        prev = ctl.st.target.copy()
    home = np.clip(ROBOT["home"], ctl.lo, ctl.hi)
    assert np.allclose(ctl.st.target, home, atol=1e-6) and ctl.st.mode == "hold"


def test_targets_stay_inside_limits():
    _, _, ctl = rig()
    ctl.torque_on()
    ctl._write(np.full(22, 50.0))
    for _ in range(400):
        ctl._write(np.full(22, 50.0))
    assert (ctl.st.target <= ctl.hi + 1e-9).all()
    assert np.allclose(ctl.st.target, ctl.hi)


def test_watchdog_holds_a_policy_when_the_link_goes_quiet():
    _, _, ctl = rig()
    ctl.torque_on()
    ctl.st.mode, ctl.policy = "policy", None      # a policy running (none needed to test the watchdog's path)
    ctl.command[:] = [0.5, 0, 0]
    ctl.last_msg = time.monotonic() - 0.8
    ctl._step(time.monotonic())
    assert np.allclose(ctl.command, 0)            # walking stopped first
    ctl.last_msg = time.monotonic() - 2.0
    ctl._step(time.monotonic())
    assert ctl.st.mode == "hold"


def test_tilt_guard():
    _, _, ctl = rig(tilt=[0, 9.81, 0.5])           # lying on its side
    ctl.torque_on()

    class P:   # a policy stand-in: never asked to act once tipped
        name, task, home, steered = "p", "t", np.zeros(22), False       # runs by itself (a walk has no tilt check)

        def act(self, obs):
            raise AssertionError("acted while tipped")
    ctl.policy, ctl.st.mode = P(), "policy"
    ctl.last_msg = time.monotonic()
    ctl._step(time.monotonic())
    assert ctl.st.mode == "hold"


def test_no_policy_without_a_verified_imu(tmp_path):
    _, _, ctl = rig(verified=False)
    ctl.torque_on()
    assert "not verified" in ctl.start_policy(str(tmp_path))


def test_bus_guard_holds_then_lowers():
    """A silent servo holds the move; torque goes off only when it stays silent feedback_stop_s (2026-12-15: was 1 s,
    now 10; meanwhile the robot holds, as the servos keep their goals)."""
    port, _, ctl = rig(safety=Safety(stagger_s=0.001, write_gap_s=0.001, feedback_stop_s=0.5))
    ctl.torque_on()
    ctl.pose("home", 1.0)
    del port.servos[22]                            # LM's knee goes silent
    t = run_frames(ctl, 5)
    assert ctl.st.mode == "hold" and "LM_J2_joint" in ctl.st.note
    t = run_frames(ctl, 15, t)
    assert ctl.st.mode == "hold"
    t = run_frames(ctl, 20, t)
    assert ctl.st.mode == "hold" and ctl.lowering is not None
    run_frames(ctl, int(ctl.safety.lower_s / ctl.dt) + 2, t)
    assert ctl.st.mode == "off"


def test_imu_rotation():
    R = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1.0]])   # the board turned 180 deg about z
    up = np.array([0, 0, 9.81])
    th = np.radians(30)
    up_nose_down_base = 9.81 * np.array([-np.sin(th), 0, np.cos(th)])   # nose down: up leans to the base's -x
    got = imu_rotation(R.T @ up, R.T @ up_nose_down_base)
    assert np.allclose(got, R, atol=1e-9)


def test_policy_observation_and_targets(tmp_path):
    """A linear 'policy' exported as ONNX: the runtime builds the observation in policy.json's order and turns the
    output into targets as robogym does (home + scale * filtered action)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    n = 22
    blocks = [["gyro", 3], ["gravity", 3], ["joint_pos_minus_home", n], ["joint_vel", n], ["last_action", n],
              ["command_fwd_side_turn_normalised", 3], ["gait_clock_sin_cos", 2]]
    dim = sum(k for _, k in blocks)

    class Lin(torch.nn.Module):
        def forward(self, obs):
            return obs[:, 3:6].sum(1, keepdim=True).repeat(1, n) * 0 + 1.0   # always 1

    torch.onnx.export(Lin(), torch.zeros(1, dim), str(tmp_path / "policy.onnx"), input_names=["obs"],
                      output_names=["actions"], opset_version=17, dynamo=False)
    home = np.clip(np.asarray(ROBOT["home"]), np.asarray(ROBOT["limits"])[:, 0] + 0.05, np.asarray(ROBOT["limits"])[:, 1] - 0.4)
    (tmp_path / "policy.json").write_text(json.dumps(dict(
        robot=ROBOT["robot"], task="test", model_hash=ROBOT["model_hash"], control_hz=50, observation=blocks,
        clock_hz=1.5, action_scale=0.1, action_filter=0.3, joints=ROBOT["joints"], home=home.tolist(),
        limits=ROBOT["limits"], network_output_clip=4.0)))
    (tmp_path / "bounds.json").write_text(json.dumps({"?F_J4_joint": [0.0, 0.0]}))
    _, _, ctl = rig()
    ctl.prepare_policy(tmp_path)
    first = ctl._load_policy(tmp_path)
    first.home[0] += .5
    second = ctl._load_policy(tmp_path)
    assert first.session is second.session and first.home[0] != second.home[0]
    (tmp_path / "bounds.json").write_text(json.dumps({"?F_J4_joint": [0.0, 0.0]}, indent=2))
    assert ctl._load_policy(tmp_path).session is not first.session
    ctl.prepare_policy(tmp_path)
    ctl.torque_on()
    ctl.rate = 100.0
    ctl.st.target = np.clip(home, ctl.lo, ctl.hi)             # in the policy's stance (no bridge)
    assert "client disconnected" in ctl.start_policy(str(tmp_path), current=lambda: False)
    assert ctl.st.mode == "hold"
    assert ctl.start_policy(str(tmp_path), 0.3).startswith("to policy:")
    t = run_frames(ctl, 20)
    assert ctl.st.mode == "policy" and ctl.safety.torque_limit == 1000      # full torque for a policy
    assert ctl.resting and not ctl.action.any()                             # a walk waits for the stick
    ctl.set_command(0.5, 0, 0)
    ctl.last_msg = time.monotonic() + 100
    p = ctl.policy
    obs = ctl._observe(p, ctl.st.q, ctl.st.qd, *ctl.imu.read())
    assert obs.shape == (dim,) and np.allclose(obs[3:6], [0, 0, -1])
    ctl.action[:] = 0.0
    run_frames(ctl, 1, t)
    want = home + 0.1 * 0.3
    fingers = [i for i, j in enumerate(ROBOT["joints"]) if j.endswith("F_J4_joint")]
    want[fingers] = 0.0                                   # the task's bounds lock the fingers ...
    want = np.clip(want, ctl.lo, ctl.hi)                  # ... 0.02 rad off their closed stop (the limit margin)
    assert np.allclose(ctl.action, 0.3) and np.allclose(ctl.st.target, want, atol=1e-6)


def test_smoothstep():
    assert smoothstep(0) == 0 and smoothstep(1) == 1 and abs(smoothstep(0.5) - 0.5) < 1e-12


def test_spawned_plans_preserve_exact_targets_and_reject_a_lost_client():
    from neutral import ground_plan
    _, _, ctl = rig()
    try:
        ctl.prepare_planner()
        kin = ctl._kin()
        flat = np.clip(np.linspace(-.12, .12, ctl.n), ctl.lo, ctl.hi)
        for action, start in (("getup from flat", flat), ("getup", kin.placed), ("sitdown", kin.home)):
            expected, duration = ground_plan(kin, start, action)
            actual, period = ctl._ground_plan(kin, start, action)
            assert period == duration
            for t in np.linspace(0, duration, 301):
                np.testing.assert_array_equal(actual(t), expected(t))
        ctl.torque_on()
        ctl.st.q = kin.home.copy()
        assert "client disconnected" in ctl.plan_move("sitdown", current=lambda: False)
        assert ctl.st.mode == "hold" and ctl.plan is None
    finally:
        ctl.close()


def test_sitdown_speeds_up_descent_after_the_four_foot_placements():
    from crouch_planner import plan_sitdown
    from neutral import ground_plan

    _, _, ctl = rig()
    kin = ctl._kin()
    before, original_s = plan_sitdown(kin, skip_aligned=True, step_order=("LM", "RM", "LR", "RR"),
                                      t_prop=.46, t_push=.78, t_step=.57)
    after, seconds = ground_plan(kin, kin.home, "sitdown")
    assert seconds == pytest.approx(2.386)
    assert original_s*.70+.16-seconds > .23
    for t in np.linspace(0., 4*.57*.70, 81):
        np.testing.assert_allclose(after(t), before(t/.70), atol=1e-12)
    np.testing.assert_allclose(after(seconds), before(original_s), atol=1e-12)


def test_tuck_timing_blends_from_shorter_to_longer_support_phases():
    from crouch_planner import plan_getup
    from neutral import ground_plan

    _, _, ctl = rig()
    kin = ctl._kin()
    knee = ctl.joints.index("LM_J2_joint")
    for angle, duration in ((0., 2.4), (.08, 2.4), (.10, 2.63625), (.12, 2.8725),
                            (.16, 3.345), (.18, 3.345)):
        shifted = kin.placed.copy()
        shifted[knee] += angle
        _, seconds = ground_plan(kin, shifted, "getup")
        assert seconds == pytest.approx(duration)
    shifted = kin.placed.copy()
    shifted[ctl.joints.index("LF_J0_joint")] += .09
    slow = (.09 - .08) / .08
    before, duration = plan_getup(kin, shifted, skip_aligned=True,
                                  step_order=("LM", "RM", "LR", "RR"),
                                  t_prop=.46+.09*slow, t_push=.78+.22*slow, t_step=.57+.18*slow)
    actual, seconds = ground_plan(kin, shifted, "getup")
    assert seconds == pytest.approx(duration * .70 + .16)
    for t in np.linspace(0, duration, 31):
        np.testing.assert_allclose(actual(t * .70), before(t), atol=1e-12)


def test_crouch_getup_and_sitdown_play_through_the_clips():
    _, s, ctl = rig()
    ctl.torque_on()
    from crouch_planner import NumpyKin
    kin = NumpyKin(str(HERE.parent / "analysis" / "crouch_planner.npz"))
    assert kin.joints == ROBOT["joints"]
    # lying in the crouch as placed: put the fake servos there
    for i, sid in enumerate(s.ids):
        port_servo = s.bus.port.servos[int(sid)]
        port_servo.pos = float(s.to_raw(kin.placed)[i])
        port_servo.set(hd.GOAL, int(port_servo.pos))
    run_frames(ctl, 3)
    ctl.st.target = np.array(ctl.st.q); ctl.goal = np.array(ctl.st.q)
    r = ctl.plan_move("getup")
    assert ctl.st.mode == "plan", r
    assert ctl.safety.torque_limit == 600
    plan, T, t0, _ = ctl.plan
    ctl.rate = 100.0
    t = t0
    while ctl.st.mode == "plan":
        t += ctl.dt
        ctl._step(t)
    assert ctl.st.note == "getup done" and ctl.safety.torque_limit == 300    # back to the bench limit
    assert np.allclose(ctl.st.target, np.clip(kin.home, ctl.lo, ctl.hi), atol=1e-3)
    # the zero pose is refused (thighs not up)
    _, s2, c2 = rig()
    c2.torque_on()
    assert c2.plan_move("getup").startswith("no plan")


def test_plan_refused_when_tilted():
    _, _, ctl = rig(tilt=[0, 9.81 * 0.5, 9.81 * 0.86])     # 30 deg on its side
    ctl.torque_on()
    assert "tilted" in ctl.plan_move("getup")


@pytest.mark.parametrize("common, plan, policy, expected", [
    (None, None, None, (600, 1000)), (60, None, None, (600, 600)),
    (60, None, 100, (600, 1000)), (90, 50, 80, (500, 800)),
])
def test_drive_flags_and_legacy_service(common, plan, policy, expected):
    from types import SimpleNamespace
    from server import drive_limits
    sf = drive_limits(SimpleNamespace(motion_limit=common, plan_limit=plan, policy_limit=policy))
    assert (sf.motion_limit, sf.policy_limit) == expected


@pytest.mark.parametrize("name, task, expected", [
    ("walk-claws-up-bench1", "walk-claws-up-easy", 1000),
    ("crab-hang3-grasp-block-stride-7v4-s0", "grasp-block-stride", 1000),
    ("crab-hang3-grasp-block-drive-7v4-s0", "grasp-block-drive", 600),
    ("arms-up-swing-late2-smooth-trial", "arms-up-swing-late2", 600),
    ("barrel-roll-measured-trial", "barrel-roll2-margin", 950),
    ("backflip-measured-trial", "backflip2-margin", 900),
    ("rave-full", "undertow-v6", 510),
])
def test_trial_drive_is_scoped_and_return_restores_hold(name,task,expected):
    from types import SimpleNamespace
    from server import drive_limits
    sf = drive_limits(SimpleNamespace(motion_limit=60, gait_trial_limit=100,
                                      backflip_limit=90, roll_limit=95))
    sf.stagger_s = sf.write_gap_s = 0.
    _,_,ctl = rig(safety=sf)
    ctl.torque_on()
    ctl.st.target = ctl.neutrals["down"].copy()
    ctl.policy = SimpleNamespace(name=name, task=task, base=lambda *args: ctl.neutrals["up"])
    ctl.open_loop = name=="rave-full"
    assert ctl.pose("policy:"+name,then="policy").startswith("to policy:")
    bridge_limit = 510 if ctl.open_loop else 600
    assert sf.torque_limit == bridge_limit
    if ctl.open_loop:
        assert ctl.manual_limit(1000) == "fixed choreography drive"
    ctl._step(ctl.blend[3]+ctl.blend[2]+.01)
    assert ctl.st.mode=="policy" and sf.torque_limit == expected
    if ctl.open_loop:
        assert ctl.manual_limit(1000) == "fixed choreography drive"
    ctl.st.target = ctl.neutrals["up"].copy()
    assert ctl.pose("down",returning=True) == "to down"
    if ctl.open_loop:
        assert ctl.manual_limit(1000) == "fixed choreography drive"
    assert sf.torque_limit == bridge_limit
    ctl.hold()
    assert sf.torque_limit == 300


@pytest.mark.parametrize("name", [
    "crab-hang3-walk-stride13-7v4-s0","walk-claws-up-bench1",
    "crab-hang3-grasp-block-drive-7v4-s0","crab-hang3-grasp-block-stride-7v4-s0",
    "crab-hang3-arms-up-swing-late2-7v4-s0","arms-up-swing-late2-smooth-trial",
    "crab-hang3-crab-dance-late2-7v4-s0","crab-dance-late2-wide-trial",
    "crab-hang3-salute2-late-7v4-s0","barrel-roll-measured-trial","backflip-measured-trial",
    "rave-gentle","rave-bob","rave-scuttle","rave-bow","rave-combined","rave-full",
])
def test_batch_8_actual_drive_writes_by_phase(name):
    """Check all simulated drive registers against the exact packaged service flags."""
    import hd1910
    import server
    FLAGS = ["--plan-limit","60","--policy-limit","100","--gait-trial-limit","100",
             "--backflip-limit","100","--roll-limit","100"]
    from types import SimpleNamespace
    sf = server.drive_limits(server.parse_args(FLAGS))
    sf.write_gap_s = sf.stagger_s = 0.
    port, _, ctl = rig(safety=sf)
    def limit(expected):
        assert ctl.snapshot()["torque_limit"] == expected
        assert len(port.servos) == 22
        assert {servo.get(hd1910.TORQUE_LIMIT) for servo in port.servos.values()} == {expected}
    ctl.torque_on()
    limit(300)
    ctl.st.target = ctl.neutrals["down"].copy()
    ctl.policy = SimpleNamespace(name=name,task=name,base=lambda *args: ctl.neutrals["up"],
                                 moves=[],steered=False,command_scale=np.zeros(3))
    ctl.open_loop = name.startswith("rave-")
    assert ctl.pose("policy:"+name,then="policy").startswith("to policy:")
    limit(510 if ctl.open_loop else 600)
    ctl._step(ctl.blend[3]+ctl.blend[2]+.01)
    assert ctl.st.mode == "policy"
    limit(510 if ctl.open_loop else 1000)
    ctl.st.target = ctl.neutrals["up"].copy()
    assert ctl.pose("down",returning=True) == "to down"
    limit(510 if ctl.open_loop else 600)
    ctl.hold()
    limit(300)


@pytest.mark.parametrize("open_loop, requested, cap", [(False, 1000, 1000), (False, 700, 700), (True, 600, 1000)])
def test_policy_drive_stays_within_its_phase_and_maximum(open_loop, requested, cap):
    from types import SimpleNamespace
    port, _, ctl = rig()
    ctl.torque_on()
    ctl.st.target = ctl.neutrals["down"].copy()
    up = ctl.neutrals["up"].copy()
    ctl.policy = SimpleNamespace(name="test", task="test", base=lambda *args: up)
    ctl.open_loop = open_loop
    ctl.safety.max_torque_limit = cap
    def check(v):
        assert ctl.safety.torque_limit == v
        assert {s.get(hd.TORQUE_LIMIT) for s in port.servos.values()} == {min(v, cap)}
    assert ctl.pose("policy:test", then="policy") == "to policy:test"
    check(600)
    ctl._step(ctl.blend[3] + ctl.blend[2] + .01)
    assert ctl.st.mode == "policy"
    check(requested)
    assert ctl.pose("up", returning=True) == "to up"
    check(600)
    ctl.hold()
    check(300)
    ctl.st.target = ctl.neutrals["down"].copy()  # an ordinary blend within this posture
    ctl.set_torque_limit(requested)
    assert ctl.pose("home") == "to home"
    check(300)
    limits = ctl.snapshot()["limits"]
    assert (limits["policy_percent"], limits["motion_percent"], limits["bench_percent"]) == (100, 60, 30)


def test_torque_limit_drops_back_after_a_policy():
    port, _, ctl = rig()
    ctl.torque_on()
    ctl.set_torque_limit(800)
    ctl.st.mode = "policy"
    ctl.hold("test")
    assert ctl.safety.torque_limit == 300 and all(f.get(hd.TORQUE_LIMIT) == 300 for f in port.servos.values())


@pytest.mark.parametrize("run", ["crab-hang2-crab-dance-wide2-s0", "crab-hang2-arms-up-swing-wide-s0"])
def test_style_reference_matches_robogym(run):
    """The runtime's numpy rhythm reference against robogym's own, for each move, over a cycle."""
    d = HERE.parents[2] / "gym" / "runs" / run
    if not (d / "policy.json").exists():
        pytest.skip("run not on this machine")
    sys.path.insert(0, str(HERE.parents[2] / "gym"))
    from robogym.robot import load_robot
    from robogym.tasks import load_task, style_moves, style_reference, task_home
    from style import Style
    m = json.loads((d / "policy.json").read_text())
    robot = load_robot(str(HERE.parents[2] / "gym/robots/crab-hd1910-hang.toml"), n_variants=1)
    task = load_task(m["task"])
    home = task_home(robot, task)
    assert np.allclose(home, m["home"], atol=1e-4)
    ours = Style(m["style"], m["joints"], m["home"], m["home_height_m"])
    theirs = style_moves(robot, task)
    for k, table in enumerate(theirs["tables"]):
        ours.move = k
        for ph in np.linspace(0, 2 * np.pi, 13):
            want = style_reference(np, table, home, np.array([ph]), np.zeros((1, 3)))[0]
            assert np.allclose(ours.reference(ph, np.zeros(3)), want, atol=1e-4), (k, ph)


@pytest.mark.parametrize("run", ["crab-hang2-salute2-ref-s0", "crab-hang3-salute2-late-7v4-s0"])
def test_salute_script_exported_and_played(tmp_path, run):
    """The salute's scripted motion goes beside the policy (put_policy.export_reference) and is played: open-loop,
    the targets are the script itself, lead_s ahead; the policy ends in a hold at its training episode's end."""
    run = HERE.parents[2] / "gym" / "runs" / run
    if not (run / "policy.json").exists():
        pytest.skip("run not on this machine")
    import shutil
    sys.path.insert(0, str(HERE.parents[2] / "gym"))
    from put_policy import export_reference
    from robogym.tasks import load_task
    task = load_task(json.loads((run / "config.json").read_text())["task"])
    for f in ("policy.onnx", "policy.json"):
        shutil.copy(run / f, tmp_path / f)
    (tmp_path / "bounds.json").write_text("{}")
    ref = np.load(export_reference(task, tmp_path / "reference.npz"))["joints"]
    assert ref.shape[1] == 22 and np.ptp(ref, 0).max() > 1.0           # the claw really moves
    _, _, ctl = rig()
    ctl.torque_on()
    ctl.rate = 100.0
    ctl.st.target = np.clip(ROBOT["home"], ctl.lo, ctl.hi)    # standing, as a policy starts (no bridge)
    assert ctl.start_policy(str(tmp_path), 0.3, open_loop=True).startswith("to policy:")
    t = run_frames(ctl, 20)
    assert ctl.st.mode == "policy" and ctl.policy.ref is not None
    ctl.last_msg = time.monotonic() + 1e6
    seen = []
    while ctl.st.mode == "policy":
        k = int(min((ctl.ref_t + ctl.policy.ref["lead"]) / ctl.dt + 0.5, len(ref) - 1))
        t = run_frames(ctl, 1, t)
        if ctl.st.mode == "policy":
            seen.append(np.abs(ctl.st.target - np.clip(ref[k], ctl.lo, ctl.hi)).max())
    assert max(seen) < 1e-6 and len(seen) > 150, ctl.st.note           # the script, step by step, for ~3.8 s
    assert ctl.st.mode == "hold" and "done" in ctl.st.note
    ctl.st.target = np.clip(ROBOT["home"], ctl.lo, ctl.hi)             # and with its network: to the end, no fault
    assert ctl.start_policy(str(tmp_path), 0.3).startswith("to policy:")
    run_frames(ctl, 20 + len(seen) + 20 + round(ctl.safety.settle_s / ctl.dt), t)
    assert ctl.st.mode == "hold" and "done" in ctl.st.note, ctl.st.note


def test_torque_on_refused_outside_stored_limits():
    """A servo lying outside the angle limits stored in it would jump to them at torque-on (LR_J0 on 2026-12-10:
    reading 1682, its minimum 1967): torque stays off and the page says which way to move it."""
    port, s, ctl = rig()
    sid = CAL["joints"]["LR_J0_joint"]["id"]
    port.servos[sid].set(hd.MIN_ANGLE, 1967)
    port.servos[sid].set(hd.MAX_ANGLE, 3026)
    port.servos[sid].pos = 1682.0
    port.servos[sid].set(hd.POS, 1682)
    r = ctl.torque_on()
    assert r.startswith("refused") and "LR_J0" in r and ctl.st.mode == "off"
    assert not any(f.get(hd.TORQUE) for f in port.servos.values())


def test_imu_calibration_from_the_page(tmp_path, monkeypatch):
    """Level, then nose down: the controller measures the chip-to-base rotation and starts using it."""
    import controller as cmod
    import shutil
    shutil.copy(HERE / "calibration.json", tmp_path / "calibration.json")
    monkeypatch.setattr(cmod, "__file__", str(tmp_path / "controller.py"))
    _, _, ctl = rig(verified=False)
    R = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1.0]])
    th = np.radians(30)

    class Chip:   # a still IMU whose chip reads R.T @ (the base's up)
        error, R_ = None, np.eye(3)
        grav_chip = R.T @ np.array([0, 0, 9.81])
        def age(self): return 0.0
        def read(self): return np.zeros(3), np.array([0, 0, -1.0])
    ctl.imu = Chip()
    assert ctl.imu_calibrate("level").startswith("level read")
    ctl.imu.grav_chip = R.T @ (9.81 * np.array([-np.sin(th), 0, np.cos(th)]))
    assert ctl.imu_calibrate("nose").startswith("IMU calibrated") and ctl.imu_verified
    assert np.allclose(json.loads((tmp_path / "calibration.json").read_text())["imu"]["R"], R)


def _arms_up(ctl):
    """A posture like the swing's: both claws raised 1 rad, the middle knees 0.5 rad more open."""
    home = np.clip(ROBOT["home"], ctl.lo, ctl.hi)
    up = home.copy()
    J = ROBOT["joints"]
    for i, j in enumerate(J):
        if j[:2] in ("LF", "RF") and j[3:5] in ("J1",):
            up[i] += 1.0 if home[i] < 0 else -1.0
        if j[:2] in ("LM", "RM") and j[3:5] == "J2":
            up[i] += 0.5 if home[i] < 0 else -0.5
    return home, np.clip(up, ctl.lo, ctl.hi)


def _bridge_to(ctl, up):
    ctl.policy = type("P", (), {"base": lambda self, *a: up, "name": "swing"})()
    return ctl.pose("policy:swing", 2.0, then="hold")


def test_posture_bridge_moves_one_group_at_a_time_at_plan_limit():
    port, _, ctl = rig()
    ctl.torque_on()
    home, up = _arms_up(ctl)
    J = ROBOT["joints"]
    lf = np.array([j.startswith("LF") for j in J])
    rf = np.array([j.startswith("RF") for j in J])
    legs = ~(lf | rf)
    ctl.st.target, ctl.goal = home.copy(), home.copy()
    ctl.pose("home", 1.0)                     # nothing to bridge: a plain blend at the bench limit
    assert ctl.blend[5] is False and ctl.safety.torque_limit == 300
    ctl.hold("t")
    ctl.st.target, ctl.goal = home.copy(), home.copy()
    _bridge_to(ctl, up)                       # raising the claws: the legs, then LF, then RF
    f, pose, T, t0, then, bridged = ctl.blend
    each = ctl.safety.bridge_each_s
    assert bridged and T == pytest.approx(3 * each + 0.3)
    assert ctl.safety.torque_limit == 600 and all(v.get(hd.TORQUE_LIMIT) == 600 for v in port.servos.values())
    seen = {}
    for k in range(1, int(T / ctl.dt) + 100):
        ctl._step(t0 + k * ctl.dt)
        for slot in range(3):
            if k == round((slot + 0.9) * each / ctl.dt):
                seen[slot] = ctl.st.target.copy()
    assert np.allclose(seen[0][lf | rf], home[lf | rf]) and not np.allclose(seen[0][legs], home[legs])
    assert np.allclose(seen[1][legs], up[legs]) and np.allclose(seen[1][rf], home[rf])
    assert not np.allclose(seen[1][lf], home[lf])
    assert np.allclose(seen[2][lf], up[lf])
    assert np.allclose(ctl.st.target, up, atol=1e-6) and ctl.st.mode == "hold"
    assert ctl.safety.torque_limit == 300      # back to the bench limit once there
    ctl.pose("home", 1.0)                      # and back down: lowering, the arms first
    assert ctl.blend[5] is True and ctl.blend[0](0.9 * each)[legs] == pytest.approx(up[legs])


def test_posture_bridge_holds_when_tipped():
    _, _, ctl = rig(tilt=[0, 9.81, 0.5])
    ctl.torque_on()
    home, up = _arms_up(ctl)
    ctl.st.target, ctl.goal = home.copy(), home.copy()
    _bridge_to(ctl, up)
    ctl._step(ctl.blend[3] + ctl.dt)
    assert ctl.st.mode == "hold" and ctl.safety.torque_limit == 300


def test_imu_asks_for_fast_reports_and_measures_their_rate():
    """The thread asks the BNO085 for 100 Hz reports and counts how often the gyro value really changes."""
    import hardware
    assert hardware.REPORT_US == 20_000 and hardware.POLL_S < hardware.REPORT_US / 1e6     # 50 Hz (2026-12-14)
    k = {"n": 0}

    def source():                       # a new value every 3rd poll
        k["n"] += 1
        return [k["n"] // 3 * 0.01, 0, 0], [0, 0, 9.81]
    imu = hardware.Imu(np.eye(3), source=source)
    time.sleep(0.5)
    imu.close()
    poll = 1 / hardware.POLL_S
    assert 0.1 * poll < imu.rate_hz() < 0.5 * poll and imu.fresh_age() < 0.1


def test_log_has_load_and_current_one_limb_a_frame(tmp_path):
    """After each frame's writes, one limb's load, current, voltage, temperature and status are read (one 15-byte
    SYNC READ) and logged with the frame, NaN for the others; the positions' read before the policy stays 2 bytes.
    Each logged frame also has the torque limit then."""
    port, s, ctl = rig()
    for i, sv in port.servos.items():        # a known load and current on every servo
        sv.set(hd.LOAD, 1024 + 250)           # -250: 25 % drive the other way (sign in bit 10)
        sv.set(hd.CURRENT, 40)                # 40 x 6.5 = 260 mA
        sv.set(hd.VOLT, 74)
    ctl.log_dir = tmp_path
    ctl.torque_on()
    port.reads = []
    t = time.monotonic()
    for k in range(len(ctl.groups)):
        ctl._step(t + k * ctl.dt)
        ctl._read_effort(time.monotonic())
        ctl._record(t + k * ctl.dt)
    ctl.flush_log()
    d = np.load(next(tmp_path.glob("run_*.npz")))
    cols = list(d["columns"])
    F = d["frames"]
    assert list(d["modes"])[int(F[-1, cols.index("mode")])] == "hold"
    for k, limb in enumerate(ctl.groups):     # frame k has limb k's effort and only it
        for i, j in enumerate(ROBOT["joints"]):
            v = F[k, cols.index(f"load_{j}")]
            assert (v == -250) if i in limb else np.isnan(v)
            if i in limb:
                assert F[k, cols.index(f"current_mA_{j}")] == 260 and F[k, cols.index(f"volt_{j}")] == pytest.approx(7.4)
    assert (F[:, cols.index("torque_limit")] == 300).all()
    assert all(ctl.st.health[j]["load"] == -250 for j in ROBOT["joints"])     # the page's table, every servo
    late = time.monotonic() - 1.0                 # a frame already past its budget: no effort read
    ctl._read_effort(late)
    assert ctl.effort_skipped == 1 and np.isnan(ctl.effort["load"]).all()


def test_studio_probe_reads_the_runtimes_state():
    """Robot Studio's Hardware tab: studio_probe.from_runtime turns the runtime's /state (snapshot + bus IDs) into its
    adapter, IMU and servos, keyed by bus ID, without opening the UART."""
    import studio_probe
    port, s, ctl = rig()
    for sv in port.servos.values():
        sv.set(hd.LOAD, 120)
        sv.set(hd.VOLT, 74)
    ctl.torque_on()
    ctl._step(time.monotonic())
    for _ in ctl.groups:
        ctl._read_effort(time.monotonic())
    st = json.loads(json.dumps({**ctl.snapshot(), "ids": [int(i) for i in s.ids]}))
    got = studio_probe.from_runtime(st)
    assert got["adapter"]["responding"] == got["adapter"]["expected"] == 22 and got["adapter"]["state"] == "online"
    lf0 = got["servos"]["10"]
    assert lf0["joint"] == "LF_J0" and lf0["state"] == "online" and lf0["load_pct"] == 12.0 and lf0["voltage_v"] == 7.4
    assert "hold" in got["runtime"] and "30 %" in got["runtime"]
    st["missing"] = ["RF_J4_joint"]
    got = studio_probe.from_runtime(st)
    assert got["servos"]["44"]["state"] == "disconnected" and got["adapter"]["state"] == "fault"


def test_getup_from_flat_chooses_the_zero_planner():
    """Lying with the limbs out flat (every joint at zero): "getup" takes analysis/zero_planner.py's staged get-up at
    plan torque, starting from the readings and ending in the standing pose; the crouch start keeps the crouch's."""
    if not (HERE.parent / "analysis" / "zero_planner.py").exists():
        pytest.skip("zero_planner.py not here")
    _, s, ctl = rig()
    ctl.torque_on()
    for i, sid in enumerate(s.ids):
        sv = s.bus.port.servos[int(sid)]
        sv.pos = float(s.to_raw(np.zeros(len(s.ids)))[i])
        sv.set(hd.GOAL, int(sv.pos))
    run_frames(ctl, 3)
    ctl.st.target = np.array(ctl.st.q); ctl.goal = np.array(ctl.st.q)
    r = ctl.plan_move("getup")
    assert ctl.st.mode == "plan" and ctl.plan[3] == "getup from flat", r
    assert ctl.safety.torque_limit == 600
    plan, T, t0, _ = ctl.plan
    # the first targets are the readings, clipped to the joints' limits (the arm yaws start at +-0.075 rad)
    assert 5 < T < 6 and np.abs(plan(0.0) - np.array(ctl.st.q)).max() < 0.08
    assert plan(.8)[ctl.joints.index("LF_J0_joint")] < -.6
    assert plan(.8)[ctl.joints.index("RF_J0_joint")] > .6
    ctl.rate = 100.0
    t = t0
    while ctl.st.mode == "plan":
        t += ctl.dt
        ctl._step(t)
    assert ctl.st.note == "getup from flat done" and ctl.safety.torque_limit == 300
    assert np.abs(np.array(ctl.st.target) - np.array(ctl._kin().home)).max() < 0.03     # the claws end 0.02 off


def test_health_read_gets_a_slot_when_every_frame_is_busy():
    """On the robot (2026-12-14) torque-on frames ran past effort_by_s nearly every frame, no servo's health was read
    for a second and health_max_s switched torque off 3 s after torque-on. A limb whose health is older than
    health_due_s is read even in a busy frame, so every servo's health stays younger than health_max_s."""
    port, s, ctl = rig()
    ctl.torque_on()
    # every frame past its spare-time budget (effort_by_s) but with room for one read before health_by_s
    late = lambda: time.monotonic() - (ctl.safety.effort_by_s + ctl.safety.health_by_s) / 2
    ctl._read_effort(late())
    assert ctl.effort_skipped == 1                 # fresh from torque-on: spare time only
    ctl.health_times[:] -= ctl.safety.health_due_s + 0.05
    for _ in ctl.groups:
        ctl._read_effort(late())
    assert ctl.effort_skipped == 1                 # every limb read although each frame was busy
    assert (time.monotonic() - ctl.health_times < ctl.safety.health_due_s).all()
    ctl._read_effort(late())
    assert ctl.effort_skipped == 2                 # and back to spare time once they are fresh
    assert ctl.safety.health_due_s + len(ctl.groups) * ctl.dt < ctl.safety.health_max_s
    ctl.health_times[:] -= ctl.safety.health_due_s + 0.05     # a frame already past health_by_s: next frame
    ctl._read_effort(time.monotonic() - ctl.safety.health_by_s - 0.001)
    assert ctl.effort_skipped == 3


def test_imu_reader_survives_bad_reports_and_reopens():
    """One malformed BNO085 packet (KeyError: 0 from the library, on the robot 2026-12-14) killed the reader for good.
    It is skipped now; a run of failures reopens the driver, and the error clears when good reports come back."""
    import hardware
    k = {"n": 0, "fail_from": None}

    def source():
        k["n"] += 1
        if k["n"] % 7 == 0 or (k["fail_from"] and k["n"] < k["fail_from"] + 60):
            raise KeyError(0)
        return [k["n"] * 0.01, 0, 0], [0, 0, 9.81]
    imu = hardware.Imu(np.eye(3), source=source)
    try:
        time.sleep(0.3)
        assert imu.bad_reads > 0 and imu.error is None and imu.rate_hz() > 0 and imu.age() < 0.1
        k["fail_from"] = k["n"]                    # a long run of bad reads: error set, the driver opened again
        end = time.monotonic() + 2
        while imu.opens < 2 and time.monotonic() < end:
            time.sleep(0.01)
        assert imu.opens >= 2
        end = time.monotonic() + 2
        while (imu.error or imu.age() > 0.05) and time.monotonic() < end:
            time.sleep(0.01)
        assert imu.error is None and imu.age() < 0.1 and "KeyError" in imu.last_error
    finally:
        imu.close()


def test_a_spurious_write_timeout_is_counted_not_fatal():
    """pyserial raises SerialTimeoutException after os.write took the packet (the robot, 2026-12-14: torque cut after
    45 s of hold). One is counted and the frame goes on; WRITE_TIMEOUTS_PER_S inside a second are raised."""
    import hardware

    class SerialTimeoutException(Exception):
        pass
    port, s, ctl = rig()
    ctl.torque_on()
    write = port.write
    fail = {"n": 0}

    def flaky(pkt):
        write(pkt)                                  # the packet goes out, then the timeout
        if fail["n"]:
            fail["n"] -= 1
            raise SerialTimeoutException("Write timeout")
    port.write = flaky
    fail["n"] = 1
    ctl._step(time.monotonic())
    assert ctl.st.mode == "hold" and s.errors["write_timeout"] == 1
    fail["n"] = hardware.WRITE_TIMEOUTS_PER_S
    with pytest.raises(SerialTimeoutException):
        for _ in range(hardware.WRITE_TIMEOUTS_PER_S):
            s.write_targets(ctl.st.target, ctl.groups)


def test_watchdog_records_where_a_stall_happened(tmp_path):
    """2026-12-15 diagnostics: a frame held up past stall_report_s has every thread's stack recorded (page, log,
    logs/stalls.txt), so a 168 ms gap on the robot says where it was spent."""
    port, s, ctl = rig()
    ctl.log_dir = tmp_path
    ctl.start()
    try:
        ctl.torque_on()
        time.sleep(0.1)
        with ctl.lock:                               # a request holding the lock: the loop can't start a frame
            time.sleep(0.25)
        end = time.monotonic() + 1
        while not ctl.stalls and time.monotonic() < end:
            time.sleep(0.01)
        rec = ctl.stalls[-1]
        assert rec["ms"] >= 60 and "control" in rec["stacks"] and ctl.counts["stalls_recorded"] >= 1
        assert (tmp_path / "stalls.txt").read_text().strip()
        snap = json.loads(json.dumps(ctl.snapshot()))          # the page's /state stays plain JSON
        assert snap["stalls"] and "counts" in snap
    finally:
        ctl.close()


def test_log_has_the_frame_marks_and_the_events(tmp_path):
    port, s, ctl = rig()
    ctl.log_dir = tmp_path
    ctl.torque_on()
    t = time.monotonic()
    for k in range(5):
        ctl.frame_t0 = t + k * ctl.dt
        ctl.t_read = ctl.t_written = ctl.t_effort = None
        ctl._step(ctl.frame_t0)
        ctl._record(ctl.frame_t0)
    ctl.flush_log()
    d = np.load(next(tmp_path.glob("run_*.npz")))
    cols = list(d["columns"])
    assert all(m in cols for m in ctl.MARKS) and len(cols) == d["frames"].shape[1]
    assert any("servos on" in e for e in d["events"]) and "bus_errors" in json.loads(str(d["counts"]))


def test_diag_bus_and_imu_phases_run_on_the_fake():
    """diag.py's bus phase reads as the runtime does and counts misses per ID and whole-bus misses; its IMU phase
    reports rate, bad reads and staleness (here on the fake bus and a test source)."""
    import diag
    port, s, _ = rig()
    tp = diag.TimedPort(port)
    s.bus.port = tp
    lost = port.servos.pop(s.ids[3])
    ph = diag.bus_phase(s, tp, 0.3, "test")
    assert ph["frames"] > 5 and ph["misses_by_id"] == {int(s.ids[3]): ph["frames"]} and ph["whole_bus_misses"] == 0
    assert ph["write_ms"]["max"] is not None
    port.servos[s.ids[3]] = lost
    assert diag.i2c_clock_hz() is None or diag.i2c_clock_hz() > 0


def test_analyse_logs_summarises_a_run(tmp_path):
    import analyse_logs
    port, s, ctl = rig()
    ctl.log_dir = tmp_path
    ctl.torque_on()
    t = time.monotonic()
    for k in range(5):
        ctl.frame_t0 = t + k * ctl.dt
        ctl._step(ctl.frame_t0)
        ctl._record(ctl.frame_t0)
    ctl.flush_log()
    text = analyse_logs.summarise(next(tmp_path.glob("run_*.npz")))
    assert "5 frames" in text and "modes: hold" in text and "marks:" in text and "servos on" in text


def test_a_policy_studio_does_not_show_is_named_when_it_is_copied(tmp_path):
    """The robot's policies and Robot Studio's skills stay the same (the user, 2026-12-15)."""
    import put_policy
    runs = put_policy.REPO / "gym/runs"
    for task in ("walk-stride13", "arms-up-swing-late2", "crab-dance-late2"):       # the three for 15 Dec
        assert put_policy.studio_gaps(runs / f"crab-hang3-{task}-7v4-s0") == []
    (tmp_path / "config.json").write_text(json.dumps({"task": "walk-v4-smooth2"}))
    gaps = put_policy.studio_gaps(tmp_path)
    assert len(gaps) == 2 and "robot.toml" in gaps[0] and "gitignore" in gaps[1]


@pytest.mark.parametrize("outcome", ["fresh", "expired", "hold", "stop", "lower", "link", "flip", "invalid", "flip-invalid"])
def test_imu_pause_respects_freshness_commands_and_faults(outcome):
    from types import SimpleNamespace
    _, s, ctl = rig()
    assert ctl.torque_on()=="22 servos on"
    t = run_frames(ctl, 2)
    p = SimpleNamespace(steered=True, task="walk-stride13", name="walk", moves=[], command_scale=np.ones(3))
    ctl.policy, ctl.st.mode, ctl.resting, ctl.started_at = p, "policy", True, t
    ctl.set_torque_limit(600)
    target = ctl.st.target.copy()
    ctl.last_msg = t
    if outcome.startswith("flip"):
        ctl.turn = object()
    read_imu = ctl.imu.read
    if outcome.endswith("invalid"):
        ctl.imu.read = lambda: (np.zeros(3), np.zeros(3))
    ctl.imu.ages = lambda: (.016, .014) if outcome.endswith("invalid") else (.108, .093)
    if not outcome.endswith("invalid"):
        assert ctl.snapshot()["imu_paused"] == (outcome != "flip")
    write = s.write_targets
    s.write_targets = lambda *a, **k: pytest.fail("wrote motion during an IMU outage")
    ctl._step(t)
    if outcome.startswith("flip"):
        assert ctl.st.mode == "hold" and ctl.fault
        return
    ctl.imu.restarting = True
    ctl.imu.ages = lambda: (.311, .333)
    run_frames(ctl, 12, t+ctl.dt)
    assert ctl.snapshot()["imu_paused"] and ctl.st.mode == "policy"
    assert ctl.safety.torque_limit == 600 and np.array_equal(target, ctl.st.target)
    assert ctl.ref_t == 0 and ctl.policy is p and ctl.counts["imu_pauses"] == 1
    s.write_targets = write
    if outcome in ("hold", "stop", "lower"):
        getattr(ctl, outcome)()
    if outcome == "link":
        ctl.last_msg -= ctl.safety.link_hold_s+1.
    ctl.imu.ages = lambda: (.016, .014)
    ctl.imu.read = read_imu
    ctl.imu.restarting = False
    ctl._step(t+(.5 if outcome=="expired" else .26))
    assert not ctl.snapshot()["imu_paused"]
    if outcome in ("fresh", "invalid"):
        assert ctl.policy is p and ctl.st.mode == "policy" and not ctl.fault
        assert ctl.started_at == pytest.approx(t+.26,abs=1e-6,rel=0)
        assert ctl.safety.torque_limit == 600
    else:
        assert ctl.policy is None and ctl.st.mode == ("off" if outcome=="stop" else "hold")
        assert bool(ctl.fault) == (outcome in ("expired","lower"))
        assert (ctl.lowering is not None) == (outcome=="lower")


def test_invalid_imu_reports_cannot_clear_a_fault_or_start_motion():
    from types import SimpleNamespace

    _, _, ctl = rig()
    assert ctl.torque_on() == "22 servos on"
    t = run_frames(ctl, 2)
    read = ctl.imu.read
    ctl.imu.read = lambda: (np.zeros(3), np.array([0., np.nan, 0.]))
    assert ctl.pose("home") == "needs a fresh IMU"

    ctl.policy = SimpleNamespace(steered=True, task="walk-stride13", name="walk", moves=[], command_scale=np.ones(3))
    ctl.st.mode, ctl.last_msg = "policy", t
    ctl._step(t)
    assert ctl.st.mode == "policy" and ctl.snapshot()["imu_paused"]
    t += ctl.safety.policy_imu_pause_s + .01
    ctl.last_msg = t
    ctl._step(t)
    assert ctl.st.mode == "hold" and ctl.policy is None and "invalid IMU vectors" in ctl.fault
    assert ctl.safety.torque_limit == ctl.safety.bench_limit

    t += ctl.safety.fault_clear_s + .02
    ctl._step(t)
    assert ctl.fault and ctl.healthy_since is None
    ctl.imu.read = read
    ctl._step(t+.02)
    ctl._step(t+ctl.safety.fault_clear_s+.04)
    assert not ctl.fault and ctl.st.mode == "hold"


def test_a_walk_moves_only_while_the_stick_is_pushed(tmp_path):
    """The user, 15 Dec: a walk needs no tilt check, it is opt-in: letting go of the stick is what stops it."""
    _, _, ctl = rig()
    ctl.torque_on()
    run_frames(ctl, 3)
    calls = []

    def lie(up):
        ctl.imu.tilt = np.asarray(ctl.imu.R).T @ [0.0, 0.0, 9.81 * up]

    class Walk:
        name, task, steered, style, ref, moves = "walk", "walk", True, None, None, []
        home, scale, clip, filter, clock_hz = np.array(ctl.st.target), np.full(ctl.n, 0.1), 4.0, 0.3, 1.5
        command_scale, bounds = np.ones(3), np.c_[ctl.lo, ctl.hi]
        blocks, middle_inset_mm, reference_s = ["joint_vel"], 0, 0.0

        def act(self, obs):
            calls.append(1)
            return np.full(ctl.n, (-1.0) ** len(calls) * 2)

        def base(self, *a):
            return self.home

        def done(self, t):
            return False

    ctl.policy, ctl.st.mode, ctl.resting, ctl.let_go = Walk(), "policy", True, None
    t = run_frames(ctl, 10)
    assert not calls and ctl.st.mode == "policy"                    # started, not pushed: still

    def push(v, frames, t):
        for _ in range(frames):
            ctl.set_command(v, 0, 0)
            t = run_frames(ctl, 1, t)
        return t
    t = push(0.5, 10, t)
    assert len(calls) == 10
    lie(-1)                                                         # on its back, the stick still pushed: the user's call
    t = push(0.5, 5, t)
    assert len(calls) == 15 and ctl.st.mode == "policy"
    still = np.array(ctl.st.target)
    t = push(0.0, 5, t)                                             # let go while tipped: not one more step
    assert len(calls) == 15 and np.allclose(ctl.st.target, still) and ctl.snapshot()["resting"]
    lie(1)
    t = push(0.5, 5, t)
    ctl.safety.release_s = 0.2                                      # (the frames here run on a clock ahead of the link's)
    t = push(0.0, 20, t)                                            # let go upright: release_s to put the feet down
    assert 20 + 8 <= len(calls) <= 20 + 12 and ctl.resting
    n = len(calls)
    still = np.array(ctl.st.target)
    t = push(0.0, 20, t)
    assert len(calls) == n and np.allclose(ctl.st.target, still)
    ctl.policy.steered = False                                      # the dance, the swing, the salute: the check stays
    lie(-1)
    push(0.0, 1, t)
    assert ctl.st.mode == "hold" and "tipped" in ctl.st.note


@pytest.mark.parametrize("task", ["barrel-roll2-margin", "backflip2-rail", "backflip2-margin"])
def test_flip_crosses_inversion_without_tilt_hold_but_link_loss_still_holds(task):
    from types import SimpleNamespace
    _,_,ctl = rig(safety=Safety(stagger_s=0,write_gap_s=0))
    ctl.torque_on()
    now = run_frames(ctl,3)
    home = ctl.st.target.copy()
    calls = []
    def act(obs):
        calls.append(obs.copy())
        return np.zeros(ctl.n)
    ctl.policy = SimpleNamespace(task=task, name="flip", steered=False, home=home,
        scale=np.ones(ctl.n), clip=4., filter=1., clock_hz=0., command_scale=np.ones(3),
        bounds=np.c_[ctl.lo,ctl.hi], blocks=["gravity"], reference_s=2., style=None,
        act=act, base=lambda *args:home, done=lambda t:False)
    ctl.st.mode = "blend"
    ctl.blend = (lambda t:home,home,.3,now-.4,"policy",False)
    now = run_frames(ctl,2,now)
    ctl.imu.tilt = np.array([0.,0.,-9.81])
    now = run_frames(ctl,3,now)
    assert ctl.st.mode == "policy" and len(calls) == 4 and calls[-1][2] > .99
    assert ctl.turn.inverted and not ctl.turn.complete
    ctl.last_msg = now-ctl.safety.link_hold_s-.01
    run_frames(ctl,1,now)
    assert ctl.st.mode == "hold" and len(calls) == 4


@pytest.mark.parametrize("case", ["offset", "wide", "folded", "lag", "missing", "cut_short", "tipped",
                                  "no_turn", "reverse", "rock", "double", "spinning", "wrong_axis"])
def test_roll_return_uses_measured_landing_or_holds(case):
    from types import SimpleNamespace
    from neutral import Turn
    _, _, ctl = rig()
    ctl.torque_on()
    ctl.st.mode = "policy"
    ctl.policy = SimpleNamespace(task="barrel-roll2-margin", done=lambda t: case != "cut_short")
    ctl.turn = Turn.for_task(ctl.policy.task)
    if case != "no_turn":
        turns = {"double": -2, "reverse": 1, "rock": -.5}.get(case, -1)
        angles = np.linspace(0, turns*2*np.pi, 81)
        if case == "rock":
            angles = np.r_[angles, angles[::-1]]
        for angle in angles:
            g = [0., np.sin(angle), -np.cos(angle)]
            if case == "wrong_axis":
                g[:2] = g[1::-1]
            ctl.turn.sample(g, [1.,0.,0.], ctl.dt, True)
        for _ in range(25):
            ctl.turn.sample([0.,0.,-1.], [float(case=="spinning"),0.,0.], ctl.dt, True)
    ctl.return_pose = "down"
    ctl.st.q = ctl.neutrals["down"].copy()
    ctl.st.target = ctl.st.q.copy()
    ctl.st.ok = np.ones(ctl.n, bool)
    wrist = ctl.joints.index("LF_J3_joint")
    ctl.st.q[wrist] -= .9 if case == "folded" else .12
    if case == "wide":
        ctl.st.q[wrist] = ctl.neutrals["down"][wrist]-.32
        ctl.st.target[wrist] -= .35
    if case == "lag":
        ctl.st.target[wrist] += .11
    if case == "missing":
        ctl.st.ok[wrist] = False
    ctl.heartbeat()
    ctl._finish_policy([0., 1., 0.] if case == "tipped" else [0., 0., -1.])
    if case in ("offset","wide"):
        assert ctl.st.mode == "blend" and ctl.safety.torque_limit == 600
        curve, end, duration, *_ = ctl.blend
        np.testing.assert_allclose(curve(0), np.clip(ctl.st.q,ctl.lo,ctl.hi))
        np.testing.assert_allclose(curve(duration), ctl.neutrals["down"])
    else:
        assert ctl.st.mode == "hold" and ctl.blend is None and ctl.safety.torque_limit == 300


@pytest.mark.parametrize("outcome", ("recovered", "persistent", "disturbed", "lost_link", "lost_link_stale_imu"))
def test_verified_landing_waits_for_brief_encoder_loss(monkeypatch, outcome):
    from neutral import Landing

    _, servos, ctl = rig()
    assert ctl.torque_on() == "22 servos on"
    goal = ctl.neutrals["down"]
    start = goal.copy()
    start[ctl.joints.index("LF_J3_joint")] -= .30
    ctl.st.q, ctl.st.target = start, start.copy()
    ctl.st.mode = "blend"
    duration = .86
    t0 = time.monotonic()
    ctl.blend = (Landing(start,goal,duration), goal, duration, t0, "returned down", True)
    ctl.set_torque_limit(ctl.safety.motion_limit)
    feedback = np.ones(ctl.n, dtype=bool)
    monkeypatch.setattr(servos, "read_state", lambda **_: (servos.to_raw(ctl.st.target), feedback.copy()))
    ctl.last_msg = t0
    ctl._step(t0+ctl.dt)
    target = ctl.st.target.copy()
    feedback[0] = False

    if outcome == "disturbed":
        monkeypatch.setattr(ctl.imu, "read", lambda: (np.zeros(3), np.array([0., .4, -np.sqrt(.84)])))
    if outcome.startswith("lost_link"):
        ctl.last_msg -= ctl.safety.link_stop_s + .01
    if outcome == "lost_link_stale_imu":
        monkeypatch.setattr(ctl.imu, "ages", lambda: (.12, .11))
    last_measured = ctl.st.q.copy()
    ctl._step(t0+2*ctl.dt)
    if outcome == "disturbed" or outcome.startswith("lost_link"):
        assert ctl.st.mode == "hold" and ctl.safety.torque_limit == 300
        assert ctl.st.note == ("landing disturbed" if outcome == "disturbed" else "landing link lost")
        np.testing.assert_array_equal(ctl.st.target,np.clip(last_measured,ctl.lo,ctl.hi))
        return
    np.testing.assert_array_equal(ctl.st.target,target)
    assert ctl.st.mode == "blend" and ctl.safety.torque_limit == 600
    for frame in range(3,2+ctl.safety.ride_misses):
        ctl.last_msg = t0+frame*ctl.dt
        ctl._step(ctl.last_msg)
        np.testing.assert_array_equal(ctl.st.target,target)
    assert ctl.blend[3] == pytest.approx(t0+ctl.safety.ride_misses*ctl.dt, abs=1e-8, rel=0.)
    if outcome == "persistent":
        ctl._step(t0+(2+ctl.safety.ride_misses)*ctl.dt)
        assert ctl.st.mode == "hold" and "invalid servo feedback" in ctl.fault
    else:
        feedback[:] = True
        for frame in range(2+ctl.safety.ride_misses,60):
            ctl.last_msg = t0+frame*ctl.dt
            ctl._step(ctl.last_msg)
            if ctl.st.mode == "hold":
                break
        assert ctl.st.mode == "hold" and ctl.st.note == "done, returned down" and not ctl.fault
        assert ctl.safety.torque_limit == 300
        np.testing.assert_array_equal(ctl.st.target,goal)


@pytest.mark.parametrize("origin", ["down", "up"])
def test_timed_dance_returns_to_start_and_hold_cancels(origin):
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.torque_on()
    run_frames(ctl, 3)
    dest = ctl.neutrals[origin]
    def finish():
        ctl.st.mode = "policy"
        ctl.policy = SimpleNamespace(steered=False,name="dance")
        ctl.st.target = ctl.neutrals["up"].copy()
        ctl.st.target[1] += .11
        ctl.return_pose = origin
        ctl.duration_s, ctl.started_at = 1., time.monotonic()-2
        ctl.heartbeat()
        ctl._step(time.monotonic())
        assert ctl.st.mode == "blend" and ctl.st.note == f"returning {origin}"
        assert ctl.safety.torque_limit == 600
        return ctl.blend[3]
    finish()
    ctl.hold()
    held = ctl.st.target.copy()
    run_frames(ctl, 10)
    assert ctl.st.mode == "hold" and np.allclose(held,ctl.st.target)
    now = finish()
    ctl.last_msg = now+100
    run_frames(ctl, int(ctl.blend[2]/ctl.dt)+10,now)
    assert ctl.st.mode == "hold" and ctl.st.note == f"done, returned {origin}"
    assert np.allclose(ctl.st.target,dest)
    assert ctl.safety.torque_limit == ctl.safety.bench_limit


def test_smooth_swing_from_raised_neutral_places_legs_before_adjusting_arms():
    from types import SimpleNamespace

    _, _, ctl = rig()
    ctl.torque_on()
    start = ctl.neutrals["up"].copy()
    goal = start.copy()
    leg = ctl.joints.index("LM_J1_joint")
    arm = ctl.joints.index("LF_J2_joint")
    goal[leg] += .10
    goal[arm] += .40
    ctl.st.target = start
    ctl.return_pose = "up"
    ctl.policy = SimpleNamespace(name="arms-up-swing-late2-smooth-trial", base=lambda *_: goal)

    ctl.pose("policy:swing", then="policy")

    curve, target, total, *_ = ctl.blend
    first_phase = curve(ctl.safety.bridge_each_s)
    assert first_phase[leg] == pytest.approx(target[leg])
    assert first_phase[arm] == pytest.approx(start[arm])
    np.testing.assert_allclose(curve(total), target)
    assert total <= 2.


def test_full_drive_walk_limits_only_the_onset_and_releases_immediately():
    _, _, ctl = rig()
    ctl.set_command(1., -.5, .2)
    for i in range(1, 11):
        np.testing.assert_allclose(ctl._walk_command(), np.array([1., -.5, .2])*i/10)
    np.testing.assert_array_equal(ctl.command, [1., -.5, .2])
    ctl.set_command(-.9, 0., 0.)
    np.testing.assert_allclose(ctl._walk_command(), [-.9, 0., 0.])
    ctl.set_command(0., 0., 0.)
    assert not ctl._walk_command().any()
    ctl.set_command(0., 1., 0.)
    np.testing.assert_allclose(ctl._walk_command(), [0., .1, 0.])


def test_raised_handoff_limits_only_fresh_middle_knees_during_forward_exit():
    _, _, ctl = rig()
    left, right = [axes[2] for axes in ctl.middle_axes]
    ctl.st.q = ctl.neutrals["up"].copy()
    original = ctl.st.q + .2
    valid = np.ones(ctl.n, dtype=bool)
    valid[right] = False
    want = original.copy()
    ctl._raised_handoff_target(want, [.8, 0., 0.], 0., valid)
    ctl._raised_handoff_target(want, [0., -.8, 0.], .02, valid)
    np.testing.assert_array_equal(want, original)
    ctl._raised_handoff_target(want, [.8, 0., 0.], .04, valid)
    expected = original.copy()
    expected[left] = ctl.st.q[left] + .1
    np.testing.assert_allclose(want, expected)
    want = original.copy()
    ctl._raised_handoff_target(want, [.8, 0., 0.], .32, valid)
    np.testing.assert_array_equal(want, original)


def test_raised_handoff_deadline_excludes_the_imu_pause():
    _, _, ctl = rig()
    ctl.st.mode = "policy"
    ctl.raised_handoff_until = 1.11
    ctl.raised_handoff_yaw_until = 1.03
    ctl.imu_stale_since = 1.
    ctl._resume_imu(1.26)
    assert ctl.raised_handoff_until == pytest.approx(1.37)
    assert ctl.raised_handoff_yaw_until == pytest.approx(1.29)
    assert ctl.imu_stale_since is None


@pytest.mark.parametrize("side", [-.8, .8])
def test_raised_handoff_extends_knee_limit_and_tapers_rear_yaw_only_after_right(side):
    from types import SimpleNamespace

    _, _, ctl = rig()
    ctl.policy = SimpleNamespace(raised_handoff_rear_yaw=True)
    ctl.st.q = ctl.neutrals["up"].copy()
    original = ctl.st.q + .2
    valid = np.ones(ctl.n, dtype=bool)
    want = original.copy()
    ctl._raised_handoff_target(want, [0., side, 0.], .02, valid)
    ctl._raised_handoff_target(want, [.8, 0., 0.], .04, valid)
    hips = [axes[0] for axes in ctl.rear_axes]
    np.testing.assert_allclose(want[hips] - ctl.st.q[hips], .11 if side < 0 else .2)
    want = original.copy()
    ctl._raised_handoff_target(want, [.8, 0., 0.], .36, valid)
    knees = [axes[2] for axes in ctl.middle_axes]
    np.testing.assert_allclose(want[knees] - ctl.st.q[knees], .10 if side < 0 else .20)


@pytest.mark.parametrize("intermediate,delay,starts", [
    ((.5, -.5, 0.), .16, True),
    ((.5, -.5, 0.), .23, False),
    ((0., 0., 0.), .08, False),
    ((.4, -.4, .45), .08, False),
])
def test_raised_handoff_remembers_only_a_brief_forward_diagonal(intermediate, delay, starts):
    from types import SimpleNamespace

    _, _, ctl = rig()
    ctl.policy = SimpleNamespace(raised_handoff_diagonal=True, raised_handoff_rear_yaw=True)
    ctl.st.q = ctl.neutrals["up"].copy()
    want = ctl.st.q + .2
    valid = np.ones(ctl.n, dtype=bool)
    ctl._raised_handoff_target(want, [0., -.8, 0.], 1., valid)
    ctl._raised_handoff_target(want, intermediate, 1.06, valid)
    ctl._raised_handoff_target(want, intermediate, 1.+delay, valid)
    ctl._raised_handoff_target(want, [.8, -.18, 0.], 1.+delay+.02, valid)
    deadline = ctl.raised_handoff_until
    assert (deadline > 0) == starts
    ctl._raised_handoff_target(want, [.8, 0., 0.], 1.+delay+.04, valid)
    assert ctl.raised_handoff_until == deadline


@pytest.mark.parametrize("side", [-.5, .5])
def test_raised_mixed_steering_supports_both_diagonals_and_preserves_input(side):
    from types import SimpleNamespace
    _, _, ctl = rig()
    p = ctl.policy = SimpleNamespace(task="walk-claws-up-track", home=ctl.neutrals["up"].copy(),
                                     raised_stride=True, raised_steering=True)
    ctl.walk_gain = 1.
    ctl.command[:] = [.5, side, 0.]
    np.testing.assert_allclose(ctl._walk_command(), [.325, .85*side, 0.])
    np.testing.assert_array_equal(ctl.command, [.5, side, 0.])
    knees = [axes[2] for axes in ctl.middle_axes]
    for request, inset in (([.5,side,0.], .25), ([.7,0.,-.7], .25), ([-1.,0.,0.], .28),
                           ([0.,side,0.], .30), ([1.,0.,0.], .10)):
        ctl.command[:] = request
        for i in range(12):
            center = ctl._raised_base(p, i*ctl.dt)
        np.testing.assert_allclose((center-p.home)[knees], [-inset, inset])
    ctl.command[:] = 0.
    np.testing.assert_array_equal(ctl._walk_command(), np.zeros(3))


def test_raised_braking_limits_target_lead_and_finishes_at_neutral():
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.policy = SimpleNamespace(task="walk-claws-up-track", raised_steering=True)
    goal = ctl.neutrals["up"].copy()
    start = goal + .25
    ctl.rest_plan = (0., start, goal)
    ctl.st.target = start.copy()
    ctl.st.q = start.copy()
    ctl.st.ok = np.ones(ctl.n, dtype=bool)
    ctl.last_msg = .5*ctl.safety.settle_s
    mid = ctl._rest_target(ctl.last_msg, [0., 0., -1.])
    assert np.abs(mid-start).max() <= .065001
    ctl.last_msg = ctl.safety.settle_s
    np.testing.assert_allclose(ctl._rest_target(ctl.last_msg, [0., 0., -1.]), goal)
    ctl.st.target = goal.copy()
    ctl._rest_target(ctl.last_msg+ctl.dt, [0., 0., -1.])
    assert ctl.rest_plan is None


def test_raised_arc_response_is_symmetric_monotone_and_keeps_gyro_reference():
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.policy = SimpleNamespace(task="walk-claws-up-track", raised_steering=True, raised_arc=True)

    def sample(turn, forward=1., side=0., gain=1., gyro=True):
        ctl.walk_gain, ctl.yaw_trim = gain, 0.
        ctl.command[:] = [forward, side, turn]
        cmd = ctl._walk_command(np.zeros(3) if gyro else None)
        np.testing.assert_array_equal(ctl.command, [forward, side, turn])
        return cmd

    for gain in (0., .4, 1.):
        curve = np.array([sample(t, gain=gain)[2] for t in np.linspace(-1., 1., 201)])
        assert np.min(np.diff(curve)) >= -1.e-12
        np.testing.assert_allclose(curve, -curve[::-1], atol=1e-12)
        assert np.max(np.abs(curve)) <= .6
    for cmd in ((.07, 1., 0.), (.07, .5, 0.), (.07, 1., .3), (.5, .8, 0.), (.07, -.5, 0.)):
        ctl.policy.raised_arc = False
        reference = sample(*cmd)
        trim = ctl.yaw_trim
        ctl.policy.raised_arc = True
        difference = sample(*cmd) - reference
        assert ctl.yaw_trim == trim
        np.testing.assert_allclose(difference, [0., 0., .042 if cmd == (.07, 1., 0.) else 0.])
    np.testing.assert_array_equal(sample(0., forward=0.), np.zeros(3))
    assert sample(.07, gyro=False)[2] == pytest.approx(.07*.56)


@pytest.mark.parametrize("turn, degrees", [(.07, 17), (0., 20), (-.07, 22), (.02, 19.1)])
def test_raised_forward_start_rejoins_clock_without_rewinding_or_changing_steering(turn, degrees):
    _, _, ctl = rig()
    ctl.command[:] = [1., 0., turn]
    ctl.walk_resume = (0., ctl.home.copy())
    ctl._raised_start_phase(True)
    assert ctl.phase == pytest.approx(np.deg2rad(degrees))
    tick = 2*np.pi*1.35*ctl.dt
    for _ in range(round(.20/ctl.dt)):
        before = ctl.phase
        ctl.phase += tick
        ctl._raised_start_phase(False)
        assert before < ctl.phase < before+tick
    assert ctl.phase == pytest.approx(tick*round(.20/ctl.dt))
    assert ctl.start_phase_ticks == 0
    np.testing.assert_array_equal(ctl.command, [1., 0., turn])
    for cmd in ([-1., 0., 0.], [0., 1., 0.], [.5, .5, 0.], [0., 0., 1.]):
        ctl.phase = 0.
        ctl.command[:] = cmd
        ctl._raised_start_phase(True)
        assert ctl.phase == 0. and ctl.start_phase_ticks == 0


def test_raised_stride_inset_is_opt_in_and_eases_out_when_braking():
    from types import SimpleNamespace
    _, _, ctl = rig()
    home = ctl.neutrals["up"].copy()
    p = SimpleNamespace(task="walk-claws-up-track", home=home)
    knees = [axes[2] for axes in ctl.middle_axes]
    ctl.command[:] = [1., 0., 0.]
    np.testing.assert_array_equal(ctl._raised_base(p, 0.), home)
    p.raised_stride = True
    for i in range(1, 12):
        center = ctl._raised_base(p, i*ctl.dt)
        np.testing.assert_allclose((center-home)[knees], np.array([-.01,.01])*min(i,10))
    ctl.command[:] = 0.
    for i in range(10):
        center = ctl._raised_base(p, .3+i*ctl.dt)
    np.testing.assert_allclose(center, home, atol=1e-12)
    np.testing.assert_array_equal(home, ctl.neutrals["up"])


def test_raised_traction_offsets_only_rear_hips_and_fades_for_turns_and_stops():
    from types import SimpleNamespace
    _, _, ctl = rig()
    home = ctl.neutrals["up"].copy()
    p = SimpleNamespace(task="walk-claws-up-track", home=home,
                        raised_stride=True, raised_steering=True, raised_traction=True)
    hips = [axes[1] for axes in ctl.rear_axes]
    for next_command in ([0., 0., 1.], [0., 0., 0.]):
        ctl.command[:] = [1., 0., 0.]
        for i in range(1, 11):
            base = ctl._raised_base(p, i*ctl.dt)
            np.testing.assert_allclose((base-home)[hips], [-.004*i, .004*i])
        p.raised_traction = False
        previous = ctl._raised_base(p, .22)
        delta = np.zeros_like(home)
        delta[hips] = [-.04, .04]
        np.testing.assert_allclose(base-previous, delta, atol=1e-12)
        p.raised_traction = True
        ctl.command[:] = next_command
        for i in range(1, 11):
            base = ctl._raised_base(p, .22+i*ctl.dt)
            np.testing.assert_allclose((base-home)[hips], delta[hips]*(1-i/10), atol=1e-12)
    for speed, fraction in ((.125, .25), (.25, .5), (.5, 1.), (1., 1.)):
        ctl.command[:] = [speed, 0., 0.]
        for i in range(10):
            base = ctl._raised_base(p, speed+i*ctl.dt)
        np.testing.assert_allclose((base-home)[hips], delta[hips]*fraction, atol=1e-12)
    np.testing.assert_array_equal(home, ctl.neutrals["up"])


def test_raised_stride_respects_prior_load_and_missing_feedback():
    _, _, ctl = rig()
    st = ctl.st
    st.q = ctl.neutrals["up"].copy()
    st.qd = np.zeros(ctl.n)
    st.qd[:2] = [1., -10.]
    st.target = st.q.copy()
    st.target[2] += .2
    valid = np.ones(ctl.n, dtype=bool)
    want = st.q + .3
    want[1] = st.q[1] - .3
    clipped = ctl._raised_stride_target(want, valid)
    np.testing.assert_allclose((clipped-st.q)[:4], [.123, -.155, .2, .115])
    valid[3] = False
    np.testing.assert_array_equal(ctl._raised_stride_target(want, valid), want)


def test_raised_forward_support_is_local_to_the_gait_and_survives_braking():
    from types import SimpleNamespace
    _, _, ctl = rig()
    home = ctl.neutrals["up"].copy()
    home[ctl.middle_axes[0][2]] = -2.1729
    home[ctl.middle_axes[1][2]] = 2.1729
    original = home.copy()
    p = SimpleNamespace(task="walk-claws-up-glide2", home=home,
                        blocks=["joint_pos_minus_home"], reference_s=0, style=None)
    ctl.walk_resume = (1., home.copy())
    ctl.command[:] = [1.,0.,0.]
    center = ctl._raised_base(p,1.)
    np.testing.assert_allclose(center[[axes[2] for axes in ctl.middle_axes]], [-1.84,1.84])
    np.testing.assert_array_equal(p.home,original)
    obs = ctl._observe(p,center,np.zeros(22),np.zeros(3),np.zeros(3),center=center)
    np.testing.assert_array_equal(obs,np.zeros(22))
    ctl.command[:] = 0.
    np.testing.assert_array_equal(ctl._raised_base(p,1.2),center)
    ctl.command[:] = [0.,1.,0.]
    lateral = ctl._raised_base(p,1.22)
    assert 0 < np.abs(center-lateral).max() < .021
    for i in range(20):
        ctl._raised_base(p,1.24+i*ctl.dt)
    assert ctl._raised_base(p,1.7) is None
    ctl.command[:] = [1.,0.,0.]
    assert ctl._raised_base(SimpleNamespace(task="walk-stride13"),1.8) is None


def test_timed_regular_walk_stages_a_large_correction_at_the_plan_limit():
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.torque_on()
    run_frames(ctl, 3)
    ctl.st.mode = "policy"
    ctl.policy = SimpleNamespace(steered=True, task="walk-stride13")
    ctl.st.target = ctl.neutrals["down"].copy()
    ctl.st.target[1] += .4
    ctl.return_pose = "down"
    now = time.monotonic()
    ctl.duration_s, ctl.started_at = 1., now-2
    ctl.let_go, ctl.resting = now-ctl.safety.release_s-.01, False
    ctl.heartbeat()
    ctl._step(now)
    assert ctl.st.mode == "blend" and ctl.blend[2] == pytest.approx(.42 + .3)
    assert ctl.blend[-1] and ctl.safety.torque_limit == 600


def test_braked_regular_walk_return_gives_left_palm_room_before_moving_middle_leg():
    from types import SimpleNamespace

    _, _, ctl = rig(safety=Safety(stagger_s=0, write_gap_s=0))
    ctl.torque_on()
    ctl.policy = SimpleNamespace(task="walk-stride13")
    start = ctl.neutrals["down"].copy()
    left = ctl.middle_axes[0]
    start[left[0]] += .18
    ctl.st.target = start
    assert ctl.pose("up", returning=True, braked=True) == "to up"
    curve, goal, duration, _, _, bridged = ctl.blend
    assert bridged and duration + ctl.safety.release_s <= 2.
    left_arm = [i for i, joint in enumerate(ctl.joints) if joint.startswith("LF_")]
    right_arm = [i for i, joint in enumerate(ctl.joints) if joint.startswith("RF_")]
    np.testing.assert_array_equal(curve(.69)[left], start[left])
    assert not np.array_equal(curve(.69)[left_arm], start[left_arm])
    np.testing.assert_array_equal(curve(.79)[right_arm], start[right_arm])
    assert not np.array_equal(curve(.79)[left], start[left])
    np.testing.assert_allclose(curve(duration), goal)


@pytest.mark.parametrize("connected", [True, False])
def test_timed_walk_brakes_then_returns_once_only_with_a_live_link(connected):
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.torque_on()
    run_frames(ctl, 3)
    ctl.st.mode = "policy"
    ctl.policy = SimpleNamespace(steered=True, task="walk-claws-up-contact")
    ctl.st.target = ctl.neutrals["up"].copy()
    ctl.return_pose = "down"
    now = time.monotonic()
    ctl.duration_s, ctl.started_at = 1., now-2
    ctl.let_go, ctl.resting = now-ctl.safety.release_s-.01, False
    ctl.last_msg = now if connected else now-.75
    ctl._step(now)
    assert ctl.rest_plan is None
    if connected:
        assert ctl.st.mode == "blend" and ctl.st.note == "returning down"
        assert ctl.blend[2] + ctl.safety.release_s <= 2.
        assert np.allclose(ctl.blend[1], ctl.neutrals["down"])
    else:
        assert ctl.st.mode == "hold" and ctl.blend is None


def test_return_to_neutral_requires_control_and_a_known_start():
    from neutral import identify, walk_neutral
    from types import SimpleNamespace
    _, _, ctl = rig()
    assert identify(ctl.neutrals, np.zeros(ctl.n)) is None
    assert identify(ctl.neutrals, ctl.home) == "down"
    assert walk_neutral("walk-claws-up-contact",ctl.neutrals) is ctl.neutrals["up"]
    assert ctl.start_policy("missing",duration_s=float("nan")) == "invalid action duration"
    ctl.torque_on()
    run_frames(ctl, 3)
    ctl.policy = SimpleNamespace(task="walk-stride13")
    ctl.resting = False
    ctl.st.target = ctl.home.copy()
    ctl.st.target[0] += .5
    t = time.monotonic()
    ctl.last_msg = t
    assert not ctl._rests(t,False)
    assert ctl._rests(t+.41,False)
    assert np.allclose(ctl._rest_target(t+.41,[0,0,-1]),ctl.st.target)
    ctl.last_msg = t+2
    assert np.allclose(ctl._rest_target(t+2,[0,0,-1]),ctl.neutrals["down"])
    assert np.allclose(ctl._rest_target(t+3,[0,0,-1]),ctl.st.target)
    assert ctl.rest_plan is None


@pytest.mark.parametrize("task,stance", [("walk-stride13","down"), ("walk-claws-up-contact","up")])
def test_stick_interrupts_return_without_replaying_the_frozen_gait(task, stance):
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.torque_on()
    run_frames(ctl, 3)
    home = ctl.neutrals[stance]
    ctl.st.mode = "policy"
    ctl.policy = SimpleNamespace(steered=True, task=task, clock_hz=1., done=lambda _:False,
                                 base=lambda *args: home, command_scale=np.ones(3),
                                 bounds=np.column_stack([ctl.lo,ctl.hi]))
    ctl.open_loop = True
    ctl.resting = False
    ctl.st.target = np.clip(home+.24, ctl.lo, ctl.hi)
    ctl.phase = 4.
    ctl.action[:] = .6
    t = time.monotonic()
    ctl.last_msg = t
    assert not ctl._rests(t,False)
    assert ctl._rests(t+.41,False)
    ctl.command_at = ctl.last_msg = t+.94
    ctl.st.target = ctl._rest_target(t+.94,[0,0,-1])
    start = ctl.st.target.copy()
    ctl.command[0] = .5
    ctl._step(t+.94)
    assert ctl.walk_resume is not None and ctl.rest_plan is None
    assert not ctl.action.any() and 0 < ctl.phase < .2
    assert np.max(abs(ctl.st.target - start)) < .01
    for k in range(1,11):
        ctl._step(t+.94+k*ctl.dt)
    assert ctl.walk_resume is None
    np.testing.assert_allclose(ctl.st.target, np.clip(home,ctl.lo,ctl.hi))
    ctl.command[:] = 0.
    np.testing.assert_array_equal(ctl._walk_command(),np.zeros(3))


def test_a_policy_rides_through_a_late_frame_and_holds_after_several():
    """The swing and the salute were ended by one late frame each on the robot (15 Dec)."""
    _, _, ctl = rig()
    ctl.torque_on()
    run_frames(ctl, 3)
    ctl.st.mode, target = "policy", np.array(ctl.st.target)
    for k in range(ctl.safety.policy_late):
        ctl.frame_t0 = time.monotonic() - 0.025
        ctl._write(target)
        assert ctl.st.mode == "policy" and not ctl.fault
    ctl.frame_t0 = time.monotonic()
    ctl._write(target)                                              # one in time: counted from none again
    assert ctl.skipped_run == 0 and ctl.st.mode == "policy"
    for k in range(ctl.safety.policy_late + 1):
        ctl.frame_t0 = time.monotonic() - 0.025
        ctl._write(target)
    assert ctl.st.mode == "hold" and "in a row" in ctl.fault


def test_a_policy_rides_through_a_short_stall_only():
    for gap, mode in ((0.06, "policy"), (0.2, "hold")):
        _, _, ctl = rig()
        ctl.torque_on()
        run_frames(ctl, 3)
        ctl.st.mode, now = "policy", time.monotonic()
        ctl.last_tick = now - gap
        ctl._check_timing(now)
        assert ctl.st.mode == mode


def test_an_open_page_does_not_cut_the_apps_stick():
    """15 Dec: the page's zeros, ten a second, broke up the walk driven from the app."""
    _, _, ctl = rig()
    app, page = object(), object()
    ctl.set_command(0.5, 0, 0, who=app)
    ctl.set_command(0, 0, 0, who=page)
    ctl.set_command(-1, 0, 0, who=page)                     # nor a second stick while the first is pushed
    assert ctl.command[0] == 0.5
    ctl.set_command(0, 0, 0, who=app)
    assert not ctl.command.any()
    ctl.set_command(0.3, 0, 0, who=page)                    # let go: the other may drive
    assert ctl.command[0] == 0.3
    ctl.release(app)
    assert ctl.command[0] == 0.3
    ctl.release(page)                                       # its page closed
    assert not ctl.command.any()


def test_a_silent_stick_is_let_go_though_another_client_is_heard():
    _, _, ctl = rig()
    ctl.torque_on()
    run_frames(ctl, 3)
    ctl.set_command(0.5, 0, 0, who="app")
    ctl.command_at = time.monotonic() - 1.0
    ctl.heartbeat()
    run_frames(ctl, 1)
    assert not ctl.command.any()


def test_choreography_clock_retries_a_skipped_or_partial_write(monkeypatch):
    from types import SimpleNamespace

    port, servos, ctl = rig(safety=Safety(stagger_s=0, write_gap_s=0))
    assert ctl.torque_on() == "22 servos on"
    now = run_frames(ctl, 2)
    ctl.st.mode = "policy"
    ctl.open_loop = True
    ctl.set_torque_limit(510)
    start = ctl.st.target.copy()
    indices = []

    def target(phase, command, seconds):
        indices.append(round(seconds/ctl.dt))
        return start + np.clip(ctl.hi-start, 0., .005*(1+indices[-1]))

    ctl.policy = SimpleNamespace(name="rave-full", base=target, done=lambda _:False,
                                 task="undertow-v6", steered=False, bounds=np.c_[ctl.lo, ctl.hi], moves=[],
                                 command_scale=np.zeros(3))
    original_write = servos.write_targets
    ctl.last_msg = now
    ctl._step(now)
    sent = ctl.st.target.copy()
    assert ctl.ref_t == ctl.dt and ctl.snapshot()["rave_clock_s"] == 0.

    ctl.frame_t0 = time.monotonic() - 2*ctl.dt
    ctl._step(now+ctl.dt)
    assert ctl.counts["skipped_writes"] == 1 and ctl.ref_t == ctl.dt
    np.testing.assert_array_equal(ctl.st.target, sent)

    def partial(target, groups, gap, **kwargs):
        original_write(target, groups[:-1], gap, **kwargs)
        raise TimeoutError("last limb did not receive target")

    ctl.frame_t0 = None
    monkeypatch.setattr(servos, "write_targets", partial)
    port.writes.clear()
    ctl._step(now+2*ctl.dt)
    assert ctl.counts["write_deadline"] == 1 and ctl.ref_t == ctl.dt
    assert ctl.skipped_run == 2 and ctl.snapshot()["rave_clock_s"] == 0.
    np.testing.assert_array_equal(ctl.st.target, sent)
    assert [w[3] for w in port.writes if w[1:3] == ("sync_write", hd.GOAL[0])] == [
        servos.ids[group].tolist() for group in ctl.groups[:-1]]

    monkeypatch.setattr(servos, "write_targets", original_write)
    ctl._step(now+3*ctl.dt)
    assert indices == [0, 1, 1, 1] and ctl.ref_t == 2*ctl.dt
    assert ctl.snapshot()["rave_clock_s"] == .02 and ctl.skipped_run == 0
    assert ctl.st.mode == "policy" and ctl.safety.torque_limit == 510

    monkeypatch.setattr(servos, "write_targets", partial)
    for i in range(ctl.safety.policy_late+1):
        ctl._step(now+(4+i)*ctl.dt)
    assert ctl.st.mode == "hold" and ctl.policy is None and ctl.safety.torque_limit == 300
    assert "choreography targets missed" in ctl.fault


def test_reverse_ease_extends_only_last_phase_and_never_extends_link_timeout():
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.policy = SimpleNamespace(task="walk-claws-up-track", raised_steering=True, raised_reverse_ease=True)
    goal = ctl.neutrals["up"].copy()
    start = goal + .25
    ctl.st.target = start.copy()
    ctl.st.q = start.copy()
    ctl.st.ok = np.ones(ctl.n, dtype=bool)
    grav = [0., 0., -1.]
    for command, expected in [([1.,0.,0.], False), ([-1.,.5,0.], False), ([-1.,0.,0.], True)]:
        ctl.command[:] = command
        ctl._rests(0., False)
        assert bool(ctl.reverse_ease) == expected
        ctl.rest_plan = (0., start, goal)
        ctl.last_msg = ctl.safety.settle_s
        target = ctl._rest_target(ctl.last_msg, grav)
        assert np.allclose(target, goal) == (not expected)
    ctl.last_msg += .19
    np.testing.assert_allclose(ctl._rest_target(ctl.last_msg, grav), goal)
    ctl.last_msg = 0.
    np.testing.assert_array_equal(ctl._rest_target(ctl.safety.link_stop_s+.01, grav), start)
    assert ctl.rest_plan is None


def test_raised_left_curve_preserves_straight_stride_and_monotone_control():
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.policy = SimpleNamespace(task="walk-claws-up-track", raised_steering=True, raised_arc=True)

    def sample(stick, enabled):
        ctl.walk_gain, ctl.yaw_trim = 1., 0.
        ctl.command[:] = stick
        ctl.policy.raised_corner = enabled
        result = ctl._walk_command(np.zeros(3))
        np.testing.assert_array_equal(ctl.command, stick)
        return result

    for stick in [(1., 0., 0.), (.7, 0., -.7), (0., 0., 1.), (.7, .25, .7),
                  (.7, 0., .3), (.2, 0., .7), (-.5, 0., .7), (0., 0., 0.)]:
        np.testing.assert_array_equal(sample(stick, True), sample(stick, False))
    arc = (.7, 0., .7)
    before, after = sample(arc, False), sample(arc, True)
    np.testing.assert_allclose(after, [.35, *before[1:]])
    for yaw in [.35, .55, .7, 1.]:
        commands = [sample((x, 0., yaw), True)[0] for x in np.linspace(0., 1., 101)]
        assert np.all(np.diff(commands) > 0.)


def test_progressive_left_uses_reduced_forward_command_for_medium_curve_only():
    from types import SimpleNamespace
    _, _, ctl = rig()
    p = ctl.policy = SimpleNamespace(task="walk-claws-up-track", home=ctl.neutrals["up"].copy(),
                                     raised_stride=True, raised_steering=True, raised_arc=True,
                                     raised_corner=True, progressive_left=True)
    ctl.walk_gain = 1.
    for turn in (.55, .7, .07, -.55):
        request = np.array([.7, 0., turn])
        ctl.command[:] = request
        cmd = ctl._walk_command()
        for i in range(12):
            ctl._raised_base(p, i*ctl.dt, cmd)
        np.testing.assert_array_equal(ctl.command, request)
        assert np.isclose(cmd[0], .35 if turn >= .55 else .7)
        assert np.isclose(ctl.forward_support, .4 if turn == .55 else 0.)


@pytest.mark.parametrize("direction,limit", [(1., .075), (-1., .070)])
def test_raised_knee_relief_is_mirrored_opt_in_and_respects_unloading(direction, limit):
    from types import SimpleNamespace
    _, _, ctl = rig()
    st = ctl.st
    st.q = ctl.neutrals["up"].copy()
    st.qd = np.zeros(ctl.n)
    valid = np.ones(ctl.n, dtype=bool)
    knees = [axes[2] for axes in ctl.middle_axes]
    hips = [axes[1] for axes in ctl.middle_axes]
    signs = np.array([1., -1.])
    st.target = st.q.copy()
    st.target[hips] -= signs * .05
    st.target[knees] -= signs * direction * .07
    want = st.q.copy()
    want[knees] -= signs * direction * .115
    ctl.policy = SimpleNamespace(raised_knee_relief=False)
    np.testing.assert_allclose(ctl._raised_stride_target(want, valid), want)
    ctl.policy.raised_knee_relief = True
    expected = st.q.copy()
    expected[knees] -= signs * direction * limit
    np.testing.assert_allclose(ctl._raised_stride_target(want, valid), expected)
    # A target that already leads by .11 may back off by at most .012.
    st.target[knees] = st.q[knees] - signs * direction * .11
    expected[knees] = st.q[knees] - signs * direction * .098
    np.testing.assert_allclose(ctl._raised_stride_target(want, valid), expected)
    np.testing.assert_allclose(ctl._raised_stride_target(st.q.copy(), valid), st.q)
    valid[0] = False
    np.testing.assert_allclose(ctl._raised_stride_target(want, valid), want)
    valid[:] = True
    st.qd[knees] = -signs * direction * 2.5
    np.testing.assert_allclose(ctl._raised_stride_target(want, valid), want)
    if direction > 0:
        st.qd[:] = 0.
        st.target[hips] = st.q[hips]
        np.testing.assert_allclose(ctl._raised_stride_target(want, valid), want)


def test_knee_relief_eases_gentle_left_turns_only():
    from types import SimpleNamespace
    _, _, ctl = rig()
    ctl.policy = SimpleNamespace(raised_knee_relief=True)
    assert ctl._curve_weight([.9, 0., .25]) == pytest.approx(.2 / .35)
    for yaw in [-.25, 0., .05]:
        assert ctl._curve_weight([.9, 0., yaw]) == 0.
    assert ctl._curve_weight([.9, .25, .25]) == 0.
    assert ctl._curve_weight([.9, 0., .4]) == 1.
    ctl.policy.raised_knee_relief = False
    assert ctl._curve_weight([.9, 0., .25]) == pytest.approx(.4)
