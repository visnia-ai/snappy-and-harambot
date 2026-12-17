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
        name, task, home = "p", "t", np.zeros(22)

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


def test_bus_guard_holds_then_lets_go():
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
    run_frames(ctl, 20, t)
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
    ctl.torque_on()
    ctl.rate = 100.0
    ctl.st.target = np.clip(home, ctl.lo, ctl.hi)             # in the policy's stance (no bridge)
    assert ctl.start_policy(str(tmp_path), 0.3).startswith("to policy:")
    t = run_frames(ctl, 20)
    assert ctl.st.mode == "policy" and ctl.safety.torque_limit == 1000      # full torque for a policy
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
    assert ctl.safety.torque_limit == 1000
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


def test_salute_script_exported_and_played(tmp_path):
    """The salute's scripted motion goes beside the policy (put_policy.export_reference) and is played: open-loop,
    the targets are the script itself, lead_s ahead; the policy ends in a hold at its training episode's end."""
    run = HERE.parents[2] / "gym" / "runs" / "crab-hang2-salute2-ref-s0"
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


def test_posture_bridge_moves_one_group_at_a_time_at_full_torque():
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
    assert ctl.safety.torque_limit == 1000 and all(v.get(hd.TORQUE_LIMIT) == 1000 for v in port.servos.values())
    seen = {}
    for k in range(1, int(T / ctl.dt) + 100):
        ctl._step(t0 + k * ctl.dt)
        for slot in range(3):
            if abs(k * ctl.dt - (slot + 0.9) * each) < ctl.dt / 2:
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
    full torque, starting from the readings and ending in the standing pose; the crouch start keeps the crouch's."""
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
    assert ctl.safety.torque_limit == 1000
    plan, T, t0, _ = ctl.plan
    # the first targets are the readings, clipped to the joints' limits (the arm yaws start at +-0.075 rad)
    assert 8 < T < 12 and np.abs(plan(0.0) - np.array(ctl.st.q)).max() < 0.08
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
