"""Experiment A without hardware: the protocol's shape and the runner's loop, log and stops on fake devices."""
import threading
from pathlib import Path

import numpy as np
import pytest

import sysid_protocol as proto
import sysid_supine as run


class FakeServos:
    def __init__(self, lag=0.5, volt=74, stuck=None):
        self.active_joint_indices = np.arange(run.N)
        self.q = np.linspace(-0.3, 0.3, run.N)
        self.lag, self.volt, self.stuck = lag, volt, stuck
        self.torque_on, self.torque_log = False, []
        self.stats = {"steps": 0, "reread": 0, "stale": 0}
        self.quiet = threading.RLock()

    def angles(self):
        return self.q.copy()

    def read(self):
        return self.q.copy(), np.zeros(run.N)

    def write(self, targets):
        assert self.torque_on or np.allclose(targets, self.q), "a target away from the pose before torque"
        new = self.q + self.lag * (np.asarray(targets) - self.q)
        if self.stuck is not None:
            new[self.stuck] = self.q[self.stuck]
        self.q = new

    def read_reg(self, sid, reg, n):
        b = bytearray(n)
        b[62 - reg], b[63 - reg] = self.volt, 30
        return bytes(b)

    def torque(self, on):
        self.torque_on = on
        self.torque_log.append(on)

    def torque_off_each(self):
        self.torque_on = False

    def status(self):
        return {i: (self.volt / 10, 30) for i in range(run.N)}


class FakeIMU:
    def __init__(self, gravity=(0.0, 1.0, 0.0)):
        self.gravity = np.array(gravity)

    def read(self):
        return np.zeros(3), self.gravity.copy()


def go(tmp_path, servos, imu=None, **kw):
    rec = run.Recorder(tmp_path / "log.bin", dict(test=True))
    clock = iter(np.arange(0, 1e6, 0.001))
    try:
        run.experiment(servos, imu or FakeIMU(), rec, list(range(run.N)), sleep=lambda s: None,
                       clock=lambda: next(clock), **kw)
    finally:
        out = rec.close()
    return np.load(out)


def test_protocol_shape():
    s = proto.schedule()
    assert s["targets"].shape == (len(s["joint"]), len(proto.JOINTS))
    assert np.allclose(s["targets"][0], proto.REST, atol=0.02) and np.allclose(s["targets"][-1], proto.REST)
    assert np.abs(np.diff(s["targets"], axis=0)).max() <= np.radians(10.0) + 1e-9  # the steps are the largest jumps
    for k in np.flatnonzero(s["joint"] >= 0)[::50]:  # only the tested joint leaves its limb's pose
        limb = next(n for n, js in proto.LIMBS.items() if proto.JOINTS[s["joint"][k]] in js)
        off = s["targets"][k] - proto.limb_pose(limb)
        off[s["joint"][k]] = 0.0
        assert np.allclose(off, 0.0)
    assert [proto.JOINTS[j] for j in dict.fromkeys(s["joint"].tolist()) if j >= 0] == proto.TESTED
    assert np.array_equal(proto.POSE[5:10], -proto.POSE[0:5]) and np.array_equal(proto.POSE[13:16], -proto.POSE[10:13])


def test_run_logs_every_step_and_ends_with_torque_off(tmp_path):
    servos = FakeServos()
    log = go(tmp_path, servos, joints=["left_knee"])
    n = len(proto.schedule(["left_knee"])["joint"])
    assert (log["phase"] == 3).sum() == n + 25 and np.array_equal(log["k"], np.arange(len(log["k"])))
    assert servos.torque_log[0] is True and servos.torque_on is False
    assert set(log["joint"][log["segment"] == 2]) == {proto.JOINTS.index("left_knee")}
    neck = [proto.JOINTS.index(j) for j in proto.JOINTS if j.startswith("neck")]
    assert np.allclose(log["targets"][:, neck], np.linspace(-0.3, 0.3, run.N)[neck], atol=1e-6)  # the neck is left alone


def test_dry_run_never_writes(tmp_path):
    servos = FakeServos()
    servos.write = lambda targets: pytest.fail("the dry run wrote targets")
    log = go(tmp_path, servos, dry_run_s=1.0)
    assert len(log["k"]) == 50 and servos.torque_log == [] and np.isnan(log["t_write"]).all()


@pytest.mark.parametrize("fault, match", [(dict(stuck=3), "from its target"), (dict(volt=60), "supply")])
def test_stops_release_torque(tmp_path, fault, match):
    servos = FakeServos(**fault)
    with pytest.raises(run.Stop, match=match):
        go(tmp_path, servos, joints=["left_knee"])
    assert servos.torque_on is False


def test_turning_body_stops(tmp_path):
    servos, imu = FakeServos(), FakeIMU()
    step = servos.read

    def read():
        if len(servos.torque_log) and read.n > 400:
            imu.gravity = np.array([0.7, 0.7, 0.0])
        read.n += 1
        return step()
    read.n = 0
    servos.read = read
    with pytest.raises(run.Stop, match="turned"):
        go(tmp_path, servos, imu, joints=["left_knee"])
    assert servos.torque_on is False


def test_convert_keeps_whole_records(tmp_path):
    go(tmp_path, FakeServos(), dry_run_s=0.2)
    path = Path(tmp_path / "log.bin")
    path.write_bytes(path.read_bytes() + b"\x00" * 7)  # a record cut short by a power loss
    assert len(np.load(run.convert(path))["k"]) == 10


# ---------------------------------------------------------------- experiment B (sysid_stand.py)
import sysid_stand as stand  # noqa: E402


def go_stand(tmp_path, servos, imu, keys=None, **kw):
    rec = run.Recorder(tmp_path / "stand.bin", dict(test=True))
    clock = iter(np.arange(0, 1e6, 0.001))

    class Keys:
        def key(self):
            return keys(servos) if keys else None
    try:
        stand.experiment(servos, imu, rec, list(range(run.N)), np.zeros(run.N), Keys(), say=lambda s: None,
                         sleep=lambda s: None, clock=lambda: next(clock), **kw)
    finally:
        out = rec.close()
    return np.load(out)


def test_stand_schedule_shape():
    pose = np.linspace(-0.2, 0.2, len(proto.JOINTS))
    s = proto.stand_schedule(pose)
    off = np.degrees(s["targets"] - pose)
    assert np.abs(off).max() <= 4.0 + 1e-9 and np.abs(np.diff(off, axis=0)).max() < 0.2  # small and smooth
    assert np.allclose(off[:, 10:], 0.0) and np.allclose(s["targets"][-1], pose)  # arms and neck never move
    la, ra = proto.JOINTS.index("left_ankle"), proto.JOINTS.index("right_ankle")
    lr, rr = proto.JOINTS.index("left_hip_roll"), proto.JOINTS.index("right_hip_roll")
    assert np.allclose(off[:, la], -off[:, ra]) and np.allclose(off[:, lr], off[:, rr])
    rows = proto.stand_table(s, np.tile([0.0, 0.0, -1.0], (len(s["move"]), 1)))
    assert [r[0] for r in rows] == proto.STAND_LABELS[:-1] and all(abs(r[1]) < 1e-9 for r in rows)


def test_lean_signs():
    fwd, left = proto.lean(np.array([[0.0, -0.1, -1.0], [0.1, 0.0, -1.0]]))
    assert fwd[0] > 5 and abs(left[0]) < 1e-9 and left[1] > 5 and abs(fwd[1]) < 1e-9


def test_stand_holds_until_x_then_releases(tmp_path):
    servos, imu = FakeServos(), FakeIMU(gravity=(0.0, 0.0, -1.0))
    n = len(proto.stand_schedule(np.zeros(run.N))["move"])

    def keys(s):
        keys.n += 1
        return "x" if keys.n > 150 + 100 + n + 40 else None  # ramp, settle, test, then 0.8 s into the end hold
    keys.n = 0
    with pytest.raises(KeyboardInterrupt):
        go_stand(tmp_path, servos, imu, keys)
    log = np.load(tmp_path / "stand.npz")
    assert (log["phase"] == 3).sum() == n and (log["phase"] == 4).sum() > 0 and servos.torque_on is False
    assert set(log["segment"][log["phase"] == 3]) == set(range(len(proto.STAND_LABELS)))


def test_stand_fall_releases(tmp_path):
    servos, imu = FakeServos(), FakeIMU(gravity=(0.0, 0.0, -1.0))
    step = servos.read

    def read():
        read.n += 1
        if read.n > 600:
            imu.gravity = np.array([0.0, -0.5, -0.87])
        return step()
    read.n = 0
    servos.read = read
    with pytest.raises(run.Stop, match="turned"):
        go_stand(tmp_path, servos, imu)
    assert servos.torque_on is False


def test_stand_waits_for_upright(tmp_path):
    servos = FakeServos()
    with pytest.raises(run.Stop, match="not standing still"):
        go_stand(tmp_path, servos, FakeIMU(gravity=(0.0, 1.0, 0.0)))
    assert servos.torque_on is False


# ---------------------------------------------------------------- symmetry check (sysid_symmetry.py)
import sysid_symmetry as symmetry  # noqa: E402


def test_symmetry_poses_are_mirrored_and_held(tmp_path):
    for i in range(len(proto.SYMMETRY_POSES)):
        pose = proto.symmetry_pose(i)
        assert np.allclose(pose[5:10], -pose[0:5]) and np.allclose(pose[13:16], -pose[10:13])
    servos = FakeServos()
    rec = run.Recorder(tmp_path / "sym.bin", dict(test=True))
    clock = iter(np.arange(0, 1e6, 0.001))
    try:
        symmetry.experiment(servos, FakeIMU(), rec, list(range(run.N)), hold=1.0, say=lambda *a, **k: None,
                            sleep=lambda s: None, clock=lambda: next(clock))
    finally:
        log = np.load(rec.close())
    held = log["phase"] == 3
    assert [int((log["segment"][held] == i).sum()) for i in range(4)] == [50] * 4
    last = np.flatnonzero(held & (log["segment"] == 1))[-1]
    assert np.allclose(log["targets"][last][:10], proto.symmetry_pose(1)[:10], atol=1e-6)
    assert servos.torque_on is False


# ---------------------------------------------------------------- trim by eye (sysid_trim.py)
import sysid_trim as trim  # noqa: E402


def test_trim_nudges_only_the_two_joints_and_releases(tmp_path):
    servos = FakeServos()
    script = iter(["2", "\r"] + [None] * 358 + ["2", "2", "2", None, "9", None, "m", "w", "w", "o", "\r"] + [None] * 1000)

    class Keys:
        def key(self):
            return next(script)
    rec = run.Recorder(tmp_path / "trim.bin", dict(test=True))
    clock = iter(np.arange(0, 1e6, 0.001))
    try:
        got = trim.experiment(servos, FakeIMU(), rec, list(range(run.N)), trim.DEFAULT_JOINTS, Keys(),
                              say=lambda *a, **k: None, sleep=lambda s: None, clock=lambda: next(clock))
    finally:
        log = np.load(rec.close())
    assert np.allclose(np.degrees(got), [1.5, -0.5, 1.0, -0.5]) and servos.torque_on is False
    last = np.flatnonzero(log["phase"] == 3)[-1]
    off = np.degrees(log["targets"][last] - proto.symmetry_pose(0))
    la, ra = proto.JOINTS.index("left_ankle"), proto.JOINTS.index("right_ankle")
    assert np.isclose(off[la], 1.5, atol=1e-4) and np.isclose(off[ra], -0.5, atol=1e-4)
    lk, rk = proto.JOINTS.index("left_knee"), proto.JOINTS.index("right_knee")
    assert np.isclose(off[lk], 1.0, atol=1e-4) and np.isclose(off[rk], -0.5, atol=1e-4)
    assert np.allclose(np.delete(off, [la, ra, lk, rk])[:12], 0.0, atol=1e-4) and log["mark"].sum() == 0


# ---------------------------------------------------------------- balance range (sysid_balance.py)
import sysid_balance as balance  # noqa: E402


def test_balance_moves_both_ankles_together_and_records(tmp_path):
    servos, imu = FakeServos(), FakeIMU(gravity=(0.0, 0.0, -1.0))
    script = iter(["2", "b"] + [None] * 160 + ["1", "1", "1", "b", None, "2", "2", "2", "2", "2", "f", "\r"] + [None] * 100)

    class Keys:
        def key(self):
            return next(script)
    rec = run.Recorder(tmp_path / "bal.bin", dict(test=True))
    clock = iter(np.arange(0, 1e6, 0.001))
    try:
        got = balance.experiment(servos, imu, rec, list(range(run.N)), np.zeros(run.N), Keys(), say=lambda *a, **k: None,
                                 sleep=lambda s: None, clock=lambda: next(clock))
    finally:
        log = np.load(rec.close())
    assert got == dict(back_deg=[-1.5], forward_deg=[1.0]) and servos.torque_on is False
    off = np.degrees(log["targets"][np.flatnonzero(log["phase"] == 3)[-1]])
    la, ra = proto.JOINTS.index("left_ankle"), proto.JOINTS.index("right_ankle")
    assert np.isclose(off[la], 1.0, atol=1e-4) and np.isclose(off[ra], -1.0, atol=1e-4)
    assert np.allclose(np.delete(off, [la, ra]), 0.0, atol=1e-4)
