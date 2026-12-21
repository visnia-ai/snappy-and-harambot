"""No test can issue an OS shutdown. Use a recorder in place of the action."""
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402
import hd1910 as hd  # noqa: E402
from pi_shutdown import Pairing, ShutdownSession  # noqa: E402


@pytest.fixture
def ctl():
    c = server.build(SimpleNamespace(fake=True, motion_limit=60, swing_inset_mm=0, dance_inset_mm=0))
    c.log_dir = None
    return c


def send(c, action):
    return c.request_shutdown(c._generation, time.monotonic() + 10, action)


@pytest.mark.parametrize("reason", ["hold", "arming", "lower", "left", "unknown", "missing", "powered"])
def test_shutdown_denied(ctl, reason):
    if reason == "hold":
        ctl.st.mode = "hold"
    elif reason == "arming":
        ctl._arming = True
    elif reason == "lower":
        ctl.lowering = (0, 0)
    elif reason == "left":
        ctl.left_on = [10]
    elif reason == "unknown":
        ctl.torque_unknown = [10]
    elif reason == "missing":
        del ctl.s.bus.port.servos[10]
    else:
        ctl.s.bus.port.servos[10].set(hd.TORQUE, 1)
    assert send(ctl, lambda: pytest.fail("accepted unsafe shutdown")) != "accepted"
    assert not ctl.shutdown_pending


def test_serializes_enable_and_denies_replay(ctl):
    calls = []
    def check():
        calls.append(ctl.torque_on())
    session = ShutdownSession(SimpleNamespace(action=check, identity="fake", verify=lambda *a: True))
    snap = ctl.snapshot()
    session.advertise(snap, ctl._generation)
    msg = {"challenge": snap["shutdown_challenge"]}
    assert session.consume(ctl, msg)() == "accepted"
    assert session.consume(ctl, msg)() != "accepted"
    assert send(ctl, check) != "accepted"
    assert calls == ["Pi shutting down"]


def test_unpaired_expired_invalid_and_intervening_motion(ctl, tmp_path):
    action = lambda: pytest.fail("unverified")
    path = tmp_path / "fake.pub"
    path.write_text("invalid")
    for key in (None, Pairing(path, action)):
        session = ShutdownSession(key)
        snap = ctl.snapshot()
        session.advertise(snap, ctl._generation)
        assert session.consume(ctl, {"challenge":session.nonce, "signature":"BAD"})() != "accepted"
    assert ctl.request_shutdown(ctl._generation, time.monotonic()-1, action) != "accepted"
    assert ctl.request_shutdown(ctl._generation-1, time.monotonic()+1, action) != "accepted"


def test_refusal_and_timeout(ctl):
    def fail():
        raise subprocess.CalledProcessError(1, ["fake"])
    def timeout():
        raise subprocess.TimeoutExpired(["fake"], 1)
    assert send(ctl, fail) != "accepted" and not ctl.shutdown_pending
    assert send(ctl, timeout) != "accepted" and ctl.shutdown_pending
