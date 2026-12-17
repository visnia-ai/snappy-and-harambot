"""tools/hd1910.py against its simulated servo: packets, sign-magnitude, joint limits, IDs, setup and the zero."""
from tools import hd1910


def test_selftest(capsys):
    hd1910.selftest()
    assert "OK" in capsys.readouterr().out
