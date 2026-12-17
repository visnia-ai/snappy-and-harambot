"""Which tests need a robot's CAD built. Generated outputs are not committed, so on a fresh checkout those tests are
skipped, each naming the command that builds what it needs."""

import pytest

from robogym.robot import ROOT

ROBOTS = ROOT.parent / "robots"


@pytest.fixture(scope="session")
def crab_mini():
    """The manifest most tests run on, skipping them when the design is not built."""
    if not (ROBOTS / "crab-bot/out_mini/mjcf/crab_bot.xml").exists():
        pytest.skip("crab-mini is not built: cd robots/crab-bot && ../../.venv/bin/python cad/crab_mini.py")
    return "crab-mini"


@pytest.fixture(scope="session")
def snappy():
    if not (ROBOTS / "crab-hd1910-hang/out/mjcf/crab_hd1910.xml").exists():
        pytest.skip("crab-hd1910-hang is not built: .venv/bin/python robots/crab-hd1910-hang/cad/crab_hd1910.py")
    return "crab-hd1910-hang"
