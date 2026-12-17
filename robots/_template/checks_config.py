"""What the design checks need from this design. See checks/design.py and robots/crab-bot/checks_config.py."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cad"))


def inputs():
    raise NotImplementedError("build a checks.design.DesignInputs from this design's CAD (see crab-bot for an example)")
