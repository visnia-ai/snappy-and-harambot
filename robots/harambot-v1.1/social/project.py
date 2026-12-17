"""Local inputs and output directory for the 42.8 second Harambot edit."""

import os
from pathlib import Path

ROBOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("HARAMBOT_FILM", ROBOT / "out_social/film41")).resolve()
WORK = CACHE / "Production"
WORK.mkdir(parents=True, exist_ok=True)
