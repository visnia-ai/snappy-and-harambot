"""What the design checks (checks/) need from Snappy v1 with the servo driver board fitted.

    .venv/bin/python -m checks.run robots/snappy-v1-board      (after cad/snappy_board.py; the same CRAB_ variables)

Snappy v1's own checks_config.py is used as it stands, on this model's build (cad/snappy_board.py: Snappy v1's CAD with
the board fitted): the same spec, the same rules, the same registers, with the records of the new bought parts'
models added. A part's `file` there is relative to Snappy v1's folder, where its makers' models are kept.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cad"))

MODEL_SOURCES = {
    "driver_board": {"kind": "maker-step", "url": "parts/boards/servo-driver (our own board, r3)",
                     "file": "../../parts/boards/servo-driver/kicad/servo-driver.step",
                     "note": "the board's own STEP, exported from its KiCad layout by parts/boards/servo-driver/"
                             "layout.py (not in git: rebuilt; its parts are KiCad's library models; the six sockets "
                             "in it are left out for Snappy's own, TE's model; the six 1206 fuses are drawn at "
                             "the maker's largest body, 3.5 x 2.0 x 1.3 mm, in place of KiCad's nominal 1206 chip)"},
    "xh_plug": {"kind": "placeholder", "url": "https://www.jst-mfg.com/product/index.php?series=277",
                "note": "JST XHP-8 and XHP-2 housings on the board's two headers, drawn as blocks at the catalogue's "
                        "mated height (9.8 mm). Searched 2026-11-10: JST's own page offers STEP models (XHP-8.zip, "
                        "XHP-2.zip). The user allowed the download that day, but JST's page hands the files over only "
                        "against a form with the downloader's company, name, address, telephone and e-mail, and its "
                        "licence forbids copying them or passing them on: the user's to download (to vendor/jst/, "
                        "kept out of git, its URL and SHA-256 recorded here), then the blocks are replaced"},
}


def inputs():
    import dataclasses
    import importlib.util

    import snappy_board as cad                             # this model's build
    sys.modules["crab_hd1910"] = cad                       # Snappy v1's checks_config asks for its CAD by this name
    for f in (cad.SRC, cad.BOARD / "servo-driver.step", cad.BOARD / "servo-driver_fit.json"):
        open(f, "rb").close()                              # (read here too: the build cache records what a build read)
    spec = importlib.util.spec_from_file_location("checks_config_snappy_v1", cad.SNAPPY / "checks_config.py")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    d = cfg.inputs()
    return dataclasses.replace(
        d, name="snappy-v1-board",
        title=f"Snappy v1 with the servo driver board (r3) at its standing pose, {cad.total_g:.0f} g",
        model_sources={**d.model_sources, **MODEL_SOURCES})
