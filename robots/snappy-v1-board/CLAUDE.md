# Snappy v1 + driver board

Snappy v1 (`robots/crab-hd1910-hang`) with the servo driver board (`parts/boards/servo-driver`) in place of its hub,
bus adapter and UBEC: a proof of concept beside Snappy v1, never instead of it (the user, 2026-11-10). Read the
repository's `CLAUDE.md` first, then Snappy v1's, then this folder's `README.md`.

- **This folder has no CAD of its own.** `cad/snappy_board.py` runs Snappy v1's CAD script as it stands, with one
  step (`fit`) after its parts are built, and writes everything to this folder's `out/`. A change to the crab
  belongs in Snappy v1's folder (one session at a time there); a change to what the board brings belongs in `fit`.
- **Nothing here may write Snappy v1's outputs.** The script's own `main()` writes Robot Studio's parts, the checks'
  build cache and the print files to its `ROOT` and `OUT`; `snappy_board.py` rebinds those to this folder before
  calling it. Keep it so if Snappy's script gains another output.
- **It needs Snappy v1's CAD of 2026-11-10 or later** (the bonnet's harnesses and the UBEC's lead, uncommitted in
  another session's working tree that day): `fit` asserts that the parts it removes exist and says which do not.
- **The printed parts are Snappy v1's.** The build takes them from Snappy v1's own stored build (the checks' cache
  in its `out/checks`) when that is current; if not, it rounds them here on Snappy v1's body and warns: then body
  parts may differ from Snappy v1's at rounded edges (0.3 mm on the bottom plate, 2026-12-04). To get them exact,
  run Snappy v1's own build or checks first. Compare `out/print/stl` with Snappy v1's by shape, not by bytes.
- **Its cache is its own.** `out/cad_cache` here starts as a copy of Snappy v1's; only stores kept purely by
  content (the meshes, `out/op_cache`, `out/round_cache`) are shared. Never point this build at Snappy v1's
  `out/cad_cache`: it holds records by file name, and Snappy v1's stored checks build watches its files.
- **Frame**: Snappy v1's (x forward, y left, z up).
- **Rebuild**: `.venv/bin/python robots/snappy-v1-board/cad/snappy_board.py` after Snappy v1's CAD or the board's
  `layout.py` changes (`CRAB_ROUND=0` in front for the quick build: about 80 s; rounded about 2 minutes on Snappy's
  rounding cache).
- **Check**: `.venv/bin/python -m checks.run robots/snappy-v1-board --quick --jobs 4` with the same `CRAB_`
  variables as the build (`--skip edges` when unrounded). `checks_config.py` uses Snappy v1's own, on this build.
- **Analysis**: `analysis/fuse_neighbours.py` after a build: what stands near each of the board's fuses (a tripped
  fuse is hot), written to `out/fuse_neighbours.json`; the board's `verify/docs_check.py` reads it.
- **Robot Studio**: "Snappy v1 + driver board" (`robot.toml`; the design adapter: assembly, checks, README).
- No gym manifest, no training: the kinematics are Snappy v1's, the mass 8 g less (estimate).
