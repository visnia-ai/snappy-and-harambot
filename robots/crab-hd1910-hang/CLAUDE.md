# Crab HD-1910, hanging hips

A copy of `robots/crab-hd1910` (2026-10-20, the user: a separate build so the original stays): the legs' yaw servos ride
in their coxas under the body (their horns bolted under the bottom plate), the middle legs further out than the rear
ones, and the shell a crab's outline, widest at x +25 (`analysis/crab_body_concept.py`,
`analysis/hang_hip.py`). The original design stays as it is; nothing here is copied back without the user's say.

This folder is the 22-joint crab on Feetech HD-1910-C001 servos, with the electronics set it shares with Mico
(`parts/ELECTRONICS.md`). Read the repository's `CLAUDE.md` first, then this folder's `README.md` (what it is, how to
rebuild it, its current state) and `spec.md`.

- **Frame**: x forward, y left, z up (the repository default).
- **Rebuild** (from the repository root): `.venv/bin/python robots/crab-hd1910-hang/cad/crab_hd1910.py` (writes `out/`);
  the electronics bench: `.venv/bin/python robots/crab-hd1910-hang/cad/wiring_bench.py`. `CRAB_PI=Zero` draws the Pi Zero
  2 W instead of the Pi 3 A+.
- **Check**: `.venv/bin/python -m checks.run robots/crab-hd1910-hang --quick --jobs 4` after a build. While iterating,
  build and check with `CRAB_ROUND=0` (no edge rounding: about 2 minutes; rounded, 2.6 with its cache and 11 cold)
  and `--skip edges`;
  rounding results are cached in `out/round_cache/` by each part's shape.
- **Robot Studio**: `robot.toml` registers the assembly (the MJCF, the standing pose, the parts export); after a
  build run `.venv/bin/python -m tools.export_parts robots/crab-hd1910-hang` for the colours and the exploded view.
- **Gym manifest**: `gym/robots/crab-hd1910-hang.toml` reads `out/` in place (BAM's HD-1910 servo model at 6 V):
  `cd gym && ../.venv/bin/robogym check crab-hd1910-hang`; for a GPU run, `robogym bundle crab-hd1910-hang`, copy the bundle to
  the remote machine's `gym/bundles/` (sync leaves bundles out) and train it there (README, Walking).
- **Bought parts**: `parts/PARTS.md` and `parts/ELECTRONICS.md`; the makers' models used here are copied into `vendor/`.
- The user's direction (2026-10-16): Microduck-like simplicity, two-sided yokes as on the Mini (no one-sided
  pincer), and any significant design change pitched for review before it is detailed.
- One session works on this folder at a time.
