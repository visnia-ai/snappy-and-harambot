# Crab Bot

This folder is the 22-joint crab. The Mini (`cad/crab_mini.py`, outputs in `out_mini/`) is the active variant; `cad/crab_bot.py` (full and Lite builds) is the legacy one. Read the repository's `CLAUDE.md` first, then this folder's `README.md`: it is this design's
guide (what it is, how to rebuild it, its current state and open problems).

- **Frame**: x forward, y left, z up (the repository default).
- **Rebuild**: `cd robots/crab-bot && ../../.venv/bin/python cad/crab_mini.py`
- **Check**: `.venv/bin/python -m checks.run robots/crab-bot` (from the repository root)
- **Gym manifest**: `gym/robots/crab-mini.toml` (and `crab-mini-clawsdown.toml`)
- **Bought parts** shared with the other crabs: `parts/PARTS.md`; this design's model sources: `cad/model_sources.py`
  where present (check 10).
- One session works on this folder at a time; the other crab designs belong to their own sessions.
