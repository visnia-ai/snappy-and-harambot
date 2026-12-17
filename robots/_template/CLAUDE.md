# <robot name>

What is particular to this robot, for agents. Read the repository's `CLAUDE.md` first, then this folder's
`README.md`. Keep this file to what an agent must know that the repository guide doesn't say:

- **Frame**: x forward, y left, z up (the repository default; say so here if this robot differs).
- **Rebuild**: `cd robots/<name> && ../../.venv/bin/python cad/<name>.py`
- **Check**: `.venv/bin/python -m checks.run robots/<name>` (from the repository root)
- **Gym manifest**: `gym/robots/<name>.toml`
- Rules of this robot's own (wiring, a part to keep light, an approved exception), each with its reason.
