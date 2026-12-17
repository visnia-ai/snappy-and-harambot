# Agent Eyes

Camera glasses that give an AI agent (Claude Code, Codex, any MCP client) eyes and ears: a feasibility study and a
prototype design. Read the repository's `CLAUDE.md` first, then this folder's `README.md`: it is this design's guide
(what it is, how to rebuild it, its state and open problems).

- **Frame**: x forward (where the wearer looks), y left, z up; origin on the lens's front surface at the centre, z = 0
  at the pupils' height.
- **Rebuild**: `cd robots/agent-eyes && ../../.venv/bin/python cad/agent_eyes.py` (then `cad/pictures.py`,
  `cad/bom.py`)
- **Studio's parts**: `.venv/bin/python -m tools.export_parts robots/agent-eyes` after every rebuild (from the
  repository root), or Studio shows the bare MuJoCo meshes
- **Check**: `.venv/bin/python -m checks.run robots/agent-eyes --quick` (from the repository root)
- **Print projects**: `.venv/bin/python robots/agent-eyes/cad/print_projects.py <BambuStudio.app> [--deliver <folder>]`
  (Bambu Studio 3MFs, one bed per colour and settings; the app from the user's DMG, memory: bambu-studio-cli)
- **Model sources**: `cad/model_sources.py` (check 10); vendor files in `vendor/`, each with a `SOURCE.md`
- **Live view**: Studio's Camera tab (robot.toml `[camera]`): 720p stills paced by the chip temperature, kept under
  50 °C (studio/studio/camera.py); it uses only `/status` and `/capture`, never `/stream`, and changes no firmware setting
- **Software**: `software/` (laptop bridge, MCP server; fake glasses for tests), `firmware/` (draft, not compiled)
- **Layout** (since 2026-11-04; lens since 2026-11-06): a bought Sutro Lite replacement lens (its top edge measured
  on the FBZ Lite frame, `vendor/makerworld/fbz-lite`, STLs never committed), the electronics in a block behind each
  lens tip at the hinge corners (since 6 Nov low, their tops 2 mm above the bar, the camera beside the tip), lying
  along the temples (the user prefers this to boards along the frame), an end
  piece under each block holding the tip. The first layout (pods beside a cut sheet lens) is `robots/agent-eyes-pods`, a hidden
  reference whose `vendor` links to this folder's.
- **No tape**: the user rejects foam tape. Parts are held by printed ribs, ledges, lips, the cover's spring tongue and
  the lids, plus a drop of CA glue for the camera, LED, button and switch. All wiring is 26 AWG; where wires cross a
  hinge they lie side by side, never sleeved together.
- **Parts list**: the Google Sheet "Snappy & Harambot", tab "Agent glasses" (since 6 Nov three shops: amazon.de,
  OpenELAB for the camera, reichelt for the small parts as single pieces); `cad/bom.py` keeps a copy for Studio.
- Never commit `firmware/agent_eyes/secrets.h`.
