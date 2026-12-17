# Agent Eyes

Camera glasses that give an AI agent eyes and ears while you work with your hands. A safety-glasses-style frame
round a bought one-piece shield carries a 5 MP autofocus camera, a microphone, a button and a small battery. It
streams over Wi-Fi to a laptop, where a bridge serves what you see and say to Claude Code, Codex or any MCP client.

**Feasibility: PASS, with conditions** (battery life and heat to be measured, three bought parts to be measured, and
it is not eye protection). The study is `docs/feasibility.md`.

![assembly](out/pictures/assembly.png)

| | |
|---|---|
| Mass | 67.4 g (printed 35.8 g, lens 12.7 g (estimate), the rest electronics, hardware and wiring; CAD, 2026-11-14) |
| Size | 162 mm wide, 58.3 mm tall; hinges 140 mm apart |
| Lens | Sutro Lite replacement lens, clear, aftermarket (fits the Oakley Sutro Lite; amazon.de, EUR 26.55): bought, slid into the frame from below |
| Camera | OV5640, 5 MP, autofocus; 1280 x 720 stream, 2592 x 1944 stills; at the right hinge corner, at the pupils' height, beside the lens's tip |
| Brain, radio | Seeed XIAO ESP32-S3 Sense (8 MB PSRAM), Wi-Fi 4 at 13 dBm, antenna in the right temple |
| Voice | the Sense board's microphone: hold the button to talk; speech-to-text on the laptop |
| Battery | a 350-400 mAh LiPo in the left temple: about 1.5 h streaming, about 5 h on demand (estimates) |
| Parts | about €109 with shipping (6 Nov; the inserts and screws are yours) in three orders: amazon.de, OpenELAB (the camera) and reichelt (the switch, button, LED, resistors, capacitor); the purchase sheet's "Agent glasses" tab (Google Sheets), the one-shop amazon.de listings kept under its total; `cad/bom.py` keeps a copy for Studio |
| Agent tools | look, recent, pinned, wait_for_pin, wait_for_voice, voice, status (MCP) |

## Layout

- **Front frame** (one print): a brow bar whose channel follows the lens's top edge down toward its tips, a nose
  bridge with stick-on pads, and a block at each end, behind the lens's tip, which carries the hinge. The blocks sit
  low, their tops 2 mm above the bar where it meets them (6 Nov: they stood 12 mm above it, as the bar dips with the
  lens), with the hinges and temples. Under each
  block's inner front corner an end piece holds the tip in a slot down to its lower corner, as the FBZ Lite's end
  pieces do. The lens slides up into the channel and the slots from below and stays by friction. Each block is
  closed by a press-fit lid.
  - Right block: the XIAO lying flat against the head side between printed ribs, USB-C down through the floor; the
    camera folded forward on its flex, on a printed ledge beside the lens's tip (the block is 2.8 mm wider outward for
    it; a printed jaw inboard of it holds the tip's top); the recording LED; the look
    button on the outer face; three vents.
  - Left block: the power switch (ECE ESP1010) in a window through the outer wall, its knob 1.2 mm out, held by two
    printed stops behind its feet.
- **Temples** on three-knuckle hinges (an M2 x 10 screw, put in from below, threaded into a heat-set insert
  in the top knuckle is the pin). The left temple holds the
  cell, pressed against its outer wall by a spring tongue in the cover; the right one holds the antenna behind two
  printed lips.
- **No tape.** Parts are held by printed ribs, ledges, lips, a spring tongue and the lids; the camera, LED, button
  and switch also get a drop of CA glue.
- **Wires**, all 26 AWG: the battery lead crosses the left hinge in a loop below it, its two wires side by side, runs
  along the brow bar's back in an open groove and enters the right block. Only the antenna's coax crosses the right
  hinge.

![inside](out/pictures/inside.png)

![wiring](out/pictures/wiring.png)

The first layout (pods beside a lens cut from sheet and heat-formed) is kept as a reference in `robots/agent-eyes-pods`.
The second (an Oakley M Frame Strike shield, 4-5 Nov) gave way to the Sutro Lite lens on 6 Nov: the Strike lens cost
EUR 47 and was getting scarce; the electronics layout, along the temples, stayed.

![tips](out/pictures/tips.png)

![switch](out/pictures/switch.png)

## Files

| | |
|---|---|
| `cad/agent_eyes.py` | the CAD (build123d): parts, joints, MJCF, print files; `cad/pictures.py`, `cad/bom.py` |
| `docs/assembly_animation.html` | the step-by-step 3D build (published as the "Agent Eyes Assembly" page); `cad/assembly_anim.py` writes its data to `out/assembly/` |
| `checks_config.py` | what the repository's design checks need |
| `electronics.json` | wiring diagram and parts list (Studio's Electronics tab) |
| `firmware/agent_eyes/` | ESP32 firmware (draft, not yet compiled) |
| `software/agent_eyes_bridge.py` | laptop bridge and MCP server (stdlib Python); `software/fake_glasses.py` to test without hardware |
| `docs/` | `feasibility.md` (the study), `assembly.md`, `software.md`, `parts.md` |
| `vendor/` | bought parts' models and datasheets, each with a `SOURCE.md` (the lens: `vendor/makerworld/fbz-lite`, STLs not redistributed: download them from MakerWorld) |

## Rebuild and check

```bash
cd robots/agent-eyes && ../../.venv/bin/python cad/agent_eyes.py && ../../.venv/bin/python cad/pictures.py && ../../.venv/bin/python cad/bom.py
```

```bash
# from the repository root
.venv/bin/python -m tools.export_parts robots/agent-eyes && .venv/bin/python -m checks.run robots/agent-eyes --quick
```

The build takes about 16 s, the quick checks about 45 s. Outputs land in `out/` (never committed).

## State (6 Nov 2026)

The quick checklist passes every check except **part models (3 failures)**: the OV5640 module, the lens below its top
edge and the nose pads are drawn from estimates. Measure each when it arrives (`docs/parts.md`).

Open:
- **The lens:** its top edge, its dip toward the tips, the tips and the nose notch are measured on a printable frame
  made to fit it (pcrowlz's FBZ Lite); its outline below that and its thickness (1.6 mm, in a 1.74 mm channel) are
  estimates. Copy lenses run 2-3 % small. Measure the bought lens and redraw it before printing the frame.
- **The camera's flex** must fold 90 deg from the expansion board's connector to look forward; its length is not
  published.
- **Fit:** the blocks sit beside the temples of the head, 130 mm apart: try the printed frame on before wiring.
- The firmware is a draft: not compiled, not run (milestone M0 in `docs/feasibility.md`). The bridge is tested
  against the fake glasses only. Tests T1-T6 (fit, power, heat, voice, hinges, wear) wait for the hardware.
