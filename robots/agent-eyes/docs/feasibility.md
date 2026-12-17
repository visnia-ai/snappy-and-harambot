# Feasibility study: camera glasses as an AI agent's eyes and ears

Date: 29 Oct 2026. Question: can a safety-glasses-style frame with a camera, a microphone and a wireless link give an
agent such as Claude Code or Codex real-time "eyes" (and the wearer a voice channel to it) for hands-on work like a
hardware assembly, as a prototype built with this repository's methods?

**Verdict: PASS, with four conditions** (below). A 57 g pair of glasses built around a Seeed XIAO ESP32-S3 Sense, an
OV5640 autofocus camera and a 350 mAh cell can stream 720p to a laptop. The same pair takes 5 MP stills on request
and records speech. A small laptop bridge (an MCP server, written and tested against a simulated pair) hands frames and
transcribed speech to the agent. Parts cost about €46 per pair (€98 for a first order, as several parts come only in whole packs, before shipping).
The CAD passes the repository's checklist except for two bought parts whose real dimensions must be measured.

Numbers marked *(est.)* are estimates; *(Seeed)* are from Seeed's XIAO ESP32-S3 Sense wiki; *(CAD)* are from
`out/summary.json` and the checks.

## 1. What "real-time eyes" can mean for today's agents

Claude Code and Codex work in turns: the model reads its context, answers or calls a tool, and waits. Neither watches
a video feed. So "real time" here means four things:

- **On request, now:** when the agent calls `look()`, the camera wakes and sends a 720p frame in about 0.2 s, or a
  fresh autofocused 5 MP still (2560 x 1920) in about 1.7 s for reading small text (measured on the bench,
  2026-11-14).
- **Motion, when asked:** `watch(seconds, fps)` films a short burst (up to 60 s) and returns frames spread over it;
  `recent()` returns frames from the last burst. The camera sleeps between requests: continuous streaming warmed the
  board, so frames are taken only when the agent asks.
- **The wearer points:** a short press of the button pins the current view for the agent.
- **The wearer talks:** hold the button and speak. The glasses record the speech and the frame from that moment. The
  laptop transcribes it, and either the agent's `wait_for_voice()` returns it, or the bridge starts an agent turn with
  it (`--drive`) and reads the answer aloud.

Continuous video understanding isn't on offer: each image costs the agent about 1,200 tokens
(a 1280 x 720 frame at Claude's ~750 pixels a token), so a frame every 5 s would be 0.9 M tokens an hour. The design
therefore lets the agent pull: stills on request, short bursts when it needs motion.

## 2. Options: buy or build

| Option | Camera to laptop | Mic | Agent integration | Cost | Fit |
|---|---|---|---|---|---|
| **This design** (XIAO ESP32-S3 Sense + OV5640 AF) | Wi-Fi, 720p stream + 5 MP stills, direct to the laptop | yes (on board) | MCP server, written here | €46 parts | Full control; a prototype, not a product |
| Mentra Live (open-SDK camera glasses) | via phone and the maker's cloud SDK | yes | SDK app needed | about $300-450, US shipping only (earlier search) | Polished; a cloud hop and an SDK in the path |
| Ray-Ban Meta + Meta Wearables Device Access Toolkit | via a phone app (toolkit in public preview) | yes | phone app relaying to the laptop | about €300-420 | Best hardware; access is gated and phone-bound |
| Brilliant Labs Frame | Bluetooth LE to a phone: seconds per image | yes | SDK | about €350 | Too slow for this use |
| OpenGlass (open source, same XIAO board) | BLE to a phone app | yes | none | about $25 | The closest relative; unmaintained, BLE-limited |
| USB webcam on a head strap, wired | USB (UVC), any resolution | separate | the same bridge with a webcam source | €20-60 | Cheapest and most robust at a desk; a cable to the head |

Building wins on control (no phone, no cloud, MCP-native, any agent) and on cost. A wired webcam is the fallback and
the benchmark: if the glasses disappoint, the same bridge can read a USB webcam with small changes. The XIAO's own
USB-C can also act as a webcam (Espressif's UVC device example); that needs extra firmware and isn't in the draft.

## 3. The design in one paragraph

A one-piece printed front frame holds a bought one-piece shield (a clear aftermarket Sutro Lite replacement lens,
EUR 26.55 on amazon.de) by its top edge in the brow bar's channel, which follows the edge as it dips toward the tips,
and by its tips in slots in an end piece under each block; a nose bridge with stick-on pads; and a block at each
hinge corner, behind the lens's tips. The **right block** holds the XIAO ESP32-S3 Sense (Seeed's
own 3D model in the CAD) lying flat against the head side, the OV5640 autofocus camera folded forward on its flex and
looking past the lens's tip, the recording LED, the look button, a USB-C port in the floor and three vents. The
**left block** holds the power switch. Each block is closed by a press-fit lid. The **left temple** carries the cell,
the **right temple** the Wi-Fi antenna. Each temple hangs on a three-knuckle hinge (an M2 screw into a heat-set
insert). Wires cross each hinge in a loop below it, near its axis, side by side; only the antenna's coax crosses the
right one. The battery lead runs in an open groove along the brow bar's back. Nothing is taped. See `README.md` for
pictures and `docs/assembly.md` for the build. The first layout (pods beside a cut and heat-formed sheet lens) is
`robots/agent-eyes-pods`.

## 4. Analysis

### 4.1 Weight and balance *(CAD)*
67.2 g in all: 35.8 g printed (PLA), 12.7 g lens *(est.: its outline and thickness are estimated)*, 17.0 g
electronics and hardware, 1.7 g wiring *(est.)*. For comparison, Ray-Ban Meta is about 49-52 g, ordinary safety glasses 25-50 g, and
the first layout 58 g. The centre of mass is 1.2 mm right of the centre line (the cell in the left temple balances the
board and camera in the right block) and 50 mm behind the lens's front, at the pupils' height. Resting on the nose pads (x = -6.6 mm) and
the ears (the ear bend, x = -128.6 mm), about 42 g rests on the nose *(est.; the first layout, worked out the same
way: 40 g)*: comfortable for an hour or two; the nose pads and a strap are the remedies if not (test T6).

### 4.2 Power and battery life
The cell is a PKCELL LP552035: 350 mAh, protection board cutting off at 3.0 V, 525 mA continuous (maker's
datasheet). About 315 mAh is usable down to the firmware's 3.4 V shutdown *(est.)*. The parts list now has an
unbranded 502035 (listed 350 mAh) or 602035 (listed 400 mAh) cell from amazon.de instead, with no datasheet. 502035
cells are usually 250 mAh: if this one is, the times below shrink by about 30 % *(est.)*. Test T2 measures them.

| Use | Current | Life on one charge |
|---|---|---|
| Streaming 720p at about 10 fps (bridge default) | 140-155 mA average, 366 mA peaks with the stock camera *(Seeed)*; 180-220 mA with the OV5640 and autofocus *(est.)* | **1.4-1.8 h** |
| On demand (`--on-demand`: stills only, camera idle between) | 50-70 mA *(est.)* | **4.5-6 h** |
| Talking (mic recording) | +2-5 mA *(est.)* | no real change |

The 366 mA peaks are within the cell's 525 mA. Charging runs at 100 mA through the XIAO's USB-C, about 4 h from empty.
**Condition 1:** measure the real current (test T2). If a 2 h session matters, use on-demand mode, or a 500 mAh cell
of the same footprint (the temple pocket takes a 6 mm cell).

### 4.3 Heat
The ESP32-S3 streaming over Wi-Fi dissipates about 0.6-0.8 W *(est.)*. Seeed measured 63.6 °C on the board's back
with no heat sink *(Seeed)*. Two limits matter here:
- **Skin:** parts in continuous contact (temples, nose pads) should stay under about 43 °C, the usual long-contact
  limit (IEC 60601-1 uses it for applied parts). The board is in the right block, which sits beside the temple of
  the head and may touch it: its inner wall is 2.2 mm from the board's back, an air gap. The temples hold only the
  cell and the antenna. So skin heat is a medium risk: test T3 measures the block's inner face too.
- **The printed block:** PLA Basic softens at about 57 °C (the repository's PLA assumption). The board touches the
  frame only at four printed ribs and its USB-C opening.

Measured on the board (2026-11-20, `docs/software.md`, Heat; the chip's own sensor, two minutes from 41 °C, on USB):
36 °C idle, 42 °C with the live microphone, 44 °C with the microphone and a still every 10 s, 56 °C filming. The heat
follows how continuously the radio works: the microphone's sound goes out in 250 ms pieces and the camera sleeps
between pictures. Filming stays the warm case.

Mitigations already in the design: three vents, Wi-Fi transmit power cut to 13 dBm (a room, not a field), modem
sleep, a firmware governor (about 2 fps above 70 °C chip temperature, stream off above
80 °C) and on-demand mode. The heat sinks that come with the OV5640 (7 x 6 x 7 and 14 x 14 x 7 mm) are not used:
the block leaves 5 mm behind the XIAO, taken by the battery divider and the wires, and 1 mm between the expansion
board and the outer wall (CAD, 2026-11-13).
**Condition 2:** 30 minutes of streaming at 22 °C room temperature must keep the block's
inside under 50 °C and its outside under 43 °C (test T3). If not, print the front frame in PETG or ASA (no change to
the CAD), and keep on-demand mode as the default.

### 4.4 Link: bandwidth, latency, range
A 720p MJPEG frame at quality 12 is about 50-90 kB *(est.)*: 4-7 Mbit/s at 10 fps, well under the ESP32-S3's practical
10-20 Mbit/s TCP rate at a good signal *(est.)*. A full 2592 x 1944 still is 300-600 kB: under 1 s with autofocus
*(est.)*. A frame reaches the bridge 100-200 ms after capture *(est.)*. The agent's own turn takes seconds, so the
camera's latency doesn't limit anything. The antenna lies on the right temple's outer wall, away from the head's
absorption. Expect 10-20 m indoors with one wall *(est.)*. Discovery is mDNS (`agent-eyes.local`).

### 4.5 Image quality at working distance
The OV5640 is 5 MP (2592 x 1944, 1.4 µm pixels) with autofocus. Its field of view on Seeed's module isn't published:
65-72° is typical *(est.)*. At a 40 cm working distance that covers about 54 cm across:

| | mm per pixel at 40 cm | smallest readable text (about 10 px tall) |
|---|---|---|
| 720p stream (1280 px) | 0.42 | about 4 mm: labels, connectors, tools, hand positions |
| 5 MP still (`look(detail="full")`) | 0.21 | about 2 mm (8 pt print): part numbers on boards, most markings |
| 5 MP still, part held at 15 cm (autofocus) | 0.08 | about 0.8 mm: resistor bands, small chip markings |

The camera sits 75 mm right of centre at the pupils' height *(CAD)*: beside the lens's tip, outboard of it (since
6 Nov; it was 10 mm higher, over the tip, until the blocks came down). At 40 cm its view is off the right eye's gaze by
about 6° across: nothing next to a 70° field. Glasses sit with 8-12° of pantoscopic tilt (the lens leans back), so the
camera looks down by about the same, toward the hands.

### 4.6 Voice
**Baseline (2026-11-14): a realtime spoken conversation** (`docs/realtime.md`). The wearer talks with OpenAI's
`gpt-realtime-2.1` through the glasses' own MEMS microphone (PDM, 16 kHz). The firmware streams it live on its own port
(`/audio` on :82), with the DC offset removed and a fixed gain, to `software/agent_eyes_realtime.py` on the laptop. The
answers play in AirPods paired with an iPhone near the wearer, through a page the front end serves on the LAN and
Safari plays. The laptop can be elsewhere on the same Wi-Fi. Barge-in works: the AirPods keep the model's voice out of
the glasses' mic. From the end of speech to the first sound is about 0.8-1.9 s (estimate, mostly turn detection and
the model). An hour of active use costs about $2-5 (or $0.6-1.5 with `gpt-realtime-2.1-mini`; estimates from OpenAI's
list prices), and nothing while idle. There is **no speaker in the glasses**. iOS pauses the page's audio when the
screen locks, so the phone's screen stays on while it is used.

Sound reaches the microphone through the block's vents. The mouth is about 12 cm away: at that distance speech
measured 5-8 times the room noise on the bench. A loud workshop needs the laptop's or a headset's microphone
(`--mic laptop`). Hold-to-talk on the look button (`--mic glasses-ptt`, up to 30 s) remains as a fallback without
voice activity detection.

The earlier path stays for agents driven by text. Speech-to-text runs on the laptop (Whisper: `mlx-whisper` on Apple
silicon, `faster-whisper`, or any command), so no audio leaves the laptop, and the answers are spoken with `--speak`.
A speaker in the left temple (an I2S amplifier and a small speaker, about 3 g, 20-60 mA while talking) remains a
version 2 option. The realtime front end does not need it.

### 4.7 Agent integration
- **Claude Code:** `claude mcp add agent-eyes -- python3 /path/to/software/agent_eyes_bridge.py`. MCP tool results
  with image content reach the model. The bridge returns images and text only, never `structuredContent`, because
  Claude Code was seen dropping the images when a result carried both (earlier research).
- **Codex:** an `[mcp_servers.agent-eyes]` entry in `~/.codex/config.toml` with the same command. Codex passes MCP
  image results to the model (added in openai/codex PR 5600, earlier research).
- **Realtime voice (baseline):** `gpt-realtime-2.1` is the conversational front end and Claude Code or Codex are its
  workers. Its `delegate` tool runs `claude -p` / `codex exec` in the background with the saved frames' paths and
  reads the answer back (`docs/realtime.md`).
- **Hands-free voice through an agent turn:** `--drive "claude -p --continue {prompt}"` (or a `codex exec` command)
  runs one agent turn per utterance and `--speak` reads the reply. Claude Code may also accept messages pushed by an MCP server
  ("channels"); if so, that would replace `--drive`. Not verified here.
- **Tested:** the bridge against `software/fake_glasses.py`: the MCP handshake, `tools/list`, and all seven tools
  (images returned as JPEG content), in streaming and on-demand modes. Not tested: a real agent session, real
  glasses, real speech-to-text. The realtime front end against a scripted stand-in for OpenAI's server and the fake glasses (9/9
  stages on 2026-11-13; 13 checks on 2026-11-14 with the live mic and the phone page). Not tested: a real Realtime
  session.

### 4.8 Safety, RF and privacy
- **Not eye protection.** EN 166 and ANSI Z87.1 require impact tests (Z87+: a 6.35 mm steel ball at 45.7 m/s) that a
  printed PLA frame isn't designed or tested for. The lens is an aftermarket copy of a sunglasses lens with no impact
  rating of its own. It looks like safety glasses and must not be used as them. Where eye
  protection is needed, version 2 should clip the electronics onto certified over-the-glasses safety glasses.
- **Battery:** a small protected cell (1.3 Wh) in a closed pocket on the cool side of the head, away from the board.
  Its leads are spliced to thinner wire away from the cell. Charging is at 100 mA.
- **RF:** 2.4 GHz at 13 dBm, antenna on the outside of the temple. The design isn't certified (CE RED, FCC); the XIAO
  module is. For a personal prototype that is the usual position.
- **Privacy:** the red LED on the front is lit by the firmware whenever a frame or sound leaves the glasses, and blinks
  while the mic records. The bridge keeps frames in memory only (30 s), except the frames saved for `--drive`.
  Frames the agent requests go to its model provider (Anthropic, OpenAI): only those. Tell people nearby. Recording
  others falls under GDPR in the EU.

## 5. Risks

| Risk | Likelihood | Effect | Mitigation | Retired by |
|---|---|---|---|---|
| Pod runs too hot for PLA | medium | frame creeps at the camera window | vents, 13 dBm, governor, on-demand; PETG/ASA frame | T3 |
| Battery life under 1.5 h streaming | medium | short sessions | on-demand mode; larger cell (pocket redesign) | T2 |
| OV5640 module's real size differs from the drawn one | medium | camera doesn't sit at the window | measure on arrival, redraw (CAD is parametric: `CAM_*`) | T1 |
| Lens doesn't fit as drawn | medium | loose, or doesn't seat | only its top edge, tips and notch are measured (on the FBZ Lite); copy lenses run 2-3 % small: buy it first, measure and redraw before printing | T1 (fit) |
| Lens fogged by CA glue | low | a white bloom inside | the glue cures with the lens out (`docs/assembly.md`) | T1 |
| Camera flex too short to fold forward | medium | the camera can't reach the window | measure it on arrival, before printing; if it is too short, the right block needs rework (no extension flex found yet) | T1 |
| Hinge loops fatigue | low-medium | an open wire after many folds | loops at 8.5 mm radius, the wires side by side and not sleeved, so each bends at 5x its own diameter or more (26 AWG: 7.75 mm on 1.5 mm), silicone wire | T5 (500 folds) |
| Mic too quiet through the vents | low-medium | poor transcripts | add a 1 mm port at the mic once located; headset fallback | T4 |
| Wi-Fi drops in a workshop | low | missing frames | bridge reconnects; USB-C wired mode | T2 |
| Agent costs from too many images | medium | expensive sessions | pull-based design; the tool descriptions steer the agent to few images | first real session |
| Draft firmware doesn't compile or the AF library misbehaves | medium | a day of bring-up | the stock-camera fallback (Seeed's examples work); fake glasses keep the bridge testable | M0 |

## 6. Conditions for the PASS

1. **Battery:** at least 1.5 h of streaming or 4 h on demand (T2).
2. **Heat:** inside the block under 50 °C and outside under 43 °C after 30 min of streaming (T3). If not, a PETG front frame.
3. **Fit:** the real OV5640 module and nose pads measured and the CAD updated. These are the checklist's two remaining
   failures (check 10, part models).
4. **Labelling:** it is not eye protection, and the documentation says so.

## 7. Test plan

| Test | How | Pass |
|---|---|---|
| T1 fit | dry-fit the bought parts in the printed frame | camera centred on its window, stack closes under the lid |
| T2 power | USB power meter in the battery lead, 30 min streaming, 30 min on demand | ≥ 1.5 h / ≥ 4 h extrapolated |
| T3 heat | thermocouple inside the right block and on its inner and outer faces, 30 min streaming at 22 °C | < 50 °C inside, < 43 °C outside |
| T4 voice | 20 spoken commands at arm's length from a radio at speech level | ≥ 18 transcribed right |
| T5 hinges | 500 fold cycles each, then continuity of every wire | no breaks, no change in resistance |
| T6 wear | one 2 h assembly session | no pressure marks; the agent answered from what it saw |

## 8. Plan and effort

| Milestone | Work | Time *(est.)* |
|---|---|---|
| M0 bench | XIAO, camera and cell on the desk: firmware bring-up, bridge with Claude Code and Codex, voice | 1-2 days |
| M1 build | print (about 4 h), assemble (2-3 h, `docs/assembly.md`), fit the bought lens | 1 day |
| M2 tests | T1-T5 | 1 day |
| M3 use | T6: a real assembly with the agent watching and listening | 1 session |

Cost: €109 for the first order, in three parcels (prices read 6 Nov, VAT and shipping included): amazon.de €79.02
(the board, cell, lens, nose pads and glue; dispatched by Amazon, free delivery to Luxembourg over €39), OpenELAB
€21.22 (Seeed's camera, €13.27 on sale, + €7.95) and reichelt €8.29 (the switch, button, LED, resistors and capacitor
as single pieces, €1.34, + €6.95), plus about €1 of filament. The heat-set inserts and the M2 x 10 hinge screws are
the user's own (the hinge was drawn for M2 x 10 on 6 Nov). One pair uses about €102 of it; the rest is 4 spare pairs
of nose pads. Everything from amazon.de in one parcel came to €157:
the camera there cost €33.68 and the small parts came in packs (10 switches, 100 buttons, 25 LEDs, a resistor kit, 200
capacitors). The board (€32.35) and the lens (€26.55) are most of it.
Tools assumed: a 3D printer, a soldering iron with a heat-set insert tip, a utility knife.
