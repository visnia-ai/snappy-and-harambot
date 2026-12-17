# Agent Eyes: specification

What the prototype must do and be; the numbers the checks hold the CAD to are marked (checked).

## Function
- Stream what the wearer sees to a laptop over Wi-Fi: 1280 x 720 at about 10 fps, a frame under 0.3 s old on request.
- Take a 5 MP (2592 x 1944) autofocused still on request, under about 1 s.
- Record the wearer's speech while the look button is held (16 kHz), with the frame from that moment.
- Pin the current view on a short press of the look button.
- Serve all of it to an agent as MCP tools (`software/agent_eyes_bridge.py`), and optionally drive the agent by voice.
- A red recording LED on the front, lit whenever a frame or sound leaves the glasses.
- USB-C: charging, flashing, a wired fallback.

## Form
- A wrap-around sport-glasses look: one bought shield (a clear aftermarket Sutro Lite replacement lens), a block
  behind each of its tips at the hinge corners with an end piece holding the tip, temples on hinges that fold flat.
  Its top edge follows R 95.6 mm in plan and dips 17 mm toward the tips, 139 mm across them (measured on a frame made
  to fit it, the FBZ Lite); its outline below and its thickness are estimates.
- Hinges 140 mm apart (head breadth about 145-155 mm at the ears) (checked).
- Temples fold inward through 92°; stored with the right one folded first (checked: motion, interference).
- Camera on the wearer's right, at the pupils' height, looking forward beside the lens's tip.
- Mass at most 70 g (66.5 g in the CAD, the lens's 12.7 g an estimate).
- Every wire inside the parts or in open grooves; hinges crossed in a loop near the axis, the wires side by side
  (checked: cables). All wiring 26 AWG; only the antenna's coax crosses the right hinge.
- Nothing held by tape: printed ribs, ledges, lips, a spring tongue and the lids, and a drop of CA glue for the
  camera, LED, button and switch.
- Printable on a Bambu Lab P1S in PLA Basic without changes (checked: printability, print files).

## Power and heat
- A 3.7 V LiPo with a protection board, 350-400 mAh: a 502035 or a 602035 cell (checked: the pocket takes the larger,
  37.5 x 20.5 x 6.0 mm, with 0.7 mm for it to swell, taken up by the cover's spring tongue).
- At least 1.5 h streaming or 4 h on demand (test T2).
- After 30 min of streaming: inside the electronics block under 50 °C, outside under 43 °C (test T3).

## Not
- Not eye protection (EN 166 / ANSI Z87.1 untested); not certified for RF (the XIAO module is).
