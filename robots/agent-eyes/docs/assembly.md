# Building a pair

Prototype build. Allow an afternoon: about 4 h printing, 2-3 h assembly. Bring the electronics up on the bench first
(step 1): nothing here is worth gluing until the camera and the bridge work. Nothing is taped: parts sit in printed
ribs, ledges and lips, under the lids and covers, and the four small parts get a drop of CA glue.

Tools: 3D printer (the checks assume a Bambu Lab P1S, 0.4 mm nozzle, PLA Basic), soldering iron with a heat-set
insert tip, flush cutters, tweezers, small Phillips/flat screwdriver, multimeter, heat gun or a lighter for
heat-shrink, USB-C cable.

## 1. Bench bring-up (before anything is glued or soldered)

Steps 1-10 of the animation (`docs/assembly_animation.html`, the "Agent Eyes Assembly" page) show each of these.
Connector names are from Seeed's model of the board (not kept here; `vendor/drawn/seeed-xiao-esp32s3-sense.step` is drawn in its frame).

1. **What arrived.** The XIAO (the small board with the USB-C port and a metal shield) with the Sense expansion board
   pressed on (microphone, microSD slot, camera socket), the stock camera plugged into it (a red cap on its lens), a
   flex antenna on a thin coax with a U.FL plug, two 7-pin headers and two stick-on heat sinks; the OV5640 on its own
   flex. The headers and heat sinks stay in the bag: the wires solder straight onto the pads, and the right block has
   no room for either. A clean, non-metallic surface; touch something grounded first. No
   battery: USB-C powers everything.
2. **Slide the Sense board off** (it comes pressed on). Hold one board in each hand and push sideways from one
   end, so the Sense board slides off the 30-pin board-to-board connector (Hirose DF40) one edge first. Seeed: never
   pry the boards straight apart, twist or rock them (bent pins, a broken socket).
3. **Swap in the OV5640.** On the Sense board's outer face, the camera's flex sits in a 24-pin FPC socket with a dark
   hinged lid (JUSHUO AFC01-S24FCA-00), at the end away from the USB-C. Photograph how the stock flex sits (which side
   its gold contacts face). Flip the lid up with a fingernail (it swings about 90 degrees and stays on), slide the
   stock flex out and keep that camera as a spare. Slide the OV5640's flex in the same way round, square and all the
   way in, press the lid flat and tug gently: it must not move. A slanted flex gives a black or striped picture.
4. **Clip the antenna onto the XIAO.** The U.FL socket is on the XIAO's shield side, at the end away from the USB-C,
   beside the board-to-board plug; the Sense board covers it, so it goes on now. Hook one side of the plug's rim on,
   then press the other side down with a fingertip until it snaps; it then turns without lifting. To take it off,
   lift one side; never pull the cable. With the USB-C at the bottom and the shield facing you, the U.FL is at the
   top right and the board-to-board plug to its left. Turn the plug so the coax runs straight down the right edge,
   in the 2.6 mm strip between the shield and the D0-D6 pads, and out at the bottom right beside the USB-C: that is
   its path in the frame (between the boards, clear of the shield and the BOOT/RESET buttons), and the Sense board
   covers it. Never across the board-to-board plug: the Sense board would pinch it.
5. **Press the Sense board back on**, outline on outline, the camera socket's end over the antenna's end. Press with
   both thumbs until it clicks; the boards are parallel and the coax is not pinched. Let the camera lie face up, not
   hang by its flex.
6. **Arduino IDE** (once): add the board manager URL
   `https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json`, install "esp32" by
   Espressif (3.x) and the OV5640 autofocus library Seeed recommends (ESP32_OV5640_AF). Tools: Board "XIAO_ESP32S3",
   PSRAM "OPI PSRAM", Partition Scheme the default (3MB APP). Copy `secrets.h.example` to `secrets.h` with your Wi-Fi's name and
   password (2.4 GHz only; never committed). The firmware is a draft that has never been compiled: expect errors on
   this first build.
7. **Flash.** USB-C to the laptop, pick its port ("usbmodem" on macOS), upload. If the port doesn't appear or the upload
   fails: unplug, hold BOOT (B, by the USB-C), plug in, release, upload, then press RESET (R). Serial Monitor at 115200
   shows it joining Wi-Fi as `agent-eyes.local`. It gets hot while streaming (Seeed warns of burns).
8. **First pictures.** `python3 software/agent_eyes_bridge.py --selftest`: every tool `ok`. Check a full still for
   focus and which way up it is. Stream for 10 minutes and note the chip temperature in `status` (an early look at
   test T3).
9. **Talk to it.** `claude mcp add agent-eyes -- python3 <path>/software/agent_eyes_bridge.py`, a new session, "look and
   tell me what you see". The button is in the reichelt parcel: hold a short wire from D1 to GND while you speak (USB-C
   at the top: D1 is the second pad on the D0-D6 side, GND the second on the other side, between 5V and 3V3). No LED
   yet, so nothing lights.
10. **Measure the drawn parts** and send the numbers before gluing or soldering: the lens (height at the middle and the
    tips, thickness, the tips' shape), the OV5640 module (square, depth, barrel, where the flex leaves) and its flex
    (length from the module to the end of its contacts, width: it is much longer than the stock camera's, roughly
    60-70 mm from a photo), the antenna (the flex's length and height, the coax's length from the flex to the plug's
    tip: the route needs about 95 mm) and the cell (size, leads, a plug or a third wire). Then unplug the OV5640 again: it is glued into the frame
    on its own and plugged in when the XIAO goes in.

## 2. Print

Files: `out/stl/` (each part turned the way it prints, standing on the bed). PLA Basic, 0.16 mm layers, 3 walls,
25 % gyroid infill. If test T3 fails (heat), reprint `front_frame` in PETG.

Bambu Studio projects, one bed each with these settings saved in it: `cad/print_projects.py` (from the repository root,
`.venv/bin/python robots/agent-eyes/cad/print_projects.py <BambuStudio.app> --deliver <folder>`). Two beds: 1 the frame
and both temples in black (2 h 13, 35 g, 29 min of it supports), 2 the lids and covers in the accent colour (10 min,
4 g); Bambu Studio's estimates, 2026-11-08.

| Part | g | On the bed | Supports |
|---|---|---|---|
| front_frame | 15.4 | upside down: the brow bar's top (the blocks' wall tops 10 mm above the bed) | tree, build plate only: under the blocks' wall tops, the hinge knuckles and the blocks' floor openings |
| lid_L, lid_R | 0.6 each | top face down | none |
| temple_L, temple_R | 7.0 / 7.1 | outer face down | tree, under the middle knuckle |
| cover_L, cover_R | 1.2 each | head side down (the spring tongue's bump up) | none |

The accent colour (lids, covers) is a second filament, or the same one.

## 3. Lens

1. The lens is a clear aftermarket replacement lens for the Oakley Sutro Lite (OO9463; amazon.de B09MS14T6X), not
   the Sutro or the Sutro S, whose lenses differ. Before printing, measure it against the CAD (`docs/parts.md`):
   copy lenses run 2-3 % small.
2. Dry-fit it into the bare frame: hold the frame upright and push the lens up from below, its tips into the slots
   at the feet of the end pieces under the blocks, then its top edge into the brow bar's channel, which follows the
   edge down toward the tips, until it seats. Friction holds it, as in the FBZ Lite. Take it out again and keep it
   wrapped until the end: CA glue's fumes fog polycarbonate.

## 4. Inserts and camera

The order below is the animation's (`docs/assembly_animation.html`, published as the "Agent Eyes Assembly" page; its
data comes from `cad/assembly_anim.py`, which reads the CAD). **Every solder joint is made on the bench, off the
frame.** The harness is finished and tested first, then laid into the frame. Every passage it takes is open to an
edge (the brow groove, the blocks' floor slits, which are open at the back, the temples' notches, which are open
below), except three closed windows: the port through each block's inner wall into the brow groove (about 7 x 2 mm)
and the switch's window. Wires go through those bare end first, never with a part on the end.

1. Melt the two ruthex M2 x 4 inserts into the top knuckles' holes from above, flush, with the insert tip at
   about 210 °C. Let them cool.
2. The camera has nothing to solder, so it goes in first. Lower the OV5640 module into the right block's front
   bottom corner, onto its printed ledge beside the lens's tip, its barrel in the window. Add a drop of CA glue at
   one edge. Its flex stays free. Let it cure while you solder.

## 5. Harness, on the bench

All of it is 26 AWG silicone wire. Heat-shrink every joint and sleeve every bare lead. Wire lengths are the CAD's
routes, joint to joint, plus 2 mm stripped at each end and what each step needs to be done off the frame:

| Wire | Cut | From the CAD's route |
|---|---|---|
| red, XIAO BAT+ to the switch | 205 mm | 174 mm, plus 30 mm pulled out of the switch's window to be soldered outside |
| red, the switch's middle pin to the cell | 70 mm | 62 mm, less the cell's 6 mm lead, plus the splice and 10 mm spare |
| black, XIAO BAT− to the cell | 260 mm | 243 mm, less the cell's lead, plus the splice and 20 mm spare |
| D0 to the LED's 1 kΩ | 32 mm | 28 mm |
| D1 to the button's upper leg | 33 mm | 29 mm |
| BAT− to the button's lower leg (GND) | 23 mm | 19 mm |
| the LED's cathode to the button's lower leg | 8 mm | 4 mm |

The right block's parts and wires are in the CAD (`out/pictures/wiring.png`) and clash-checked against the block, the
XIAO, the camera, the LED, the button and the lid. Between the XIAO's back and the inner wall there are 5 mm: the
resistors and the capacitor lie on the board, and the short wires run along the wall in lanes, front to back red,
black, GND, D1, D0, crossing over the parts. The battery pads are on the XIAO's back, BAT− level with D2 and BAT+ level
with D3, 4.4 mm in from the D0-D6 edge (read off Seeed's back pinout, ±0.5 mm).

1. XIAO: the antenna is on from the bring-up (step 1.4), its plug between the two boards.
2. Divider, on the XIAO's back, lying flat:
   - one 100 kΩ along the board just above the battery pads, its front lead bent down to D2 and its back lead turned
     back under it to BAT+;
   - the other 100 kΩ along the board below the pads, its front lead to D2 and its back lead to the GND pin on the far
     (VUSB/GND/3V3) edge;
   - the 100 nF under that resistor, its two leads soldered onto the resistor's leads.
3. The red 205 mm wire on BAT+ (with the divider's lead), the black 260 mm on BAT−.
4. LED and button, held as they sit in the block:
   - LED: cut its leads to 2 mm and solder the 1 kΩ's lead onto the anode (the longer one), so that the resistor lies
     along the LED's top, pointing back;
   - button: of its two legs on the short side that faces the XIAO (4.5 mm apart; check with a meter that they are
     open until pressed), the lower one is GND, the upper one D1;
   - an 8 mm jumper from the LED's cathode to the button's lower leg.
5. The three short wires: D0 to the 1 kΩ's free lead, D1 to the button's upper leg, BAT− to its lower leg (on BAT−
   with the black wire).
6. Test it now, while every joint is in the open: flash `firmware/agent_eyes/agent_eyes.ino` and run it on USB-C.
   `look()` lights the LED; holding the button records.

## 6. Into the frame

Where wires go round a hinge they lie side by side, each free: never sleeve them together there. A 3 mm bundle
would need a 12 mm bend radius to survive the folding, and the loop is 8.5 mm. Check polarity with a multimeter at
every joint, and never let the cell's leads touch: splice one wire at a time.

1. LED and button: the short wires let the XIAO wait only about 14 mm above its seat, its lower part in the block.
   The LED and button go down past its front edge into the front of the block. Press the LED into its hole in the
   front wall from inside (a snug fit), its resistor on top, and add a drop of CA glue. Set the button against the
   outer wall above the camera, plunger through its hole, and add a drop of CA glue.
2. XIAO: thread the red and black wires' ends out through the port in the block's inner wall. The coax comes out at
   the boards' bottom corner beside the USB-C (D0-D6 side): bend it outboard, along under the expansion board, and
   down through the floor slit, which is open at the back (in the CAD: 45 mm in the block, 0.14 mm over the floor,
   0.57 mm from the boards). Lower the boards until the expansion board's connector reaches the camera's flex, fold
   the flex 90 degrees and plug it in, then lower the stack between the printed ribs, USB-C down into the floor's
   opening, pulling the wires through as it goes. Lay the short wires in their lanes along the inner wall, over the
   divider: front to back red, black, GND, D1, D0.
3. Brow: press both wires into the open groove in the brow bar's back face, one behind the other, and thread their
   ends in through the left block's port. Lead the black on down through the left block's floor slit (press it in
   from behind) and leave it hanging. Push the red's end out through the switch's window in the outer wall and pull
   about 30 mm through.
4. Switch, outside the frame: solder the red wire's end to one outer pin and the 70 mm red wire to the middle pin,
   and heat-shrink both. Feed the new wire in through the window, push the switch in after it, knob outward, until
   its feet meet the two printed stops (it goes in from outside only), and pull the first wire's slack back up into
   the block. A drop of CA glue at the window's edge. Lead the new wire down through the floor slit beside the black.
5. Cell, with the switch off and the left temple still off: cut its leads 6 mm from its protection board (cut off the
   plug if it has one; a third, thin wire is a temperature sensor: insulate it and leave it unconnected). Splice red
   to red and black to black, one at a time, and heat-shrink each. Short leads keep both splices in the 4 mm gap at
   the pocket's front, above the notch: a stiff splice must never sit in the hinge's loop. Check the cell's voltage
   at the XIAO's BAT pads with the switch on, and nothing with it off.
6. Left temple: lay the cell in the pocket against the outer wall, label outward, the splices standing in front of
   it and the wires down through the notch. Hold the temple's knuckle between the frame's two. Lay the two wires in a
   loop under the hinge (about 17 mm across, side by side in the loop's plane). Push an M2 x 10 cheese-head screw
   (DIN 84) up from below, through the bottom knuckle (its head sinks into the counterbore), the temple's knuckle
   and the middle of the loop, into the insert. Tighten it with a small flat screwdriver (2-3 mm blade) until the
   hinge holds its position without being stiff. No thread locker on PLA.
7. Right temple: bow the flex antenna slightly and snap it in behind the two lips on the temple's outer wall, the
   coax down through the notch. Hold the knuckle between the frame's two, loop the coax under the hinge and screw it
   as on the left.
8. Switch on and test before closing anything: Wi-Fi within 10 s, `status` reads 3.7-4.2 V, `look()` returns a frame
   and lights the LED. Fold each temple once and check again. Switch off.

## 7. Close

1. Press the lids onto the blocks: their two tabs grip the front and back walls, and the right one sits just over the
   XIAO.
2. Snap the covers over the temple pockets. The left cover's spring tongue presses the cell against the outer wall.
3. Nose pads: trim the stick-on pads to about 6.5 x 6 mm and stick them on the bridge legs' inner faces.
4. Fit the lens as in the dry fit (step 3): tips into the end pieces' slots from below, then the top edge up into the
   channel.
5. Fold each temple 20 times and watch that each loop rolls without catching and its wires stay side by side.

## 8. Check

| Check | Expect |
|---|---|
| Switch on | the XIAO's charge LED, Wi-Fi up within 10 s (`status`: battery 3.7-4.2 V) |
| `look()` | the recording LED lights while the frame is sent |
| hold the button, speak | the LED blinks; `wait_for_voice` returns the words |
| USB-C plugged in, switch on | the XIAO's charge LED is lit |
| fold both temples | the right one first, then the left on top (the stored pose in the CAD) |

Then run tests T2-T5 of `docs/feasibility.md`.
