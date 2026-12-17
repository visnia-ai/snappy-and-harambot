# The bonnet's plan (2026-10-29, a proposal)

The Pi's side of the wiring, on the Adafruit Perma Proto Bonnet Mini (3203): every device plugs into a header on the
bonnet, and the bonnet's own copper does the joining. Nothing is soldered to the Pi's pins (the user, 2026-10-29), and
the board's rails and 3-hole strips are used as they are: no rails added. `analysis/bonnet_plan.py` checks it (no part
or plug on another, nothing in a hole twice, the links counted) and draws it: `out/bonnet_plan.png`. The hub view in
Robot Studio (Electronics, Hub (3D)) draws this build (the user, 2026-10-29: the UBEC, the UART, the IMU and both
microphones; the eyes and the amplifier later): J1, J2, J3 and J6, the IMU, 11 links (`docs/hub_assembly.json`).

## The bonnet as it comes

From Adafruit's board file (github.com/adafruit/Adafruit-Perma-Proto-Bonnet-PCB, read 2026-10-29):

| Copper | Holes | Joined to |
|---|---|---|
| 25 breakout pads, one row below the 2 x 20 header | 1 each | one GPIO line each: SDA, SCL, TXD, RXD, GPIO4, 17, 18, 27, 22, 23, 24, 25, MOSI, MISO, SCLK, CE0, CE1, 5, 6, 12, 13, 16, 19, 20, 21 (not 26) |
| 19 upper strips, 19 lower strips | 3 each, in a column | nothing: a strip joins only its own 3 holes |
| 5 V rail and 3.3 V rail, on one row | 8 and 13 | Pi pins 2 and 4; pins 1 and 17 |
| GND rail, under it | 21 | every GND pin |
| loose holes at the two short edges | 10 each side | nothing |

The 5 V rail reaches pins 2 and 4 through a 0.4 mm trace about 30 mm long, the narrowest part of the Pi's supply.
Every peripheral at its most draws about 1.7 A at 5 V (the Pi 3 A+ about 1.0 A with nothing on its USB port, the
camera 0.2, the amplifier's loudest 0.4, the eyes, IMU and microphones under 0.1; estimates), where the trace warms
about 21 C and drops about 0.06 V (IPC-2221, 1 oz copper assumed), and the Pi gets about 4.84 V with the UBEC's
lead, clear of its 4.63 V warning. No bypass (2026-11-02, the user: dropped); the UBEC's 3 A is its limit, not a
load. Check it on the bench under full load: `vcgencmd get_throttled` reads 0x0 with no under-voltage.

**Height:** the dome leaves 7.5-9 mm over the strips, 6.5-8 mm over the breakout row and 5.8-7.5 mm at the header's edge
(the CAD's shell over its bonnet). A plug standing on a straight header (about 20 mm) does not fit, so every header is
right-angle, its housing lying on the board (about 4 mm).

## What connects (parts/ELECTRONICS.md, Wiring)

| Device | Wires to the bonnet | Where | Links |
|---|---|---|---|
| UBEC output | 5 V, GND | J1: the rails' first holes, its JR plug lying off the left edge, its signal way empty | 0 |
| Bus adapter, UART | TX, RX, GND | J2: straight into the TXD and RXD pads (pins 8, 10). J3: GND, in a loose hole beside J2 | 2 (GND) |
| IMU (BNO085), soldered on | VIN, GND, SCL, SDA | its pins in strips 3-8 (below) | 4 (1 bridge) |
| Eyes (DualEye) | 9 signals; 3.3 V, GND | J4: straight into the 10 pads MOSI-GPIO16 (MISO unused). J5: the rails' last holes | 0 |
| Both microphones, and the amplifier later | BCLK, LRCLK, mic DATA, (amp DIN), (amp 5 V), 3.3 V, GND | J6: upper strips 13-19 | 5 now, 2 with the amp (1 bridge) |
| Camera | ribbon to the Pi | - | 0 |

13 links in all, insulated wire on the bonnet's underside (3 of them bare bridges between neighbouring holes); 6 headers.
This build makes 11 of the links (the amplifier's DIN and 5 V wait) and fits J1, J2, J3 and J6 (J6 with all 7 pins, its
plug's ways 4 and 5 empty).

**What is built in and what is soldered.** The bonnet's copper already joins every Pi pin to a place on the bonnet: the 5 V
rail to pins 2 and 4, the 3.3 V rail to 1 and 17, the GND rail to every GND pin, and each GPIO line to its own pad. A
header soldered straight into a pad or a rail (J1, J2, J4, J5) needs nothing else. A part in the 3-hole strips (the IMU,
J6) is joined to nothing until a link runs from another hole of its strip to the pad or rail it needs; J3 sits in a loose
hole, as no GND hole is free beside J2. The links go on last (2026-11-02, the user: top side first), laid flat on the underside (2026-11-03,
the user): each end stripped and tinned about 1.5 mm, no longer than its pad, laid on its tinned pad and reflowed,
not through the hole; a dab of hot glue or Kapton holds each wire so a pull can't lift a pad. W6 joins J3's pin joint, so it comes after J3. The only soldering on the Pi's side is the kit's 2 x 20 socket, onto the bonnet.

**The microphones** (Adafruit 6049, its board file read 2026-10-29): pins VDD, GND, BCLK, DATA, WS, SEL in one row; SEL
is pulled to GND on the board through 47 k, so the left one needs nothing and the right one has SEL joined to VDD. One
harness from J6 to the left one, on from its holes to the right one (two leads in each of the left one's holes), the leads
soldered into the microphones (glued behind the face) and plugged at the bonnet.

**The IMU:** its two 6-pin rows are 7 pitches apart, as the upper strips' top holes are from the lower strips' bottom
holes, so it solders across the board, each pin in a strip of its own, 2.5 mm up on its header's plastic (7.0 mm tall
with its STEMMA sockets; 2026-11-03, the user: not lower). Its top edge ends 0.3 mm short of J2's RXD pin and J4's first
pin (this plan's numbers), too close to rely on: the plastic lifts it over those headers. The dome is 6.5-9.2 mm over the
bonnet across it and comes within 0.5 mm of its back STEMMA socket (the CAD, `out/studio` meshes, 2026-11-03). Soldered
at both ends, not plugged: a socket under it would not fit under the dome. Adafruit's straight header from its bag, not
the right-angle strip, cut in two 6-pin pieces: long ends down into the bonnet's holes with the plastic on the bonnet,
the IMU on the short ends, its 12 joints soldered on top, then the 12 underneath and the long ends trimmed to about 1 mm.
Turned so its VIN row is at the top: INT, SDA, SCL, GND, 3Vo, VIN in upper strips 3-8; CS, DI, RST, P1, P0, BT in lower
strips 3-8, unconnected (P0 and P1 pulled low on the board: I2C). Its links, underneath after it: SDA and SCL to their
pads, GND to the GND rail, VIN to the 3.3 V rail (a bridge: strip 8's bottom hole is over the 3.3 V rail's first). INT and
RST stay free in their strips for later. Its board (Adafruit's STEP: pins 6.85 to 19.55 mm from one edge) covers strips 1-10, the 5 V rail's holes 2-8 and the
3.3 V rail's first three, and hangs 1.35 mm past the bonnet's lower edge; J1 takes the 5 V rail's first hole.

**The cables from the bonnet, in the CAD (2026-11-03).** Each harness is drawn along its route as a tube of its
bundle's size and checked against the whole robot (the interference and cable checks pass: every bend at least the
bundle's 2.4 mm). Lengths are the drawn routes between the plug and the device; add the plugs' ends and some slack.

| Harness | Wires | Route | Drawn |
|---|---|---|---|
| J1 to the UBEC | its own 3-wire lead | from the UBEC's end along the Pi's -y edge, west of the adapter's mode jumper, under the amplifier, up behind J1 | 181 mm (check the lead is that long) |
| J2, J3 to the adapter's UART | 3 Dupont jumpers | down past the bonnet's back edge, along the Pi's -x edge, over the adapter's UART plug and into its top | 76 mm |
| J4, J5 to the eyes | 10 + 2 | down past the bonnet's back edge, forward over the hub cables, to the eye board's back top edge | 86, 29 mm |
| J6 to the amplifier | 5 (BCLK, LRCLK, DIN, 5 V, GND) | over the Pi, to its pins from below | 83 mm |
| J6 to the right microphone | 5 (BCLK, LRCLK, DATA, 3.3 V, GND) | over the Pi, down past its -y edge, under it, down through the top plate's middle opening, forward between the plates | 140 mm |
| right to left microphone | 5, in parallel | behind the face bracket | 72 mm |
| amplifier to the speaker | 2 | soldered on the amplifier's back, along it, under the speaker's ring | 19 mm |
| camera ribbon | the camera's own | back through the face bracket's slot, up the gap at the top plate's front edge, over the UBEC, down into the Pi's connector | 85 mm |

Estimated, to check on the parts: where the eyes' connector is on their board (Waveshare's model has none), the
speaker's solder pads, the UBEC lead's length and its ferrite ring (not placed). Lifting the shell takes the
microphones (glued in the face), the speaker and the amplifier with it: unplug J6 and draw the microphones' harness
back out through the plate's opening. Not drawn: the hub's leads to the adapter (DC+, DC-, D), the UBEC's input leads
and the XT30's pigtails, which run on the top plate by the adapter and the UBEC (not checked).

**The amplifier:** off the bonnet (2026-11-02, the user), under the dome beside the speaker (2026-11-03, the CAD): hung chip side down by its two dia 2.5 holes on two M2 x 6 screws up into bosses printed in the dome (no foam tape: the user), its pins forward to J6's harness, which reaches them from below, its speaker leads soldered on its back and run along it under the speaker's ring. Its screw terminal is not fitted. On the bonnet (as the CAD had it before) it left no room for J3, J5 or the microphones' plug.

| Link | From | To |
|---|---|---|
| IMU SDA | upper strip 4 | SDA pad |
| IMU SCL | upper strip 5 | SCL pad (J3's plastic sits over that pad: its end kept inside the hole) |
| IMU GND | upper strip 6 | GND rail |
| IMU VIN | upper strip 8 | 3.3 V rail (bridge) |
| UART GND | GND rail, hole 2 | loose hole L8, then bridged to L10 (J3's pin) |
| BCLK | upper strip 13 | GPIO18 pad (pin 12) |
| LRCLK | upper strip 14 | GPIO19 pad (pin 35) |
| mic DATA | upper strip 15 | GPIO20 pad (pin 38) |
| amp DIN | upper strip 16 | GPIO21 pad (pin 40) |
| 5 V | upper strip 17 | 5 V rail, hole 8 |
| 3.3 V | upper strip 18 | 3.3 V rail (bridge) |
| GND | upper strip 19 | GND rail |

Open: the order of the bus adapter's UART pins (not in Waveshare's model: check the board); the adapter's ground now
only through J3 (the hub's layout of 29 Oct has no G lead for it); the amplifier's place.
