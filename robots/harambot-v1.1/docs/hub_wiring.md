# Harambot's crab-derived hub diagram

The hanging HD-1910 crab's `docs/hub_layout.perfboard.json` and `docs/hub_assembly.json` are the source of truth.
Harambot uses the same 3D renderer and wiring topology, with the adaptations below. Its old hand-drawn
Electronics view is superseded. Regenerate the two Harambot JSON files from the repository root with:

```bash
.venv/bin/python robots/harambot-v1.1/analysis/hub_diagram.py
.venv/bin/python robots/harambot-v1.1/analysis/verify_hub_diagram.py
```

The generator records the source file hashes. The circuit verifier checks each connector against the common
data/positive/ground circuits, the bonnet's actual copper groups, every IMU conductor and separation of the
7.4 V, 5 V and 3.3 V nets. It also measures rail pitch, nominal same-face wire separation and clearance to
the measured drill regions. An insulated jumper joins only its ends; a bare rail joins the pads it passes.

## Board and connectors

The user selected **52 × 32 × 1.6 mm**, cut on a 2 mm grid (columns 1–27, rows A–Q). Row A is the bottom
of the upright rear board; Q is its top. The component face points toward the rear shell, the solder face
toward the cradle. The user's board has **two Ø2.5 mm drilled holes**, approximately **15–16 mm from the
top and from the nearest side**. The view uses **15.5 mm nominal**: from the upper-left corner their centres
are (15.5,15.5) and (36.5,15.5) mm. These are metric positions between grid holes. The four old corner holes
and their hardware are removed from this view. The robot CAD now has them: the board sits on two partition posts in the backpack
(`docs/backpack.md`, 2026-11-03).

The five TE 292253-3 right-angle headers use the **third grid slots from each side**: column **3** on
the left and **25** on the right (4 mm from the cut edges). Their housings and plugs overhang outward.
There are **two on the left** (leg, arm) and **three on the right** (leg, neck, arm), all facing outward.
The source's pin-net assignments are retained; each chain starts at one connector and is daisy-chained.

| Connector | Chain | Servos | D pad | V pad | GND pad |
|---|---|---:|---|---|---|
| RL | Right leg | 5 | C25 | D25 | E25 |
| N | Neck | 3 | H25 | I25 | J25 |
| RA | Right arm | 3 | M25 | N25 | O25 |
| LL | Left leg | 5 | E3 | D3 | C3 |
| LA | Left arm | 3 | O3 | N3 | M3 |

## Spaced rails and jumper landings

The bare rails now use columns **10 / 12 / 14 / 16 / 18**, carrying **D / + / GND / + / D**. They have
**4 mm centre spacing**, leaving an unused column between each pair. The two positive rails join at the
off-board positive splice; ground uses its negative splice. The 18 AWG power rails, 26 AWG data rails and
16 AWG XT30 pigtail are retained. The three power rails run from row B to O. Adapter D/V leave at **O10/O12**;
the UBEC input leads use dedicated **B14 (GND) / B16 (+)** pads, 4 mm apart.

The data rails remain joined by an insulated top jumper on row H. All other top jumpers are insulated too.
They fan out from the fixed 2 mm connector pin pitch into staggered main runs and landing pads:

| Chain | Positive landing | Ground landing |
|---|---|---|
| Left leg | G12 | C14 |
| Left arm | N12 | L14 |
| Right leg | C16 | E14 |
| Neck | G16 | K14 |
| Right arm | M16 | O14 |

The neck positive jumper goes from I26 via I22/G22 to G16, avoiding the right mounting-hole region.
Its ground jumper goes from J26 via J23/K23 to K14, avoiding the capacitor leads. The source's short bare
bridges at the connector pins remain; those pin joints cannot be spread beyond their connector's pitch.

C1, the 1000 µF / 16 V capacitor, lies on the component face near the centre. Its positive pin goes through
**J16** and its striped negative pin through **J14**, directly onto the positive and ground rails. The former
capacitor ground bridge and UBEC ground bridge are removed. Solder the insulated jumpers beneath the can first.
Both untrimmed leads extend **3 mm past the solder face** in the view. Switch to **Underside** for the
`C1 · + J16 · − J14` label; selecting C1 also highlights both tails and their solder joints. These long tails
are shown for identification: trim real leads at the solder joint after soldering to prevent them bending into
other conductors ([Adafruit soldering guide](https://learn.adafruit.com/adafruit-guide-excellent-soldering/common-problems)).
The 3D view lifts the Ø8 mm can 1.2 mm over those jumpers, giving a 9.2 mm component height. This exceeds
the shell's nominal 6 mm allowance; installed clearance and retention still need validation. Diagram placement
and all installed cable bends remain schematic. The spacing verifier uses nominal wire diameters and straight
routes; it does not establish real solder-blob clearance, flexible-wire restraint or installed shell clearance.

## Bonnet and adapter

Use the crab's Pi 3 A+ and Adafruit Perma-Proto Bonnet Mini arrangement. J1 takes the Hobbywing UBEC's
5 V/GND JR plug (signal way empty), J2 takes UART TX/RX, and J3 UART ground. The adapter has **five conductors**:
D/V to the hub and TX/RX/GND to the bonnet. Its ground returns through UART as in the crab source, replacing
the former Harambot D/V/G lead. The adapter remains on its four front-belly posts, in mode A; the DC jack,
power terminal and USB remain unused. Check the labelled UART/socket pin order on the actual adapter.

**R1, in the adapter's RX wire (added 2026-12-01).** A 1 kΩ, 1/4 W resistor in series with the wire from the adapter's
RX pin to the Pi's RXD (bonnet J2), soldered in **at the adapter end** and sleeved. It limits the current the adapter
drives into the wire on each edge. It is the fix for the corrupted servo replies: without it, once a servo answered,
the adapter's RX output carried 60 ns low spikes at 3-6 MHz and every reply arrived corrupt. Measured 2026-12-01 on
the bench supply, at three stages up to the fully reassembled robot: with R1, no corrupt reply in about 160,000
(pings flat out, CPU load, IMU polled at 100 Hz, each servo alone, cables moved by hand) and no spikes on the line
(`out_bus_tests/2026-12-01/README.md`; not yet measured on battery power). Fit no pull-up on the Pi side of it: with
1 kΩ in series, a 2.2 kΩ pull-up would lift a low to about 1 V. If spikes ever return, the next step is 220 pF from
RXD to ground at the Pi. Never a 100 nF there: with 1 kΩ it would erase the data.

Harambot's IMU remains on the chest plate, rather than soldered onto the bonnet. Bonnet J4 is a right-angle
four-pin header in upper strips 3–6, pointing toward the strips' lower edge in the diagram. Installed, that edge
is the bonnet's top: the plug points up the head and the harness turns back round the board to the neck. Its
harness goes to the upper STEMMA QT socket on the BNO085. Four insulated underside links use the bonnet's
existing rails and pads. The header and plug lie over their holes, so **solder all four on the underside** and
keep the top flat:

| J4 pin | Strip | Signal | Underside link | Pi physical pin |
|---|---|---|---|---:|
| 1 | A3 | VIN at 3.3 V | A3.3 → 3V3.1 | 1 / 17 |
| 2 | A4 | GND | A4.3 → GND.7 | GND |
| 3 | A5 | SDA | A5.2 → SDA pad | 3 |
| 4 | A6 | SCL | A6.2 → SCL pad | 5 |

The bonnet plugs onto the Pi's header; nothing is soldered to the Pi pins. Install the chest IMU and QT lead
before the neck mount and shell, then fit the adapter and rear hub to the removed shell and leave service slack.

## Nose camera and reserved audio upgrade

The Camera Module 3 Wide is now modelled on an internal nose carrier, connected to the low forward-facing CSI socket of the front-mounted Pi. Its 30 mm, 15-way CSI routing envelope stays in front of the neck column; nothing is added to the bonnet for the camera. See `front_head.md`.

The audio upgrade is not fitted. Build today with J1–J4 only and leave **strips A9–A13 and A15–A19, the holes below them, 3V3.2,
GND.11, GND.17, 5V.8 and pads C7, C23, C24, C25 empty**. The diagram draws the upgrade at 50%.

| Header | Pin | Strip | Signal | Underside link | Pi pin | Goes to |
|---|---:|---|---|---|---:|---|
| J5 mics | 1 | A9 | 3.3 V | A9.3 → 3V3.2, bare bridge | 1 / 17 | 3V on both mics |
| | 2 | A10 | GND | A10.3 → GND.11 | GND | GND on both |
| | 3 | A11 | BCLK | A11.3 → GPIO18 | 12 | BCLK on both |
| | 4 | A12 | LRCLK | A12.3 → GPIO19 | 35 | WS on both |
| | 5 | A13 | DIN | A13.3 → GPIO20 | 38 | DOUT on both |
| J6 amp | 1 | A15 | 5 V | A15.3 → 5V.8 | 2 / 4 | VIN |
| | 2 | A16 | GND | A16.3 → GND.17 | GND | GND |
| | 3 | A17 | BCLK | A17.3 → A11.2 | 12 | BCLK |
| | 4 | A18 | LRCLK | A18.3 → A12.2 | 35 | LRC |
| | 5 | A19 | DOUT | A19.3 → GPIO21 | 40 | DIN |

Both are right-angle headers like J4, with their plugs lying on the bonnet; solder every link on the underside.
J5's plug forks to both ears. Tie SEL to GND on the left mic and to 3.3 V on the right, at the mic boards. Leave
the amp's GAIN and SD unconnected. Run the amp and mics in the head, so no I2S crosses the neck. The camera uses
the Pi's CSI connector, which sits 2.7 mm clear of the bonnet's edge: it needs nothing on the bonnet.

Mics and amp share one I2S block, so they run at the same sample rate. The amp's 5 V comes off the rail near J1,
not through the Pi's 0.4 mm trace, but the camera's current does use that trace (rated about 1 A, an estimate).
An inner-sphere estimate gives the J5 and J6 plugs 20.3 and 14.0 mm to the head wall; it ignores any part fitted
there later. The CAD does not have the right-ear pocket, amp or speaker yet. The camera is now the complete maker STEP with an internal carrier and a short CSI routing envelope. Adding hardware changes the model hash and requires motion-reference regeneration.

## Preceding CAD revision

The hub's lower edge and y=45.5 solder face stay fixed. The upper two posts move up 4 mm with the taller PCB.
The ventilation panel also moves up 4 mm, retaining 91 open holes and the former post-to-vent clearance.
The 118 mm torso depth, 9.2 mm cradle-to-PCB gap, front adapter, IMU, frame, cradle and servo frames remain.
`analysis/verify_hub_board.py` measures the four mount seats/driver paths, connector/plug boxes, the existing
belly/IMU assembly interfaces and 99 joint poses without invoking a design-check runner. Its diagram-to-CAD
mount comparison will fail until the shell has been adapted to the measured two-hole board. The current
electronics-view change does not establish installed shell clearance for the capacitor or outward connector housings.
Use the new combined shell/belly STEP in `out_hub_diagram/step/`; the preceding compact-back frame and cradle
can be reused. Part URLs in electronics.json are references copied from the crab; prices were not rechecked.
