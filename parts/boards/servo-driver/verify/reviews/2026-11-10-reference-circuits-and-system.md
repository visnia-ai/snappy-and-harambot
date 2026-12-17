<!-- Independent review by a separate reviewer agent on 2026-11-10 (it saw the netlist and footprints, not the
designer's reasoning). Kept as received; what was done about each finding is in ../../VERIFICATION.md. -->

## Verdict

I found no blocking electrical error in the half-duplex section. It is not an exact copy of the Waveshare circuit, though: one resistor is wired differently from every published reference. 1 Mbit/s should work, with less timing margin than an ideal UART link. Timing figures are from my own simulation, not a measurement.

Nothing in the repository was created or edited. The WebFetch tool cached the fetched PDFs and the XGO schematic in the session's tool-results folder; my crops and scripts are in the scratchpad.

## 1. Waveshare Bus Servo Adapter (A)

Source: the schematic PDF at https://files.waveshare.com/wiki/Bus-Servo-Adapter-(A)/Bus%20Servo%20Adapter%20(A)-Sch.pdf, read as an image. The wiki page itself returned 403; https://docs.waveshare.com/Bus_Servo_Adapter_A gives "9 ~ 12.6 V … actually 5 ~ 8.4 V can also be input".

- **Buffer supply:** 3.3 V, from an AMS1117-3.3 fed by the board's 5.28 V buck or by USB.
- **Bus idle level:** 3.3 V through 10k.
- **UART header H2:** 1 GND, 2 RXD, 3 TXD. TXD is the buffer input and RXD the buffer output, so Pi pin 8 to TX and pin 10 from RX is right. This also answers the open point in `bonnet_layout.md`.
- **Servo ports:** 1 DATA, 2 power, 3 GND.

| Function | Waveshare | This board | Result |
|---|---|---|---|
| Bus driver | U3 SN74LVC1G126DBV: OE=TXEN, A=TXD, Y=DATA, 3V3 | U1, same pins | same |
| Receiver | U4 SN74LVC1G125DBV: /OE=TXEN, A=DATA, Y=RXD | U2, same pins | same |
| Transistor | Q1 MMBT3906, emitter 3V3, collector TXEN | Q5 | same |
| Base resistor | R6 10k, TXD to base | R4 10k | same |
| Collector pull-down | R7 20k | R5 20k | same |
| Bus pull-up | R5 10k to 3V3 | R6 10k | same |
| RX pull-up | R8 10k | R7 10k | same |
| Fourth 10k | R4, 3V3 to **TXD** (a TX pull-up) | R3, 3V3 to the **base** (base-emitter) | **different** |
| TX pull-up | that R4, 10k | R16 100k (about 16.7k with the R3+R4 path) | weaker, harmless |
| Series resistor in the bus | none | R8 33 ohm | added |
| TVS on data | none | D2 SD05 | added |

The comment in `schematic.py`, "R3 base-emitter (Waveshare R4)", is a misreading. Feetech's reference circuit, XGO-Duck V1.1 and Waveshare's generic circuit (https://files.waveshare.com/upload/d/d3/Bus_servo_control_circuit.pdf) all have a TX pull-up and no base-emitter resistor. So "fit 0 ohm for Waveshare's exact circuit" is not true either.

Does it matter? Functionally it is benign:
- Base drive drops from 0.265 mA to 0.20 mA, still far into saturation.
- The driver enables about 15 ns later and releases the bus 150-250 ns sooner.
- Q5 only turns on once TX falls below about 2.1 V, instead of 2.7 V.

## 2. XGO-Duck and Feetech's own adapter

**XGO-Duck V1.1.** I parsed the Altium file (https://github.com/LuwuDynamics/xgoduck_hardware/blob/master/PCBA/ArduinoUnoQV1.1.SchDoc) into a netlist with my own script.
- Same circuit at 3.3 V: SN1 '126, SN2 '125, PNP Q2 (labelled BC807), 10k base resistor, 10k pull-ups on TX, RX and SIGNAL, 20k on TXEN.
- No base-emitter resistor, no series resistor, no TVS on the data line.
- Sockets are TE 292253-3 (LCSC C532003, the same part): pin 1 SIGNAL, 2 VCC, 3 GND. The silkscreen reads S V G.
- Each port has a 3 A polyfuse, 220 µF and an SMBJ9.0A. This board has none per port.
- The archived README (https://github.com/LuwuDynamics/xgoduck_hardware/blob/master/PCBA/archive/pre-V1.1/README.md) confirms the old design "reverses GND and SIGNAL".

**Feetech FE-URT-1.** No schematic found. The manual (https://evelta.com/content/datasheets/FE-URT-1-Manual.pdf) only says the level is switchable between 5 V and 3V3, direction is automatic, and it runs to 1 Mbps.

**Feetech's reference circuit.** It is printed in the HD-1910-C001 datasheet, page 7/7 (`robots/crab-hd1910-hang/vendor/feetech/hd1910/HD-1910-C001-datasheet-A0-20260907.pdf`) and identically in the STS3215 datasheet (https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf). It is the same topology, with the note that VCC is chosen to match the MCU's UART level.

## 3. Servo electrical interface (HD-1910-C001 datasheet A/0)

- **Logic level:** signal high 2-5 V, low 0-0.45 V. A 3.3 V drive is inside the range and no level shifter is called for.
- **What the servo drives back:** not published. The board tolerates up to 5.5 V on the bus.
- **Protocol:** half duplex, 8N1, 38400 bps to 1 Mbps, factory default 1 Mbps, ID 0-253, ships as ID 1.
- **Connector AMP2.0-3P:** 1 Signal, 2 Vcc, 3 GND.
- **Supply:** 4-8.4 V.
- **Current at 7.4 V:** stall 2 A, rated 0.9 A, idle 20 mA. Stall is 1.6 A at 6 V.
- **Protection:** over-current and over-voltage are off by factory default.
- **Trap:** the STS3215 sheet numbers its plug the other way round (1 GND, 2 Vcc, 3 Signal). Pin numbers do not carry between Feetech documents.

## 4. Snappy's documents against the board

**Today's wiring**
- UART: Pi pin 8 TXD to the adapter's TX, pin 10 RXD from its RX, ground on pin 14 (`ELECTRONICS.md`) or the bonnet's J3. Nothing else is on these pins.
- Baud: 1,000,000 (`bench/hd1910.py` line 35).
- Pi power: Hobbywing UBEC 3A into bonnet J1, then the 5 V rail to pins 2 and 4 through a 0.4 mm trace. Estimated 1.7 A maximum, about 4.84 V at the Pi.

**Pack and current**
- Pack: Hiwonder 2S 2200 mAh 10C, 8.4 V full, software cut-off 6.6 V, pack cut-off about 5.8 V. The over-current trip is unpublished; the listing gives a 20 A maximum.
- Walking current: about 2.2 A, or 2.6 A with the Pi at full load (`docs/bom.md`, from `analysis/heat_budget.py`). This comes from simulation, not a measurement.
- Peak current: no sourced figure. The bounds are 44 A (22 stalls) and about 20 A if every joint's simulated peak coincided. The switch is sized for 10 A.

**Contradictions and gaps**
- **Socket pin order:** no contradiction. I checked the footprint against TE's STEP model, Feetech's drawing and XGO's silkscreen; pin 1 is on the left looking into the opening with the board below. No real plug has been tried.
- **Pull-ups:** the bonnet has none on the UART and the board adds none on I2C. No conflict.
- **Harness landing:** J3 carries two 5 V, two GND, TX, RX, SDA and SCL. The bonnet plan has one 5 V and one GND pin, and no I2C header. The IMU covers the other 5 V holes and uses the SDA/SCL pads.
- **Bench path:** `servo_calibration.md` sets IDs and zeros through the adapter's USB side (jumper B). The board has no USB path.
- **Pi serial setup:** nothing in the documents. On a Pi 3 the pins 8/10 UART is the mini UART by default, Bluetooth holds the PL011, and the Linux console sits on the primary UART.
- **Two 5 V sources:** the documents say one source at a time. Q3 only isolates when the board is off.
- **Missing file:** `schematic.py` cites `spec.md` for values and sources; it does not exist in `parts/boards/servo-driver/`.

## 5. Raspberry Pi 3 A+ supply

- **Recommended supply:** 2.5 A; typical bare-board current 350 mA; under-voltage warning below 4.63 V (https://www.raspberrypi.com/documentation/computers/raspberry-pi.html).
- **Header power is official:** the product brief lists "5 V/2.5 A DC via micro USB connector" and "5 V DC via GPIO header" (https://datasheets.raspberrypi.com/rpi3/raspberry-pi-3-a-plus-product-brief.pdf).
- **HAT design guide** (https://github.com/raspberrypi/hats/blob/master/designguide.md): 5 V ±5 % on pins 2 and 4, the supply must deliver 2.5 A, never feed the 3.3 V pins, and add a blocking diode or equivalent if both supplies can be connected.
- **What is bypassed:** only the polyfuse F1 (MF-MSMF260/X). The SMBJ5.0A TVS stays on the rail. The 3 A+ has no input ideal diode (https://datasheets.raspberrypi.com/rpi3/raspberry-pi-3-a-plus-reduced-schematics.pdf).
- **The board:** a 5.10 V, 3 A buck meets this. Nothing protects the Pi if the buck's high-side switch fails short.

## 6. TXEN timing at 1 Mbit/s

Method: a charge-control simulation with a Fairchild 2N3906 SPICE model and onsemi and TI datasheet values (https://www.onsemi.com/pdf/datasheet/mmbt3906lt1-d.pdf, https://www.ti.com/lit/ds/symlink/sn74lvc1g126.pdf). The driver's OE thresholds are 0.8 V and 2.0 V.

| After a TX edge | This board | Reference (no base-emitter resistor) |
|---|---|---|
| TX falls: TXEN reaches 1.5 V | about 82 ns (58-95) | about 66 ns (48-76) |
| TX rises: TXEN below 2.0 V (release may start) | 0.43 µs (0.18-0.79) | 0.58 µs (0.23-1.14) |
| TX rises: TXEN below 0.8 V (release guaranteed) | 0.80 µs (0.38-1.36) | 0.97 µs (0.44-1.73) |

**What the bus does (1 nF, 33 ohm plus about 20 ohm of driver)**
- **Falling edge:** the bus stays high on the pull-up for about 80 ns, then U1 pulls it low. It is below 0.8 V about 160 ns after TX.
- **Rising edge:** U1 is still enabled and drives it high at once: 2 V in about 50 ns, 90 % in about 120 ns. U1 then lets go and the 10k only holds the level.
- **Net effect:** each low run is about 110 ns short, 11 % of a bit (about 9 % without R8). Tolerance to baud mismatch falls from roughly ±4.5 % to ±3 %.
- **No echo:** the Pi does not hear its own bytes. Expect a 100-200 ns glitch on RX at each transmitted falling edge; the UART's mid-bit check rejects it.

**Margins**
- Shortest hold (0.18 µs) against the 0.12 µs rise is thin. At 2 nF it is gone.
- Release is always inside or just past the 1 µs stop bit. That is safe unless a servo answers within a fraction of a microsecond; the reply delay is not published.
- TXEN falls at 100 ns/V or slower, against TI's 10 ns/V limit. All the references share this, and it is invisible on the bus because both states give the same level at that moment.

**What failure would look like**
- Release too late: reads and pings time out or fail checksum while writes still work.
- Hold too short or bus too capacitive: a 1 after a 0 rises on the 10k alone (10 µs), and servos ignore everything.
- Too much pulse distortion: sporadic no-answers that clear at 500 kbit/s.

## Ranked list

**Blocking:** none found.

**Should fix**
1. **R3.** Either move it to 3V3-TX and drop R16 for a true copy, or keep it and record the deviation. Correct the comment either way.
2. **R8 (33 ohm).** No reference has it. It costs edge time and, with 22 servos' unknown pull-ups, 0.25-0.4 V of the 0.45 V low-level allowance. Use about 10 ohm, or measure the low level and edges with all servos on.
3. **D2 (SD05).** Capacitance is unverified: JLCPCB lists 10 pF (https://jlcpcb.com/partdetail/C502527), DigiKey lists 300 pF for the same MDD part (https://www.digikey.de/en/products/detail/mdd/SD05/15648918). Confirm it, or fit a low-capacitance 5 V part.
4. **TXEN net.** Keep it short with no test point. A scope probe on it adds 0.2-0.3 µs of hold.
5. **Pi side.** Define where the 8-way harness lands, and document `dtoverlay=disable-bt`, console off, 1 Mbit/s.
6. **Two 5 V sources.** Add reverse blocking that works with the board on, or keep the one-source rule in the documents.
7. **Bench.** Keep the Waveshare adapter as the bench tool, or move the calibration steps to the Pi.
8. **`spec.md`.** Write it or remove the references.

**Notes**
- Beep one socket against a real Feetech cable before any servo is plugged in. A GND/SIGNAL swap is exactly XGO's early fault.
- There is no per-port fuse. A stalled 5-servo arm chain is 10 A through one socket; LCSC lists that contact at 4 A.
- U2 drives the Pi's RX from the board's own 3.3 V for the few milliseconds before the Pi's rail is up. A 330 ohm to 1k series resistor would be cheap insurance.
- J3 has no LCSC number.
- `audit_input.md` (12:54) is older than `schematic.py` (12:59). The bus section is unchanged; the edit added a 3D model.
- The Pi 3 A+ is rated 0-50 °C; the README's shell worst case is about 51 °C.

## Not found or not verified

- The Waveshare wiki page (403).
- Any FE-URT-1 schematic.
- The servo's output level, driver type, internal pull-up and reply delay.
- The HD-1910 datasheet is a third-party mirror, per its provenance file.
- MDD's own datasheets for the SD05 and the MMBT3906 (C364311).
- The Hiwonder listing (429), so its trip current stays unknown.
- The GPIO14 pull-down behind the "Q5 stays off before the UART is configured" reasoning is from memory.
- Any measured pack current.
- The power path, buck, layout and the 52 x 52 mm fit were not reviewed.
- The XGO netlist is my reconstruction from wire coordinates.

Evidence crops are in the review session's scratch folder (`review`, not kept) (`ws_bus-1.png` is the Waveshare circuit, `hd1910_circuit-8.png` is Feetech's). The simulation is the review session's scratch folder (`scripts/txen_sim.py`, not kept).
