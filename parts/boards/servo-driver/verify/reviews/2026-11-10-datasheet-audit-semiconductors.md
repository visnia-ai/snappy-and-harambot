<!-- Independent review by a separate reviewer agent on 2026-11-10 (it saw the netlist and footprints, not the
designer's reasoning). Kept as received; what was done about each finding is in ../../VERIFICATION.md. -->

# Servo-driver board: active-parts audit against manufacturer datasheets

**Verdict:** every pin number, polarity and absolute-maximum rating checks out against the datasheets. There is one logic flaw I would fix before fabrication (the 5 V back-feed block latches on), and four should-fix items.

I read each datasheet page myself. Nothing in the repository was edited. WebFetch saved its PDF copies in the session's tool-results folder, outside the repository.

One input is stale: `audit_input.md` (12:54) lists U4 on `SOT-23`, but `schematic.py` and the PCB (13:04 and 13:11) now use `SOT-23-3`. That is the correct footprint for Torex's 1.6 mm body with 2.8 mm lead span. Regenerate the audit input.

## Ranked findings

### Blocking

**1. The Q3/Q4 back-feed block latches on once the board has been on.** This comes from circuit analysis, not a datasheet violation, and I did not simulate it.
- Q4's gate is VSW/2, so Q3 stays on while VSW is above about 2 × Vth (typical 3.2 V, range 2 to 5 V).
- If the Pi has USB power and the pack switch is turned off (or the pack is pulled with the switch closed), the path is: Pi 5 V, then Q3 (still on), then 5V_BUCK, then D3 and the buck's high-side FET, then VSW.
- That holds VSW at about 4.6 to 4.9 V, so EN5 is 2.3 to 2.45 V. That is above the 2N7002's threshold (1.0 / 1.6 / 2.5 V) for nearly every part, so Q4 and Q3 never turn off.
- The USB supply then feeds 22 servos. At 0.5 A, D3 dissipates about 0.2 W, which at 400 °C/W puts it near 130 °C at 45 °C ambient (limit 125 °C).
- TI warns that current from output to input through the regulator "can become uncontrolled".
- Only the cold case works as intended (board off first, then USB).
- A bare FET threshold cannot tell 5 V from a 6 V pack. A robust fix is an ideal-diode arrangement around Q3 (matched PNP pair plus the P-FET, as in the Pi HAT back-powering guidance) or a reverse-blocking load-switch IC.

### Should fix

**2. Switch-off under load puts Q2 in linear mode for tens of milliseconds.**
- With the switch open, the gate discharges only through R1: 220k × 1 µF = 0.22 s, so about 0.24 s to reach the plateau.
- Then C1 limits the VSW fall to (about 2.2 V / 220k) / 100 nF, roughly 0.1 V/ms. For any load above about 0.1 A, Q2 carries the load while its Vds grows.
- The topology fixes R1·C2 at about 47 × R2·C1, so rescaling values does not help.

| Load at switch-off | Q2 dissipation | Rating for that pulse (25 °C start) | Result |
|---|---|---|---|
| Idle, about 1.2 A | up to 6 W for about 50 ms | about 22 W | fine |
| Walking, about 3.3 A | ramp to about 10 W, about 0.35 J over 55 ms | about 22 W | about 2.5× margin |
| Stalled servos, 10 to 13 A | 15 to 18 W average, about 30 W peak, about 43 ms | about 25 W; 6 to 10 W if the junction is already 100 to 120 °C | exceeds 150 °C |

The stalled case is the emergency-stop case. Measure it on the bench, or add an active gate turn-off.

**3. D2 (SD05) is 300 pF maximum on the data line.**
- U1 drives through 33 Ω, so its edges are fine (about 20 ns).
- It is acceptable for the servo's reply only if the servo drives push-pull. With open-drain servos and the 10k pull-up, the rise time would be several microseconds, which fails at 1 Mbit/s.
- I could not verify the HD-1910's output stage. A 5 V ESD diode of 30 pF or less in the same SOD-323 footprint removes the question.

**4. Buck output capacitance is one capacitor short of TI's table.** TI lists 4 × 22 µF for 5 V at 400 kHz; the board has 3 × 22 µF 25 V. TI's own formula gives about 38 µF effective at this duty cycle, so it probably works, but the internal compensation was designed around the table values. Fit a fourth, or do a load-step test.

**5. C14 should be 220 nF.** TI says a 220 nF capacitor "must be used at the input"; C14 is 100 nF.

### Notes

6. **L1 saturation current:** the "6.3 A" is the typical figure. The guaranteed figure is 5.04 A (30 % inductance drop). That is still acceptable: TI requires at least the 4.1 A low-side limit and ideally the 5.05 A high-side limit.
7. **Dropout at a 6.0 V pack:** margin at 3 A is about 0.2 V worst case, measured at VSW. During a 10 A servo peak on an empty pack the 5 V rail will dip. At the Pi's realistic 1 A the minimum input is about 5.4 V.
8. **5 V tolerance stack:** 4.94 to 5.26 V worst case, against the Pi's 5.25 V limit. Acceptable.
9. **Slow TXEN fall:** 20k × about 20 pF gives roughly 200 ns/V against TI's 10 ns/V recommendation for LVC inputs. It is harmless here because the bus and RX are both high during that edge.
10. **U2 drives RX into the Pi before the Pi's 3.3 V rail is up.** A 220 Ω to 1 kΩ series resistor in RX is cheap insurance.
11. **A SERVO_DATA to VSW short** (adjacent connector pins) destroys D2, which breaks down at 6 V. There is no fuse or current limit anywhere on the board.
12. **LED brightness:** 2.0 to 2.5 mA gives roughly 90 to 190 mcd, which is very bright. Use 4.7k to 10k if wanted.
13. **LED terminal numbering:** KENTO calls the anode terminal 1, the opposite of KiCad's pad 1 = cathode. Check the rotation in the assembler's placement preview.
14. **Incoming inspection:** the 400 kHz buck is marked "33630A".

## Per-part results

### Q1, Q2, Q3: AOS AO4447A
Datasheet: https://www.aosmd.com/pdfs/datasheet/AO4447A.pdf (Rev 5.1, January 2024)

- **Pins:** 1–3 source, 4 gate, 5–8 drain. Identical to KiCad's `FDS9435A` symbol. OK.
- **Body diode:** conducts drain to source. Q1 (drain on the pack) blocks a reversed pack, Q2 blocks pack to VSW when off, Q3 blocks Pi to buck when off. OK.
- **Reversed pack:** stays off. The gate ends about 0.3 V positive of the source, and C2 limits the plug-in kick to about 20 mV.
- **Hot-plug with the switch open:** gate kick is −0.71 V against a −1.2 V minimum threshold. OK.

| Quantity | In this design | Rating | Margin |
|---|---|---|---|
| Vds | 8.4 V (15.4 V at D1's clamp) | −30 V | 3.6× (1.9×) |
| Vgs, Q1/Q2 | −4.94 V at 6.0 V, −6.92 V at 8.4 V, −12.7 V at clamp | ±20 V | 2.9× (1.6×) |
| Vgs, Q3 | −5.1 V | ±20 V | 3.9× |
| Gate threshold | — | −1.2 / −1.7 / −2.2 V | drive is at least 2.2× the maximum |
| Rds(on) at −4.5 V | Q1+Q2: at most 16.4 mΩ cold, about 20 mΩ hot; 0.2 V at 10 A | 6.3 typ / 8.2 max mΩ | drive exceeds 4.5 V |
| Current | 2.5 A average plus up to 2.8 A buck input; 12.8 A peak | −18.5 A (10 s basis, 25 °C); −14.5 A at 70 °C; −74 A pulsed | steady-state limit at 45 °C is about 10.7 A by my calculation; peaks of seconds are fine |
| Soft-start SOA (Q2) | about 1.27 V/ms, about 1.1 A, 9 W peak, about 7 ms, about 30 mJ | about 60–70 W for 10 ms (read from Fig. 10) | at least 5× |
| Body diode current | milliseconds only | −4 A continuous | fine |

Gate leakage is specified only as ±10 µA at ±16 V. Even 10 µA would shift Vgs by 0.4 V, which is harmless.

### U3: TI LMR33630ADDAR
Datasheet: https://www.ti.com/lit/ds/symlink/lmr33630.pdf (SNVSAN3F, November 2020)

- **Pins:** 1 PGND, 2 VIN, 3 EN, 4 PG, 5 FB, 6 VCC, 7 BOOT, 8 SW, pad AGND. All match the board. OK.
- **Variant:** "A" is 400 kHz (340 to 460 kHz); B is 1.4 MHz, C is 2.1 MHz. LCSC C841384 is the ADDAR. OK.
- **PG:** may be left open. OK.
- **EN:** may connect to VIN and must not float; limit is VIN + 0.3 V. 100k to VSW is OK.
- **Thermal pad:** must be soldered to ground. The footprint matches TI's DDA0008J land pattern. OK.
- **Feedback:** reference 0.985 / 1.000 / 1.015 V; 82k/20k gives 5.10 V. TI recommends 100k for the top resistor with a 1 MΩ maximum, so 82k is fine.
- **BOOT 100 nF, VCC 1 µF, input 2 × 10 µF 50 V:** as required. OK.
- **Inductor:** TI's table says 8 µH for 12 V input. TI's equation for 8.4 V input gives 5.6 µH, and the minimum is 3.6 µH. 6.8 µH gives 0.74 A ripple at 8.4 V and a 3.4 A peak. OK.
- **D3 Schottky from output to input:** TI recommends exactly this. D1 is an avalanche TVS, not the snap-back type TI warns against.

| Quantity | In this design | Rating | Margin |
|---|---|---|---|
| VIN | 8.4 V (15.4 V at clamp) | 38 V absolute, 3.8 to 36 V operating | large |
| Output current | 3 A | 3 A; (2.9 + 3.85)/2 = 3.4 A minimum available | at the rating |
| Dropout at 3 A | — | about 0.5 V typical with this inductor, about 0.7 V worst case hot | needs VSW of about 5.6 V typical, 5.8 V worst |
| Junction temperature | about 1.2 W at 6 V in, 3 A | 125 °C | about 100 °C at 45 °C ambient, by my estimate |

### U1: SN74LVC1G126DBVR, U2: SN74LVC1G125DBVR
Datasheets: https://www.ti.com/lit/ds/symlink/sn74lvc1g126.pdf (SCES224S) and https://www.ti.com/lit/ds/symlink/sn74lvc1g125.pdf (SCES223U)

- **Pins (both):** 1 OE, 2 A, 3 GND, 4 Y, 5 VCC. Board matches. OK.
- **Enable polarity:** '126 is active high, '125 is active low. With TXEN high during a 0 bit, U1 drives and U2 is off, so there is no echo. OK.
- **5 V tolerance:** inputs 5.5 V recommended, 6.5 V absolute, at any supply. Outputs when disabled or unpowered tolerate 6.5 V, with ±10 µA leakage at 5.5 V. OK.
- **Not 5 V tolerant while driving high:** the limit is VCC + 0.5 V. This matters only if the servos pull the line strongly to 5 V, which I could not verify.
- **Drive at 3 V supply:** 2.4 V at −16 mA, 2.3 V at −24 mA, 0.4 V at 16 mA, 0.55 V at 24 mA; ±50 mA absolute. Bus contention through 33 Ω could briefly reach 60 to 100 mA; that happens only in a collision.

### U4: Torex XC6206P332MR-G
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/221c990eb3a74b8a8233f22168ce0d59.pdf?productCode=C5446 (ETR0305_004b; Torex's own site returned 403)

- **Pins:** SOT-23 is 1 VSS, 2 VOUT, 3 VIN (the SOT-89 differs). Board has 1 GND, 2 +3V3, 3 +5V. OK.
- **Capacitors:** 1 µF ceramic in and out, as fitted. OK.

| Quantity | In this design | Rating | Margin |
|---|---|---|---|
| Input voltage | 5.1 V (5.26 V worst case) | 6.0 V operating, 7.0 V absolute | 0.74 V |
| Output current | under 60 mA with an IMU | 200 mA | more than 3× |
| Dissipation | about 0.1 W at 60 mA | 250 mW at 25 °C | about 2× at 45 °C, by my estimate |

### Q4: 2N7002 (C8545, JSCJ/Changjiang)
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/a141b8bd86b14475955ac8c4d3eea0a8.pdf?productCode=C8545

- **Pins:** 1 gate, 2 source, 3 drain. OK.
- **Threshold:** 1.0 / 1.6 / 2.5 V at 250 µA. The drive is 3.0 to 4.2 V and Q4 only sinks 51 µA, so it turns on fully even at the 2.5 V maximum. OK.
- **Vgs:** 7.7 V at the clamp against ±20 V. OK.
- See finding 1: this threshold is also why the back-feed block latches.

### Q5: MMBT3906 (C364311, MDD)
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/3532a18a778eb510c05dde5264421cbd.pdf?productCode=C364311

- **Pins:** 1 base, 2 emitter, 3 collector. OK.
- **Stress:** 3.3 V and 0.2 mA against 40 V and 200 mA.
- **Timing:** I estimate U1 keeps driving for 0.4 to 0.8 µs after each rising edge, well before a servo replies.

### D1: SMBJ9.0A (C173542, MDD)
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/2fdb55289569ebfc0bc21eab3853afe6.pdf?productCode=C173542

- **Polarity:** unidirectional, cathode band. KiCad `D_SMB` pad 1 is the cathode and pad 1 is on VSW, confirmed in the PCB file. OK.

| Quantity | Value | Compared with |
|---|---|---|
| Standoff | 9.0 V (10 µA leakage) | 8.4 V pack: 0.6 V margin |
| Breakdown | 10.0 to 11.1 V at 1 mA | — |
| Clamp | 15.4 V at 39 A | bulk capacitors 16 V (4 % margin), FETs 30 V, buck 38 V, D3 40 V, Q4 gate 7.7 V of 20 V |

It will not protect the servos below about 10 to 12 V. I did not check the servo's maximum supply voltage.

### D2: SD05 (C502527, MDD)
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/cbdb7ef28ae9390e671e54a8b92b1fa0.pdf?productCode=C502527

- **Polarity:** unidirectional, pin 1 cathode. Pad 1 is on SERVO_DATA. OK.
- **Ratings:** standoff 5 V, breakdown at least 6 V, clamp 9.8 V at 1 A and 18 V at 17 A, leakage at most 10 µA (0.1 V across the 10k pull-up), capacitance at most 300 pF.
- R8 sits between D2 and the buffers, which is the right arrangement.
- See findings 3 and 11.

### D3: B5819WS (C64886, MDD)
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/eaf5c2f6bac84f09aa7fa91daf61fc91.pdf?productCode=C64886

- **Polarity:** pad 1 cathode on VSW, pad 2 anode on 5V_BUCK. OK.
- **Ratings:** 40 V (sees 3.3 V, or 10.3 V at the clamp), 1 A average, 25 A surge, at most 0.6 V at 1 A, 250 mW.
- See finding 1 for sustained conduction.

### D4: KENTO KT-0603G (C12624)
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/69e84a3abd84e5ab5856c47a2d0334ce.pdf?productCode=C12624

- **Polarity:** KiCad pad 1 is the cathode and is on GND; the anode is fed from +5V through 1k. OK.
- **Ratings:** forward voltage 2.6 to 3.1 V at 5 mA, 30 mA maximum.

### L1: cjiang FXL0650-6R8-M (C475530)
Datasheet: https://datasheet.lcsc.com/datasheet/pdf/40dfb6cb4606b2ccaa4e89438a42f563.pdf?productCode=C475530 (page 16, notes on page 27)

- 6.8 µH ±20 %, 41 mΩ maximum.
- Saturation current 5.04 A rated, 6.3 A typical.
- Heating current 4.0 A for a 20 °C rise, 5.8 A for 40 °C.

## Not verified from a primary source

- The HD-1910 servo: data-line output stage, pull-ups and level (3.3 V or 5 V), input capacitance, and maximum supply voltage.
- DC-bias derating of the Samsung CL32A226KAJNNNE output capacitors. LCSC confirms C52306 is this part; my effective-capacitance figures are estimates.
- AO4447A gate leakage at 5 to 7 V; the datasheet gives only the 16 V limit.
- AO4447A linear-mode robustness: the SOA curve is calculated by AOS from thermal impedance, not measured.
- The Raspberry Pi side: USB input path, tolerance of GPIO current injection, and boot-time pull on TXD.
- That the bus circuit matches Waveshare's.
- The 1 % tolerance of R11 and R12.
- Assembly rotation of D1 to D4 in the placement file.
- LCSC's hosted copies of the AOS and TI datasheets; I read the manufacturers' own.
- Finding 1 and finding 2 are my hand analysis, not simulated or measured.
- Reading from the forward curve of B5819WS marked "for reference only".
