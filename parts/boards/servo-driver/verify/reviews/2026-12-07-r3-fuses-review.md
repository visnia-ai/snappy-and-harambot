# Independent review of r3: the fuses on the top side (2026-12-07)

The sixth review of this board. The reviewer (a separate agent) had r3's board, its manufacturing files and the
scripts that make them, and read the makers' datasheets itself. It was asked to find what is wrong with the change
from r2: the six fuses moved to the top side in the 1206 case, the two headers on the fab's list, the new lamp and
transistor, the removed I2C socket. By its own account it measured the board with scripts of its own, did not run
the board's scripts and did not review the documents. Its report follows as received (two leading spaces of quoting
removed, the line about its scratch files replaced, nothing else), then what was done about each finding.

---

## Findings, most serious first

**1. Unfused-rail vias sit 0.25-0.35 mm from the data trunk and 3.3 V on the bottom layer, and no check measures it.**
- F2's VSW via at (106.30, 114.90) is 0.25 mm from the SERVO_DATA trunk (B.Cu, y = 115.7).
- F3's vias at (118.20, 114.85) and (119.30, 114.85) are 0.30 mm from the trunk, 0.35 mm from the data stub at x = 117.3, and 0.35 mm from the +3V3 trace (B.Cu, y = 113.9).
- F1's via at (101.20, 113.00) is 0.65 mm from the rear trunk (x = 100).
- All are DRC-legal (0.2 mm) and tented, but they are the smallest pack-to-bus gaps on an outer layer, on the side that gets hand-soldered.
- `layout.py` calls these vias "clear of the data trace underneath".
- Change: move F2's pair about 0.5 mm toward J5 (0.97 mm then remains to J5-2). Re-route the +3V3 trace or the trunk so F3's pair gets at least 0.6 mm.

**2. The new fuse's trip time is undocumented.**
- Maker's sheet (BHFUSE BSMD1206L, rev. 2025, pp. 1-3) for the -300-16V: 3.0 A hold, 6.0 A trip, 16 V, Imax 50 A, Pd 1.2 W, 4-22 mΩ, body max 3.5 x 2.0 x 1.3 mm.
- It gives one time point (8 A, 5 s max) and no time-current curve; the 1812 sheet has a curve.
- Any r2 trip times at 10-15 A therefore have no source for this part. Whether the smaller body trips sooner on stall peaks is not quantified.
- Hold derates to 2.54 / 2.25 / 2.16 / 1.74 / 1.22 A at 40 / 50 / 60 / 70 / 85 °C. Warning 4 (p. 7) calls hold a one-hour figure, not a long-term current.
- Change: time 6, 8, 10 and 12 A on one board before fitting robots. BSMD1206L-350-12V and -400-12V have the same 3.5 x 2.0 body (12 V).

**3. Imax: nothing is lost, but the comment is wrong and the margin is not shown.**
- BSMD1812-300-16V is 40 A (its sheet p. 2; LCSC's page agrees), not 100 A; 100 A belongs to the -8V and -12V parts. `schematic.py` (comment above `FUSE`) says 100 A.
- r3's part is 50 A, so this improved.
- The board path to a socket is only about 26 mΩ: copper from `pdn.json`, FETs 16.4 mΩ cold, fuse 4 mΩ.
- Staying under 50 A at 8.4 V needs at least 142 mΩ in pack, leads and fault. The pack's trip current is unpublished (`ELECTRONICS.md`), so "10-20 A" is not demonstrated.
- Otherwise against r2: 4-22 mΩ versus 10-50 mΩ, 1.2 W versus 1.4 W tripped, 8 A trip in 5 s versus 4 s, derating within 8 %.

**4. The checks are regression guards, not criteria.**
- `spacing.py` check 4 uses 1.2 / 0.4 / 1.5 mm against achieved 1.28 / 0.50 / 1.80 mm; r2's 2.5 mm rule is gone.
- Only 0.4 mm has a basis (the socket's own pin gap).
- It reads the top layer only, so it misses finding 1. Change: measure VSW and VSn against the data net on every layer.
- `pdn.py`'s constants match the sheet (4 / 22 mΩ, 2.25 / 2.16 A, 8 A / 5 s). It has no pass/fail on fuse copper, and its hardest single-socket case is 12 A, not 20 A.
- At 12 A it reports 14.8 A/mm at (109.0, 88.0), F6's 1.0 mm rail stub.

**5. A tripped fuse (125 °C surface, p. 3) has close neighbours.**
- Fuse bodies are 0.6 mm from the socket housings (F1-F5), 0.85 mm (F6 to J15), and 1.25 mm from J2's body.
- At F3, D2-2 is 0.81 mm and R8-2 is 1.17 mm away.
- F2-2 and F5-2 pads are 3.41 and 3.50 mm from the H2 and H1 centres, so 0.9-1.0 mm from a 5 mm screw head. A 6 mm washer would come within 0.4 mm of an exposed fused-+ pad: use no washers.

**6. Manufacturing risks.**
- JLCPCB lists both headers as "Wave Soldering" (Economic and Standard). Add an order remark that the 22 open holes (J10-J15, J1, J5) stay free of solder.
- FID3 at (102.7, 107.77) is 3.5 mm from the rear edge, and its mask opening 2.5 mm. JLCPCB's help asks 3.35 mm including the clearance area. FID2 is 3.0 mm from its edge (unchanged).
- J2 (-90), J3 (90) and D4 (180) carry KiCad's rotations uncorrected: check them in the preview.

**7. Minor.**
- All six VSn traces pass 0.5 mm from the data pin's exposed top pad (e.g. VS2 at y = 116.05 by J11-1).
- The "S6" label at (109.0, 91.0) stands beside J2, 7 mm from J15.
- J5-1 shares copper with F1, 1.7 mm away. The maker (p. 7) wants the iron at least 1.5 mm off, at most 350 °C for 3 s, and no hot air.
- The GND pour runs under every fuse, 0.5 mm from each pad.

## Checked and in order

- **Series connection:** each VSn net is exactly its fuse's pad 2 and its socket's pin 2, on top-layer tracks with no vias. The pin is isolated by 0.5 mm on In1, In2 and B.Cu. DRC, parity and the Gerber netlist are clean.
- **Copper:** VSn traces are 1.3-1.4 mm wide and 3.3-7.4 mm long (1.2-2.8 mΩ). The rail side is 1.0 mm by 1.4-2.1 mm plus two vias (F1, F2, F3, F6) or three (F4, F5), about 1 mΩ a barrel. My estimate is at most 40 K at 5.4 A (IPC-2221) and about 60 K mid-trace on VS6 at 20 A.
- **Footprint:** it equals the maker's land pattern (1.0 x 1.8 mm pads, 1.8 mm apart), with a 4.3 x 2.5 mm courtyard. Paste and mask openings are on all 12 pads.
- **Sides:** all 107 vias are tented, all 74 footprints are on top, and nothing on the bottom needs fitting.
- **BOM and placement:** 56 references in each, with positions and rotations agreeing with the board. J2 and J3 are at their pin-row middles, (104.40, 88.85) and (131.96, 100.00). The LCSC numbers are the right parts, Economic-capable.
- **Under housings and headers:** only masked traces (VSn, SW_A, +5V, RX).
- **Moved parts:** the bus path, D2's polarity and ground via, the lamp's feed and polarity, SW_A (at least 0.8 mm from F6's copper) and TP2 are sound. The two moved SERVO_DATA vias are otherwise sound, 0.68 mm at the closest from F3's rail copper on top.
- **MMBT3906 (hongjiacheng, rev. 2.0):** B1 / E2 / C3, 40 V, 0.2 A, hFE 100-300 at 10 mA, ts at most 225 ns. Q5 saturates at any hFE (Ib 0.26 mA, Ic 0.17 mA); R13 supplies the Q4/Q6 base current.
- **KT-0805G:** 513-528 nm, 175-430 mcd and 2.6-3.1 V at 5 mA, so plainly visible at 0.6-1.2 mA. Its pads match.

## Could not verify

- Trip times other than 8 A, and behaviour at the pack's short-circuit current (cell and protection-board data are unpublished).
- Q5's real TXEN delay, and the Q4/Q6 Vbe match (the sheet gives none at 0.45 mA).
- The TE housing outline: taken from the footprint, not TE's drawing.
- JLCPCB's stock, library rotations, whether the headers are hand-soldered, and where it puts tooling holes.
- What stands above the fuses in the robot.
- The generating scripts and checks were not run, and the documents were not reviewed.

(The reviewer's inspection scripts were in the session's scratch folder and are not kept.)

---

## What was done (the designer, the same day)

| # | Finding | Done |
|---|---|---|
| 1 | Rail vias 0.25-0.35 mm from the data trunk and the 3.3 V trace on the bottom layer | Real, and the most serious thing found in r3. The vias of F1, F2 and F3 moved (`layout.py`, `FUSE_VIAS`), the 3.3 V link and D2's ground via with them. A design rule: the data net 0.6 mm from the pack's pad, the copper between the FETs and the switched rail. `verify/spacing.py` check 5 measures it on the Gerbers on every layer (top 0.68, inner 0.68 and 0.57, bottom 0.64 mm; limit 0.5) and first has to find a rail via planted 0.25 mm from the trunk. The comment "clear of the data trace underneath" is gone |
| 2 | Trip time undocumented | Nothing to fix on the board: the documents say one figure is published, give the derating and the one-hour remark, and bring-up step 9b times 6, 8, 10 and 12 A. The 12 V parts of 3.5 and 4 A are named as the option if 3 A proves too low; not taken (12 V is under the TVS's 15.4 V clamp) |
| 3 | r2's fuse was 40 A, not 100 A | The designer's error. Checked at LCSC's listing of C883162 (40 A) and corrected in `schematic.py`, `spec.md` and `REPORT.md`. The limit "protected packs only" stays, now with the 0.14 Ω arithmetic and the words "not demonstrated" |
| 4 | Checks were regression guards | Check 5 (every layer) and check 6 (the switched rail 1.2 mm from hand-soldered ground pads, which then failed at 1.01 mm on an automatic via by the aux pad: `fanout()` now keeps such vias away, 1.24 mm) in `spacing.py`, each limit with its reason in the docstring and in `VERIFICATION.md`. `check_fuses` in `layout.py`: each fuse in series with its socket alone, on top-side copper of 1.3 mm or more without a via, rail stubs 1.4 mm (were 1.0) on two or more vias. `pdn.py`: an 18 A case, IPC-2221's rise of the fused trace with a limit of 60 K at the trip current, a non-zero exit on failure |
| 5 | A tripped fuse's neighbours | Measured in the model with the fuse at the maker's largest body (`robots/snappy-v1-board/analysis/fuse_neighbours.py`): housing 0.6 mm (F6 1.0 mm), screw head 1.3 mm, switch plug 2.1 mm, no printed part within 6.6 mm. TE's product page read: the housing is nylon 6/6 rated to 105 °C, under the fuse's 125 °C: stated as a limit, not fixed (no room to move the fuses away). "No washers" in the build guide |
| 6 | Manufacturing | The order remark and "look at J2, J3 and D4 first" are in `docs/build.md`. Fiducials left: JLCPCB adds its own |
| 7 | Minor | "Each" fuse trace at 0.5 mm in the documents; the soldering limits near F1 in the build guide; a fill keep-out between each fuse's pads, so no ground copper runs under a fuse; the "S6" label left where it is (no clear place nearer, and it stands in line with its fuse as the other five do) |

Not followed up: the TE housing's outline against TE's own drawing (it was checked against TE's STEP model for r1,
`VERIFICATION.md` check 13); Q5's real delay and the match of Q4 and Q6 (bring-up).
