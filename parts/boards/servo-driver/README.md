# Servo driver board (r3, a proof of concept, 2026-12-07; checked further on 2026-12-08)

One 52.8 x 52 mm four-layer board for Snappy v1 that sits where its hand-wired hub sits and also replaces the
Waveshare bus adapter, the UBEC and the loose power switch: six servo sockets each behind its own 3 A resettable fuse, a reverse-safe soft-start power
switch, the half-duplex servo bus from the Pi's UART, and 5 V 3 A for the Pi. It is not built yet.

![Top](docs/board-top.png)

- **Start here:** `REPORT.md` (the result in two pages), then `docs/build.md` (ordering, assembly, bring-up).
- `spec.md`: what it does, every value and its reason, the limits.
- `VERIFICATION.md`: every check that was run and what came of it.
- In Snappy's body: `robots/snappy-v1-board` (its own CAD build, checks and Robot Studio model; Snappy v1 is
  unchanged).
- r1 (the morning of 2026-11-10) had no fuses; r2 (that afternoon) added them on the underside, soldered by hand; r3
  (2026-12-07) has them on the top side in a smaller case so the fab fits them, and the two plug headers too: by hand
  only the six sockets and the pack's leads remain, with an ordinary iron. An independent review of r3 found the
  fuses' rail vias too near the data trace on the solder side: fixed the same day (`VERIFICATION.md`, section 5).
  On 2026-12-08 four more checks before an order found eight parts turned wrongly in the placement file and no
  tooling holes for the fab's assembly line: both fixed (`verify/reviews/2026-12-08-pre-order-checks.md`).
  None was ordered.

## Rebuild (from the repository root; KiCad 10)

```
.venv/bin/python parts/boards/servo-driver/schematic.py      # schematic, ERC, netlist comparison
/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 \
    parts/boards/servo-driver/layout.py                      # board, DRC, STEP
.venv/bin/python parts/boards/servo-driver/fab.py            # fab/: Gerbers, drill, BOM, placement
.venv/bin/python parts/boards/servo-driver/verify/sim.py             # SPICE (KiCad's ngspice)
.venv/bin/python parts/boards/servo-driver/verify/gerber_netlist.py  # the netlist read back from the Gerbers
.venv/bin/python parts/boards/servo-driver/verify/pdn.py             # voltage drop of the servo current
.venv/bin/python parts/boards/servo-driver/verify/spacing.py         # spacings no rule states, on the Gerbers
.venv/bin/python parts/boards/servo-driver/verify/corners.py         # the simulations at the parts' tolerances (3 min)
KPY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
$KPY parts/boards/servo-driver/verify/assembly_rules.py              # JLCPCB's assembly rules: tooling holes, spacing
$KPY parts/boards/servo-driver/verify/jlc_footprints.py              # each fitted part against JLCPCB's own footprint
.venv/bin/python parts/boards/servo-driver/verify/jlc_footprints.py --pictures    # (reads easyeda.com once; then drawn)
.venv/bin/python parts/boards/servo-driver/verify/docs_check.py      # the documents' numbers against the data
```

`verify/rev_diff.py OLD.kicad_pcb NEW.kicad_pcb OUT.json` (KiCad's Python) says what changed between two boards.

`kicad/` is generated and not in git. The socket's 3D model is the one drawn in the repository in the frame of TE's
(`tools/drawn_parts.py`): `schematic.py` copies it from `robots/crab-hd1910-hang/vendor/drawn/` when it is there; without it the board builds, without the sockets'
bodies in the STEP. `fab/` is kept in git as the record of the files that were checked.

Older design: `~/Documents/robotics-archive/servo-hat-v1/` (a 65 x 56 mm Pi HAT for the removed crab-hd1910; it
passed KiCad's checks but was the wrong board for today's Snappy: `REPORT.md`).
