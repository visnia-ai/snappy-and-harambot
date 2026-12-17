# The printer: Bambu Lab P1S

The design checks hold every printed part to one printer: the user's **Bambu Lab P1S** with its stock
**0.4 mm nozzle**, printing **Bambu PLA Basic** with Bambu Studio's default "0.20mm Standard" process. The numbers
live in one place, [`checks/printer.py`](printer.py) (`P1S`, a frozen `PrinterProfile`); the checks take it as an
argument, and `DesignInputs.printer` carries it from a design's `checks_config.py`. A design that prints
differently overrides it there:

```python
from checks.printer import P1S
import dataclasses

printer = P1S.with_nozzle(0.6)                       # Bambu Studio's line width and layers for the 0.6 mm nozzle
printer = dataclasses.replace(P1S, ams_units=2)      # a second AMS
printer = dataclasses.replace(P1S, hole_undersize_mm=0.05)   # once measured on this printer
```

Every number is labelled by where it comes from:

- **maker**: Bambu Lab's P1S technical specification sheet, or its PLA Basic technical data sheet (TDS V3.0);
- **studio**: Bambu Studio's own P1S profiles, which is what the printer actually slices with;
- **wiki**: Bambu Lab wiki guidance;
- **estimate**: community reports or our own reasoning. Replace these with measurements from this printer
  (a hole/pin tolerance test and an elephant-foot block) when they exist.

All sources were checked on **2026-10-15**.

## Limits

| Limit | Value | Label | Source | Used by |
|---|---|---|---|---|
| Build volume | 256 x 256 x 256 mm | maker | [M] | printability: part must fit |
| Printable height in the slicer | 250 mm (the last 6 mm only after the wiki's hardware change) | maker, studio | [M], [W1] | printability: part must fit |
| Corner taken by the filament cutter's stopper | 18 x 28 mm, front left, while the AMS is used | wiki, studio (`bed_exclude_area`) | [W1], [S1] | printability: warning when a footprint cannot sit beside it |
| Nozzle | 0.4 mm stainless steel; 0.2, 0.6, 0.8 mm optional | maker | [M] | `with_nozzle()` |
| Layer height, 0.4 mm nozzle | 0.08-0.28 mm (default 0.20, first layer 0.20) | studio | [S1], [S3] | profile; Z sizes come in steps of a layer |
| Layer height, other nozzles | 0.2: 0.04-0.14; 0.6: 0.12-0.42; 0.8: 0.16-0.56 mm | studio | [S2] | `with_nozzle()` |
| Line width, 0.4 mm nozzle | outer wall 0.42, inner wall 0.45 mm; 2 wall loops; classic wall generator; thin-wall detection off | studio | [S3] | minimum wall |
| Line width, other nozzles | 0.22 / 0.62 / 0.82 mm (0.2 / 0.6 / 0.8 nozzle) | studio | [S4] | `with_nozzle()` |
| Thinnest wall | **0.80 mm**: two lines (0.42 + 0.38 spacing at 0.2 mm layers) | derived from studio | [S3] | geometry (thin walls), printability (thinnest wall) |
| Narrowest feature printed at all | 0.42 mm: one line; narrower is dropped (thin-wall detection off) | derived from studio | [S3] | covered by the 0.80 mm wall limit |
| Top / bottom shells | 1.0 mm (5 x 0.2) / 0.6 mm (3 x 0.2) | studio | [S3] | profile only |
| Overhang that needs support | surface less than **45 deg** from the bed | wiki | [W4] | printability: support area |
| Max overhang, PLA Basic | 55 deg (from vertical) | maker | [T] | profile only (45 deg is the clean-print rule) |
| Slicer's auto-support threshold | 30 deg from the bed | studio (`support_threshold_angle`) | [S3] | profile note only |
| Max bridge, PLA Basic | **30 mm** | maker | [T] | printability: bridge warning |
| Smallest hole | **1.0 mm** (0.4 nozzle); 2.5 x nozzle for bigger nozzles | wiki; the scaling is an estimate | [W2] | printability: hole failure |
| XY accuracy, holes | prints **0.10 mm small** on the diameter (a 6.0 mm hole measured 5.9 mm, hole compensation 0); worse below about 2 mm | wiki (Bambu's own example); community reports about 0.1 mm on the P1S | [W2], [C1] | fasteners (printed clearance holes), fits |
| XY accuracy, outer sizes | about true: a 25 mm block measured 24.98-25.00 mm away from the first layer | wiki (Bambu's own example) | [W3] | fits (printed pins) |
| Z accuracy | in steps of one layer (0.20 mm); no maker figure | studio | [S3] | profile only |
| Maker's accuracy figure | **none published** for XY or Z | maker | [M] | - |
| Elephant's foot | slicer shrinks the first layer by 0.15 mm by default; Bambu's measured example is 0.10 mm; varies with the build plate | studio, wiki | [S3], [W3] | profile only: the slicer corrects it; measure for first-layer fits |
| PLA Basic shrinkage | not published; Bambu Studio applies none (`filament_shrink` 100 %); PLA about 0.2-0.5 % linear | maker (absent), studio, estimate | [T], [S5] | profile only: already inside the measured hole undersize |
| AMS | 4 spools per AMS; up to 4 AMS on a P1S (16 colours); this profile assumes one (P1S AMS Combo) | maker | [M] | printability: colours per print group |
| PLA Basic material | density 1.24 g/cm3; HDT 57 C at 0.45 MPa, 54 C at 1.8 MPa; Tg 60 C; tensile 35 +- 4 MPa (XY), 31 +- 3 MPa (Z); Young's modulus 2.58 GPa (XY), 2.06 GPa (Z); bending modulus 2.75 GPa (XY) | maker | [T] | AGENTS.md assumptions; FEM |

## Fits

The checks judge every fit at the size it **prints**, not the size it is drawn: a hole comes out
`hole_undersize_mm` (0.10 mm) small, a pin about true. The diametral clearance after printing (negative is
interference) must fall in the window for the kind of fit wanted. The windows are **estimates** from community
tolerance tests of Bambu printers in PLA with hole compensation at 0 ([C1], [C2], [C3]): drawn line-on-line is a
press, +0.1 mm pushes in by hand, +0.2 mm slides, +0.4 mm runs free.

| Fit | As printed, mm | Drawn (hole on a bought part), mm | Use |
|---|---|---|---|
| press | -0.10 to 0.00 | +0.00 to +0.10 | bearings in a seat, magnets, dowels |
| snug | 0.00 to +0.10 | +0.10 to +0.20 | locating a part, goes in by hand without play |
| slip | +0.10 to +0.20 | +0.20 to +0.30 | slides or turns by hand |
| free | +0.30 to +0.80 | +0.40 to +0.90 | moving parts, shafts that must not bind |
| screw clearance hole in a printed part | at least the screw + 0.10 | at least the ISO 273 close fit for M2 and M3 (2.2, 3.2) | fasteners check |
| heat-set insert hole | the insert maker's hole, +-0.15 | (unchanged; Ruthex and CNC Kitchen size their holes for printed parts) | fasteners check |

Declare fits in a design's `checks_config.py` as `checks.fits.Fit` records (`DesignInputs.fits`); the fits check
finds the printed hole or pin on the fit's axis and holds it to the window.

**The Crab XL330's joints** (`robots/crab-xl330/docs/joints.md`, removed 2026-11-04, in git history with that design), worked out
with this profile from the CAD's constants (`SEAT_R`, the boss radius), not yet declared as fits in that design:

- Bearing seat in the holder's collar: drawn 22.10 mm for the SMR2216's 22.00 mm outer race, prints about
  22.00 mm: 0.00 mm, the loosest end of a press. It passes, with no margin; drawn 22.05 mm would sit mid-window.
- Driven part's boss in the 16.00 mm bore: drawn 15.90 mm, prints about 15.90 mm: +0.10 mm, the edge of slip and
  snug. It passes as either.
- Horn in the bore: 16 mm on 16 mm, metal to metal, line-on-line. The printer does not enter into it; the
  docs' advice stands: try the first one by hand.

## What the checks do with it

- **geometry** (check 3): a wall thinner than `min_wall_mm` (0.80 mm) fails.
- **printability** (check 5): the thinnest wall again; support area at `overhang_deg`; each part's size in its
  print orientation against the build volume (fail), and against the cutter's corner (warning); every flat ceiling
  as a bridge, its span against `bridge_max_mm` (warning; a ledge held on one side counts twice its reach); every
  hole against `min_hole_mm` (fail); the colours of each multi-colour print group against the AMS slots (fail).
- **fasteners** (check 6): a clearance hole in a printed part is judged at its printed size and must leave the screw
  `screw_play_mm` (fail).
- **fits** (new): declared fits against the windows above (fail).

## Sources (checked 2026-10-15)

- [M] Bambu Lab P1S Technical Specifications (PDF), linked from the EU store's P1S page:
  https://store.bblcdn.eu/s8/default/9b83903e9e4d42f3ab06cd437508bf80/bambu-lab-P1S-tech-specs.pdf, and the store's
  spec table and footnotes (250 mm default height, cutter stopper, up to 16 colours with 4 AMS):
  https://eu.store.bambulab.com/en/products/p1s
- [T] Bambu Filament Technical Data Sheet V3.0, PLA Basic (PDF):
  https://store.bblcdn.com/s1/default/58b85d0f3db94878854a28fdb8a0006e/Bambu_PLA_Basic_Technical_Data_Sheet.pdf
- [W1] Bambu Lab wiki, Print volume limitations: https://wiki.bambulab.com/en/knowledge-sharing/print-volume-limitations
- [W2] Bambu Lab wiki, XY Hole / Contour compensation: https://wiki.bambulab.com/en/software/bambu-studio/xy-hole-contour-compensation
- [W3] Bambu Lab wiki, Elephant foot compensation: https://wiki.bambulab.com/en/software/bambu-studio/parameter/elephant-foot
- [W4] Bambu Lab wiki, How to Print Overhangs: https://wiki.bambulab.com/en/filament-acc/filament/print-quality/overhang
- Bambu Studio profiles, https://github.com/bambulab/BambuStudio/tree/master/resources/profiles/BBL (master branch):
  - [S1] `machine/Bambu Lab P1S 0.4 nozzle.json` (`bed_exclude_area` 18 x 28), `machine/fdm_bbl_3dp_001_common.json`
    (`printable_area` 256 x 256), `machine/fdm_machine_common.json` (layers 0.08-0.28)
  - [S2] `machine/Bambu Lab P1S 0.2 / 0.6 / 0.8 nozzle.json` (layer ranges)
  - [S3] `process/fdm_process_common.json` (line widths 0.42 / 0.45, `wall_loops` 2, `support_threshold_angle` 30,
    `detect_thin_wall` 0, `xy_hole_compensation` 0, first layer 0.2) and `process/fdm_process_single_0.20.json`
    (`elefant_foot_compensation` 0.15, 5 top layers)
  - [S4] `process/fdm_process_single_0.10_nozzle_0.2.json`, `..._0.30_nozzle_0.6.json`, `..._0.40_nozzle_0.8.json`
  - [S5] `filament/fdm_filament_common.json` (`filament_shrink` 100 %)
- [C1] Bambu forum, "Undersized holes on H2D compared to P1S": an 8.0 mm hole on a P1S took a dowel only as a very
  tight press, 8.1 mm fit snugly: https://forum.bambulab.com/t/undersized-holes-on-h2d-compared-to-p1s/206484
- [C2] Bambu forum, "Dimensional Accuracy Issues with Bambu Lab P1S": owners' reports from about +-0.02 mm to 0.26 mm
  off: https://forum.bambulab.com/t/dimensional-accuracy-issues-with-bambu-lab-p1s-any-tips/162244
- [C3] Sovol, "FDM 3D Printing Tolerances & Clearances": PLA sliding fit 0.15-0.25 mm per side on generic printers,
  looser than Bambu's: https://www.sovol3d.com/blogs/news/fdm-3d-printing-tolerances-clearances-how-to-design-parts-that-fit

## To measure on this printer

The estimates above should give way to measurements, and the profile is where they go:

1. A hole-and-pin tolerance test in PLA Basic at the default process: `hole_undersize_mm`, `contour_error_mm` and
   the `fits` windows. Bambu's own procedure is in [W2].
2. Bambu's elephant-foot block on the plate used for the robot: `elephant_foot_mm` ([W3]).
3. A 0.8 mm and a 1.0 mm hole, and a 30 mm bridge, to confirm `min_hole_mm` and `bridge_max_mm`.
