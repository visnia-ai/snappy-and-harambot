"""The printer the checks hold printed parts to: one profile, the Bambu Lab P1S with its stock 0.4 mm nozzle and
Bambu PLA Basic, as Bambu Studio slices it by default.

Every number carries its source (checks/PRINTER_P1S.md has the links and the dates they were checked):
- maker:   Bambu Lab's P1S technical specification sheet, or the PLA Basic technical data sheet (TDS V3.0);
- studio:  Bambu Studio's own P1S profiles (resources/profiles/BBL in bambulab/BambuStudio on GitHub);
- wiki:    Bambu Lab wiki guidance;
- estimate: community reports or our own reasoning, to be replaced by a measurement on the user's printer.

A design that prints differently (another nozzle, a second AMS, a calibrated hole compensation) overrides the
profile in its checks_config.py:

    from checks.printer import P1S
    printer = P1S.with_nozzle(0.6)                       # the slicer's 0.6 mm defaults
    printer = dataclasses.replace(P1S, ams_units=2)      # any single value
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field


def _fits() -> dict:
    # As-printed diametral clearance, mm, printed hole minus the bought part (or the bought bore minus the printed
    # pin); negative is interference. Estimates from community tolerance tests on Bambu printers with PLA and
    # Bambu Studio's hole compensation at 0: a hole drawn line-on-line is a press, +0.1 pushes in by hand,
    # +0.2 slides, +0.4 runs free. With the 0.1 mm hole undersize below, those are the windows here.
    return {"press": (-0.10, 0.00),     # stays put without glue: bearings in a seat, magnets, dowels
            "snug": (0.00, 0.10),       # goes in by hand, no play: locating a part
            "slip": (0.10, 0.20),       # slides or turns by hand with little play
            "free": (0.30, 0.80)}       # runs free: moving parts, shafts that must not bind


@dataclass(frozen=True)
class PrinterProfile:
    name: str = "Bambu Lab P1S, 0.4 mm nozzle, Bambu PLA Basic"

    # build volume (maker: 256 x 256 x 256 mm; studio: printable height 250 mm by default, and the filament cutter's
    # stopper excludes an 18 x 28 mm corner at the front left while the AMS is in use)
    build_mm: tuple = (256.0, 256.0, 256.0)
    build_height_mm: float = 250.0
    cutter_corner_mm: tuple = (18.0, 28.0)

    # nozzle and layers (maker: 0.4 mm stock, 0.2 / 0.6 / 0.8 mm optional; studio: layer range per nozzle)
    nozzle_mm: float = 0.4
    layer_mm: float = 0.20               # studio: "0.20mm Standard" process
    layer_range_mm: tuple = (0.08, 0.28)  # studio: min_layer_height / max_layer_height for the 0.4 mm nozzle
    first_layer_mm: float = 0.20         # studio: initial_layer_print_height

    # lines and walls (studio: outer wall 0.42 mm, inner 0.45 mm, two wall loops, classic wall generator, thin-wall
    # detection off: a feature narrower than one line is dropped by the slicer)
    outer_line_mm: float = 0.42
    inner_line_mm: float = 0.45
    wall_loops: int = 2
    top_shell_mm: float = 1.0            # studio: 5 top layers of 0.2
    bottom_shell_mm: float = 0.6         # studio: 3 bottom layers of 0.2

    # overhangs and bridges
    overhang_deg: float = 45.0           # wiki: a surface less than 45 deg from the bed needs support (= normal
    #                                      within 45 deg of straight down); the TDS's 55 deg is the limit, not the
    #                                      clean-print rule, and studio's auto supports start at 30 deg from the bed
    overhang_max_deg: float = 55.0       # maker (PLA Basic TDS V3.0): max overhang angle, from vertical
    bridge_max_mm: float = 30.0          # maker (PLA Basic TDS V3.0): max bridging length
    support_warn_mm2: float = 100.0      # ours: more support than this is worth a look

    # holes and dimensional accuracy (no accuracy figure in the maker's spec)
    min_hole_mm: float = 1.0             # wiki: holes below 1 mm are hard to print to size
    hole_undersize_mm: float = 0.10      # wiki: a 6.0 mm hole prints 5.9 mm with hole compensation 0 (diameter)
    contour_error_mm: float = 0.0        # wiki: a 25 mm block measures 24.98-25.00 mm at the top (outer sizes)
    elephant_foot_mm: float = 0.15       # studio: elefant_foot_compensation on the first layer; wiki measures 0.10
    screw_play_mm: float = 0.10          # ours: as-printed play a screw needs in a printed clearance hole
    fits: dict = field(default_factory=_fits)

    # material (maker: PLA Basic TDS V3.0: density 1.24 g/cm3; it gives no shrinkage; studio applies none,
    # filament_shrink 100%). A design's mass model takes the density from here (times its own infill factors).
    density_g_cm3: float = 1.24
    shrink_est: float = 0.003            # estimate: PLA's linear shrinkage, about 0.2-0.5 %; already inside the
    #                                      measured undersize at 6 mm, so the checks do not apply it again

    # multi-colour (maker: an AMS holds 4 spools; up to 4 AMS on a P1S, 16 colours)
    ams_slots: int = 4
    ams_units: int = 1                   # the P1S AMS Combo; a design printed with more says so
    ams_max_units: int = 4

    @property
    def spacing_mm(self) -> float:
        """Centre distance between two touching lines, as the slicer lays them (rounded-rectangle bead model)."""
        return self.outer_line_mm - self.layer_mm * (1 - math.pi / 4)

    @property
    def min_feature_mm(self) -> float:
        """The narrowest feature the slicer prints at all: one line."""
        return self.outer_line_mm

    @property
    def min_wall_mm(self) -> float:
        """The thinnest wall printed as two full lines, one from each side: line width plus one line spacing."""
        return round(self.outer_line_mm + self.spacing_mm, 2)

    @property
    def build_volume_mm(self) -> tuple:
        """What a part may fill: the bed's footprint and the slicer's default printable height."""
        return (self.build_mm[0], self.build_mm[1], self.build_height_mm)

    @property
    def colours(self) -> int:
        return self.ams_slots * self.ams_units

    def with_nozzle(self, d: float) -> "PrinterProfile":
        """The same printer with one of Bambu's optional nozzles, at Bambu Studio's standard process for it."""
        line = {0.2: 0.22, 0.4: 0.42, 0.6: 0.62, 0.8: 0.82}       # studio: outer wall line width
        layer = {0.2: 0.10, 0.4: 0.20, 0.6: 0.30, 0.8: 0.40}      # studio: the "Standard" process's layer
        rng = {0.2: (0.04, 0.14), 0.4: (0.08, 0.28), 0.6: (0.12, 0.42), 0.8: (0.16, 0.56)}
        if d not in line:
            raise ValueError(f"the P1S takes 0.2, 0.4, 0.6 or 0.8 mm nozzles, not {d}")
        inner = 0.45 if d == 0.4 else line[d]
        return dataclasses.replace(self, name=self.name.replace(f"{self.nozzle_mm} mm", f"{d} mm"), nozzle_mm=d,
                                   layer_mm=layer[d], layer_range_mm=rng[d], outer_line_mm=line[d],
                                   inner_line_mm=inner, wall_loops=4 if d == 0.2 else 2,
                                   min_hole_mm=max(self.min_hole_mm, 2.5 * d))

    def as_printed(self, drawn: float, feature: str) -> float:
        """The diameter a drawn hole or pin comes out at."""
        return drawn - self.hole_undersize_mm if feature == "hole" else drawn + self.contour_error_mm


P1S = PrinterProfile()
