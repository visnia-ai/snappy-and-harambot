"""Fits between printed and bought round parts: a bearing pressed into a printed seat, a printed boss in a
bearing's bore, a magnet in its pocket, a shaft that must turn free.

A design lists each fit: the printed part, whether its side is a hole or a pin, a point on the axis and the axis
(in the link's frame), the bought part's diameter, and the kind of fit wanted. The check finds the printed
part's cylindrical face on that axis nearest the bought diameter, works out the size it prints at on the
printer (checks/printer.py: the P1S prints holes about 0.1 mm small, outer sizes about true), and holds the
resulting diametral clearance (negative: interference) to the printer's window for that kind of fit:
press, snug, slip or free.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import Finding, Result, cylinders
from .printer import P1S, PrinterProfile

AXIS_TOL, ANGLE_TOL = 0.1, 1.0           # mm, deg: how far off the fit's axis a face may be and still be its face
SEARCH = 1.0                             # mm: the printed face's diameter lies within this of the bought part's


@dataclass
class Fit:
    name: str
    part: str                            # the printed part, "link/part"
    feature: str                         # hole (the printed part's hole takes the bought part) | pin (it goes in a bore)
    mate: float                          # the bought part's diameter at the fit, mm (a bearing's OD or bore)
    point: tuple                         # on the fit's axis, in the link's frame
    axis: tuple
    kind: str = "press"                  # press | snug | slip | free (PrinterProfile.fits)
    link: str = ""
    note: str = ""


def _faces(solid, f: Fit) -> list:
    p0 = np.asarray(f.point, float)
    ax = np.asarray(f.axis, float) / np.linalg.norm(f.axis)
    out = []
    for c in cylinders(solid):
        if c.hole != (f.feature == "hole") or abs(abs(float(c.axis @ ax)) - 1) > 1 - np.cos(np.radians(ANGLE_TOL)):
            continue
        off = c.point - p0
        if np.linalg.norm(off - (off @ ax) * ax) > AXIS_TOL or abs(2 * c.radius - f.mate) > SEARCH:
            continue
        out.append(c)
    return out


def check_one(solid, f: Fit, printer: PrinterProfile = P1S) -> list[Finding]:
    def finding(msg, value=None):                       # at the fit's point, in its link's frame
        return Finding("fits", f.name, msg, value=value, link=f.link or None, point=f.point)

    if f.kind not in printer.fits:
        return [finding(f"no such kind of fit: {f.kind} (have {', '.join(printer.fits)})")]
    if f.feature not in ("hole", "pin"):
        return [finding(f"feature must be hole or pin, not {f.feature}")]
    faces = _faces(solid, f)
    if not faces:
        return [finding(f"no {f.feature} of about {f.mate:.2f} mm in {f.part} on the fit's axis")]
    drawn = 2 * min(faces, key=lambda c: abs(2 * c.radius - f.mate)).radius
    printed = printer.as_printed(drawn, f.feature)
    clear = printed - f.mate if f.feature == "hole" else f.mate - printed
    lo, hi = printer.fits[f.kind]
    if lo - 1e-6 <= clear <= hi + 1e-6:
        return []
    what = "seat for" if f.feature == "hole" else "pin in"
    return [finding(f"{f.part}: {what} a {f.mate:.2f} mm part drawn {drawn:.2f} mm, prints about "
                    f"{printed:.2f} mm: {clear:+.2f} mm {'clearance' if clear >= 0 else 'interference'}; a {f.kind} fit "
                    f"needs {lo:+.2f} to {hi:+.2f} mm on the {printer.name.split(',')[0]}", clear)]


def check(parts: dict, fits: list[Fit], printer: PrinterProfile = P1S) -> Result:
    """parts: name -> solid, in the frame the fits are given in."""
    res = Result("fits")
    for f in fits:
        if f.part not in parts:
            res.findings.append(Finding("fits", f.name, f"names a part that does not exist: {f.part}",
                                        link=f.link or None, point=f.point))
            continue
        res.findings += check_one(parts[f.part], f, printer)
    res.summary = {"fits": len(fits), "failed": len({x.part for x in res.failures})}
    return res
