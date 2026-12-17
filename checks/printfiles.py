"""Check 13, print files: the file the slicer gets is the part as designed.

A design that exports its printed parts for the slicer (an STL each, as robots/crab-hd1910-hang's
analysis/export_print_parts.py writes them) names them in DesignInputs.print_files: part key -> (the STL's path, the
side up it is turned to, printability.ORIENT's name). The other checks judge the part's own solid; this one judges the
file, which is what the printer prints. (2026-10-27: STLs with gaps and folds, and a shell dome's 3.8 % thin, had
passed every check: none looked at them.) For each file:
- it exists;
- its mesh is closed: every edge shared by exactly two triangles (no gap, no fold), and no triangle of zero area;
- it holds the part's volume, within VOLUME_TOL, against a fine mesh of the part (OpenCascade's own volume is not
  precise enough on spline faces: 1.7 % high on the crab's shell dome); a part with a face the mesher cannot mesh
  fails here, as no file can be held to it;
- its size is the part's turned the way it prints, within SIZE_TOL a side (so the file is this part, turned as named);
- it stands on the bed (its lowest point at z = 0) and fits the printer's build volume.
What the printability check found on the solid then holds for the file too. A design that exports no print files is
not checked (its summary says so); a printed part without a file is not this check's business.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import Finding, Result, triangles
from .printer import P1S, PrinterProfile

VOLUME_TOL = 0.005          # of the part's volume
SIZE_TOL = 0.1              # mm a side
REF = (0.01, 0.1)           # mm, rad: the fine mesh of the part its file is held to
BED_TOL = 0.01              # mm: the file's lowest point off z = 0


def mesh_faults(m) -> tuple[int, int, int, float]:
    """(open edges, edges of more than two triangles, zero-area triangles, the longest bad edge, mm) of a trimesh
    whose duplicate vertices are merged (as trimesh.load leaves an STL)."""
    edges, counts = np.unique(m.edges_sorted, axis=0, return_counts=True)
    bad = edges[counts != 2]
    longest = float(np.linalg.norm(m.vertices[bad[:, 0]] - m.vertices[bad[:, 1]], axis=1).max()) if len(bad) else 0.0
    return int((counts == 1).sum()), int((counts > 2).sum()), int((m.area_faces < 1e-10).sum()), longest


def check_file(key: str, solid, path, up: str, printer: PrinterProfile = P1S, link: str | None = None) -> list[Finding]:
    """Findings for one part's print file (see the module's list)."""
    import trimesh

    from .printability import ORIENT
    out: list[Finding] = []

    def bad(msg: str, value: float | None = None) -> None:
        out.append(Finding("print files", key, msg, value=value, link=link))
    path = Path(path)
    if not path.exists():
        bad(f"no print file: {path.name} does not exist")
        return out
    m = trimesh.load(str(path), force="mesh")
    open_, folded, zero, longest = mesh_faults(m)
    if open_ or folded:
        bad(f"{path.name} is not closed: {open_} open edges, {folded} edges of more than two triangles (the longest "
            f"{longest:.3f} mm)", float(open_ + folded))
    if zero:
        bad(f"{path.name} has {zero} triangles of zero area", float(zero))
    v, t, skipped = triangles(solid, *REF)
    if skipped:                                      # the part's own surface has a face the mesher leaves out: no
        bad(f"the part has {skipped} face(s) OpenCascade cannot mesh, so its print file cannot be held to it (and "
            f"a slicer's mesh of it may lack them too): mend the part", float(skipped))
        return out
    ref = trimesh.Trimesh(v, t, process=False)
    dv = abs(m.volume) / abs(ref.volume) - 1
    if abs(dv) > VOLUME_TOL:
        bad(f"{path.name} holds {100 * dv:+.2f} % of the part's volume ({abs(m.volume):.0f} of {abs(ref.volume):.0f} "
            f"mm3; {100 * VOLUME_TOL:g} % allowed): its mesh is too coarse or not the part", dv)
    want = np.ptp(np.asarray(ref.vertices) @ ORIENT[up].T, axis=0)
    off = np.abs(m.extents - want)
    if off.max() > SIZE_TOL:
        bad(f"{path.name} is {np.round(m.extents, 2).tolist()} mm; the part turned {up} up is "
            f"{np.round(want, 2).tolist()}", float(off.max()))
    if abs(m.bounds[0][2]) > BED_TOL:
        bad(f"{path.name} does not stand on the bed: its lowest point is at z {m.bounds[0][2]:.3f}", float(m.bounds[0][2]))
    vol = np.asarray(printer.build_volume_mm, float)
    if (np.sort(m.extents[:2]) > np.sort(vol[:2]) + 1e-6).any() or m.extents[2] > vol[2] + 1e-6:
        bad(f"{path.name} ({np.round(m.extents, 1).tolist()} mm) does not fit the {printer.name}'s build volume "
            f"{vol.tolist()}")
    return out


def check(parts: dict, files: dict, printer: PrinterProfile = P1S) -> Result:
    """parts: key -> solid; files: key -> (STL path, side up)."""
    res = Result("print files")
    for key, (path, up) in files.items():
        if key not in parts:
            res.findings.append(Finding("print files", key, "a print file for a part the design does not have"))
            continue
        res.findings += check_file(key, parts[key], path, up, printer, key.split("/")[0])
    res.summary = {"files": len(files), "failed": len({f.part for f in res.failures})}
    return res
