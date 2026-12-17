"""What the design checks (checks/) need from the HD-1910 crab.

    .venv/bin/python -m checks.run robots/crab-hd1910-hang (after .venv/bin/python robots/crab-hd1910-hang/cad/crab_hd1910.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cad"))


def inputs():
    import crab_hd1910 as cad
    import hd_spec
    import numpy as np

    from checks.common import to_mesh
    from checks.design import DesignInputs, Link, Part
    from checks.spec import SpecItem

    import model_sources

    L = cad.links
    GROUPS = {"shell_dome": "shell", "shell_face": "shell"}      # one print in two colours (AMS)

    def bom_of(it):
        """The BOM line whose model a bought part is: the servo's horns and discs come with it, the screens with the eyes."""
        if it.printable:
            return ""
        if it.bom:
            return it.bom
        if it.name.endswith(("_horn", "_disc")):
            return "servo"
        if it.name.startswith("eye_display"):
            return "eyes"
        return it.name

    def kind_of(it):
        if it.printable:
            return "printed"
        if it.name.startswith(("cable_", "wires_")):
            return "cable"
        if it.name.startswith("screw") or it.bom.startswith("screw "):
            return "fastener"
        return "bought"

    links = {n: Link(n, L[n].parent, L[n].joint, L[n].origin, L[n].axis, L[n].limit,
                     [Part(it.name, it.solid, tuple(it.color), it.printable, GROUPS.get(it.name, ""), it.mass_g, bom_of(it),
                           kind_of(it),
                           multi=not it.printable and it.geo == "datasheet")
                      for it in L[n].items if it.name not in cad.LUMPS])
             for n in cad.order}
    summary = json.loads((cad.OUT / "summary.json").read_text())
    declared = {j: tuple(v["safe"]) for j, v in summary["safe_range"].items()}
    collision, feet = {}, {}
    Tw = cad.world_transforms(cad.HOME)
    for n in cad.order:
        for it in L[n].items:
            if it.name in ("foot", getattr(cad, "CLAW_TOE", "claw_pad")):   # the legs' TPU toes, the claws' walking caps
                m = to_mesh(it.solid)
                collision[f"{n[:2]}_{'foot' if it.name == 'foot' else 'claw_pad'}"] = (n, m)     # the MJCF's geom names
                world_z = m.vertices @ Tw[n][2, :3] + Tw[n][2, 3]
                feet[n[:2]] = (n, tuple(float(c) for c in m.vertices[int(np.argmin(world_z))]))   # lowest point standing
    reasons = {k: list(v) for k, v in getattr(cad, "HOLE_REASONS", {}).items()}
    for k, v in cad.hw.HOLE_REASONS.items():
        reasons.setdefault(k, []).extend(v)

    def across(link):                                     # axis to axis, across the shafts (they are offset along x)
        o = L[link].origin
        return float((o[1] ** 2 + o[2] ** 2) ** 0.5)

    distances = {"LM: hip-lift to knee": across("LM_calf_link"), "LM: knee to foot centre": float(cad.P["CALF_L"]),
                 "LF: elbow to wrist": across("LF_palm_link")}
    fasteners = list(getattr(cad.hw, "FASTENERS", []))
    # check 13: the print files the build exported (analysis/export_print_parts.py: out/print/parts.json and stl/)
    pj = cad.OUT / "print" / "parts.json"
    print_files = {f"{e['link']}/{e['part']}": (cad.OUT / "print" / "stl" / f"{e['stem']}.stl", e["up"])
                   for e in (json.loads(pj.read_text())["parts"] if pj.exists() else [])}
    return DesignInputs(
        name="crab-hd1910-hang", title=f"Crab HD-1910 (hanging hips) at its standing pose, {cad.total_g:.0f} g",
        links=links, order=list(cad.order), props=cad.props, home=cad.HOME, transforms=cad.world_transforms,
        declared=declared, mjcf=cad.OUT / "mjcf" / "crab_hd1910.xml", out_dir=cad.OUT / "checks",
        spec_items=[SpecItem(*row) for row in hd_spec.ITEMS], distances=distances, symmetric=hd_spec.SYMMETRIC,
        collision_parts=collision, feet=feet, gait_groups=[["LF", "RM", "LR"], ["RF", "LM", "RR"]],
        fasteners=fasteners, hole_reasons=reasons,
        sharp_ok=getattr(cad, "SHARP_OK", {}), print_up=getattr(cad, "PRINT_UP", {}),
        overlap_ok=(set(getattr(cad, "OVERLAP_OK", set())) | set(getattr(cad.hw, "OVERLAPS", set()))
                    | {(f.name, f.thread.split("/", 1)[1]) for f in fasteners}),
        mirrored_prefix="R", model_sources=model_sources.MODEL_SOURCES, root=HERE, models_loaded=set(cad.hw.LOADED),
        bonds=list(getattr(cad, "BONDS", [])), bores=list(cad.hw.BORES), fits=list(getattr(cad, "FITS", [])),
        cables=getattr(cad, "CHECK_CABLES", None), sockets=getattr(cad, "SOCKETS", {}), print_files=print_files)
