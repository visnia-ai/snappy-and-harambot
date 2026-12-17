"""What the design checks (robot-lab/checks) need from the Crab Bot Mini.

    .venv/bin/python -m checks.run robots/crab-bot      (after python robots/crab-bot/cad/crab_mini.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cad"))


def inputs():
    import crab_mini as cad
    import mini_spec

    from checks.common import to_mesh
    from checks.design import DesignInputs, Link, Part
    from checks.spec import SpecItem

    import model_sources

    L = cad.links

    def bom_of(it):
        """The BOM line whose model a bought part is: the servo's discs come with the servo, the screens with the display."""
        if it.printable:
            return ""
        if it.bom:
            return it.bom
        if it.name.endswith(("_horn", "_idler")):
            return "servo"
        if it.name.startswith("eye_display"):
            return "display"
        return it.name
    links = {n: Link(n, L[n].parent, L[n].joint, L[n].origin, L[n].axis, L[n].limit,
                     [Part(it.name, it.solid, tuple(it.color), it.printable, it.group, it.mass_g, bom_of(it))
                      for it in L[n].items])
             for n in cad.order}
    summary = json.loads((cad.OUT / "summary.json").read_text())
    declared = {j: tuple(v["safe"]) for j, v in summary["safe_range"].items()}
    import numpy as np

    collision, feet = {}, {}
    Tw = cad.world_transforms(cad.HOME)
    for n in cad.order:
        for it in L[n].items:
            if it.name in ("foot", "claw_pad"):          # 3M Bumpons: SJ5303 on the legs, SJ5302 under the claws
                m = to_mesh(it.solid)
                collision[f"{n[:2]}_{it.name}"] = (n, m)
                world_z = m.vertices @ Tw[n][2, :3] + Tw[n][2, 3]
                feet[n[:2]] = (n, tuple(float(c) for c in m.vertices[int(np.argmin(world_z))]))   # lowest point standing
    reasons = {k: list(v) for k, v in getattr(cad, "HOLE_REASONS", {}).items()}
    for k, v in cad.hw.HOLE_REASONS.items():
        reasons.setdefault(k, []).extend(v)
    distances = {"LM: hip-lift to knee": float(sum(v * v for v in L["LM_calf_link"].origin) ** 0.5),
                 "LM: knee to foot centre": float(cad.P["CALF_L"]),
                 "LF: elbow to wrist": float(sum(v * v for v in L["LF_palm_link"].origin) ** 0.5)}
    return DesignInputs(
        name="crab-mini", title=f"Crab Bot Mini at its standing pose, {cad.total_g:.0f} g",
        links=links, order=list(cad.order), props=cad.props, home=cad.HOME, transforms=cad.world_transforms,
        declared=declared, mjcf=cad.OUT / "mjcf" / "crab_bot.xml", out_dir=cad.OUT / "checks",
        spec_items=[SpecItem(*row) for row in mini_spec.ITEMS], distances=distances, symmetric=mini_spec.SYMMETRIC,
        collision_parts=collision, feet=feet, gait_groups=[["LF", "RM", "LR"], ["RF", "LM", "RR"]],
        fasteners=list(cad.hw.FASTENERS), hole_reasons=reasons,
        sharp_ok=getattr(cad, "SHARP_OK", {}), print_up=getattr(cad, "PRINT_UP", {}),
        overlap_ok=(set(getattr(cad, "OVERLAP_OK", set())) | set(cad.hw.OVERLAPS)
                    | {(f.name, f.thread.split("/", 1)[1]) for f in cad.hw.FASTENERS}),
        mirrored_prefix="R", model_sources=model_sources.MODEL_SOURCES, root=HERE, models_loaded=set(cad.hw.LOADED))
