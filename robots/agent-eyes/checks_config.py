"""What the design checks (checks/) need from Agent Eyes.

    .venv/bin/python -m checks.run robots/agent-eyes      (after robots/agent-eyes/cad/agent_eyes.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "cad"))


def inputs():
    import agent_eyes as cad
    import model_sources

    from checks.design import DesignInputs, Link, Part
    from checks.spec import SpecItem

    def kind_of(it):
        if it.printable:
            return "printed"
        if it.name.startswith("hinge_screw"):
            return "fastener"
        if it.name.startswith("wire_"):
            return "cable"
        return "bought"

    links = {n: Link(n, cad.links[n].parent, cad.links[n].joint, cad.links[n].origin, cad.links[n].axis,
                     cad.links[n].limit,
                     [Part(it.name, it.solid, it.color, it.printable, "", it.mass_g, "" if it.printable else it.bom,
                           kind_of(it), multi=it.name.startswith(("insert", "res_", "cap_")) or it.name in ("xiao_stack", "led", "switch", "button"))
                      for it in cad.links[n].items])
             for n in cad.order}
    summary = json.loads((cad.OUT / "summary.json").read_text())
    declared = {j: tuple(v["safe"]) for j, v in summary["safe_range"].items()}
    files = json.loads((cad.OUT / "print_files.json").read_text())
    spec = [
        SpecItem("temple_L_link/cell", "box", (6.0, 20.5, 37.5), 0.2,
                 "the larger of the two listed cells (602035, 37 x 20 x 6 mm; 502035, 37 x 20 x 5 +/-0.5 mm)"),
        SpecItem("hinge to hinge", "distance", 140.0, 2.0, "spec: hinges 140 mm apart (head breadth ~145-155 mm at the ears)"),
    ]
    return DesignInputs(
        name="agent-eyes", title=f"Agent Eyes glasses, worn pose, {cad.total_g:.0f} g",
        links=links, order=list(cad.order), props=cad.props, home=cad.HOME, transforms=cad.world_transforms,
        declared=declared, mjcf=cad.OUT / "mjcf" / "agent_eyes.xml", out_dir=cad.OUT / "checks",
        spec_items=spec, distances={"hinge to hinge": 2 * cad.AX_Y},
        fasteners=list(cad.FASTENERS), hole_reasons=cad.HOLE_REASONS, print_up=cad.PRINT_UP,
        overlap_ok=set(cad.OVERLAPS) | {(f.name, f.thread.split("/", 1)[1]) for f in cad.FASTENERS},
        model_sources=model_sources.MODEL_SOURCES, root=HERE, models_loaded=set(cad.LOADED),
        bonds=list(cad.BONDS), bores=list(cad.BORES), cables=list(cad.CABLES), sockets=cad.SOCKETS,
        twins=[("_L", "_R")], twin_plane=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        twin_ok={"temple_R_link/temple_R": "the right temple has the antenna's two lips; the left one has none",
                 "frame_link/front_frame": "one print with both blocks: the right block has the camera window, LED and "
                                           "button holes, USB-C port and vents, the left one the switch's window and stops"},
        print_files={k: (HERE / v[0], v[1]) for k, v in files.items()},
    )
