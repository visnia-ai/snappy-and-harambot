"""Every CAD part of a design, separately, for Robot Studio's assembly and exploded view.

    .venv/bin/python -m tools.export_parts robots/crab-bot        # -> <design out>/studio/parts.json, parts.bin,
                                                                  #    cad_export.json

Works for any design with a checks_config.py (checks.design.DesignInputs): each link's parts are tessellated in the
link's frame and placed with MuJoCo's own pose of that link's body at qpos0, so Studio (studio/model_info.py) puts
each part back on its body exactly. parts.bin holds per part float32 xyz vertices (mm) then uint32 triangles;
parts.json describes each: name, kind (printed, component, servo, horn, screw, insert, nut), category (its BOM line,
or "printed"), body, colour, centre, and for fasteners the part they seat in (host), their axis (dir) and length,
so the exploded view slides them out along their axes. Harambot v1.1 has its own exporter (robots/harambot-v1.1/export_parts.py).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def load_inputs(design: Path, rebuild: bool = False):
    """The design's DesignInputs from the checks' build cache when nothing its last build depended on has changed (the
    one checks.run keeps, which a design's own build may also fill: crab-hd1910-hang's does), else built by its
    checks_config's inputs() and stored there for checks.run (2026-10-23: this built the whole CAD again each time,
    80 s for crab-hd1910-hang)."""
    from checks import cache

    def build():
        cfg = design / "checks_config.py"
        spec = importlib.util.spec_from_file_location(f"checks_config_{design.name.replace('-', '_')}", cfg)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.inputs()

    sys.path.insert(0, str(design))
    return cache.load_build(design, build, rebuild)[0]


def kind_of(part, fastener_names: set[str], insert_names: set[str]) -> str:
    n = part.name.lower()
    if part.name in fastener_names or n.startswith(("screw", "bolt")) or "_screw" in n:
        return "screw"
    if part.name in insert_names or "insert" in n:
        return "insert"
    if n.endswith("nut") or "_nut" in n:
        return "nut"
    if n.endswith(("_horn", "_idler")) or "horn" in n:
        return "horn"
    if part.printable:
        return "printed"
    if "servo" in n or part.bom == "servo":
        return "servo"
    return "component"


def principal_axis(V: np.ndarray) -> np.ndarray:
    c = V - V.mean(0)
    return np.linalg.svd(c, full_matrices=False)[2][0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design", type=Path)
    ap.add_argument("--tolerance", type=float, default=0.05, help="mesh tolerance passed to the tessellator")
    ap.add_argument("--rebuild", action="store_true", help="build the design afresh, not from the checks' build cache")
    a = ap.parse_args()
    import mujoco

    from checks.common import fast_triangles

    t0 = time.time()
    d = load_inputs(a.design.resolve(), a.rebuild)
    print(f"{d.name}: design built or loaded in {time.time() - t0:.0f} s")
    out = d.out_dir.parent / "studio"
    out.mkdir(parents=True, exist_ok=True)

    m = mujoco.MjModel.from_xml_path(str(d.mjcf))
    data = mujoco.MjData(m)
    mujoco.mj_kinematics(m, data)
    fasteners = {f.name: f for f in d.fasteners}
    inserts = {f.inserted for f in d.fasteners if f.inserted}

    parts, chunks, offset, links = [], [], 0, {}
    for link_name in d.order:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, link_name)
        if bid < 0:
            print(f"  {link_name}: no body of that name in {d.mjcf.name}, its parts are left out")
            continue
        pos, R = data.xpos[bid] * 1000.0, data.xmat[bid].reshape(3, 3)
        names = []
        for p in d.links[link_name].parts:
            try:
                V, F = fast_triangles(p.solid, a.tolerance)
            except Exception as e:  # noqa: BLE001  a part OpenCascade can't mesh is reported, not fatal
                print(f"  {link_name}/{p.name}: not meshed ({e})")
                continue
            if len(F) == 0:
                continue
            Vw = V @ R.T + pos                                   # link (= body) frame -> world at qpos0, mm
            kind = kind_of(p, set(fasteners), inserts)
            key = f"{link_name}/{p.name}"
            entry = {"name": key, "kind": kind, "category": "printed" if p.printable else (p.bom or p.name),
                     "body": link_name, "color": [round(float(c), 4) for c in p.color[:3]],
                     "center": [round(float(x), 4) for x in Vw.mean(0)], "host": None, "dir": None, "length": None,
                     "offset": offset, "nvert": len(Vw), "nface": len(F)}
            if kind in ("screw", "insert", "nut"):
                f = fasteners.get(p.name)
                axis = np.asarray(f.axis, float) if f is not None else principal_axis(V)
                entry["dir"] = [round(float(x), 6) for x in R @ (axis / np.linalg.norm(axis))]
                entry["length"] = round(float(f.length if f is not None else np.ptp(V @ axis)), 3)
                if f is not None and f.thread:
                    entry["host"] = f"{link_name}/{f.thread}"
            chunks += [Vw.astype(np.float32).tobytes(), np.asarray(F, np.uint32).tobytes()]
            offset += len(Vw) * 12 + len(F) * 12
            parts.append(entry)
            names.append(key)
        links[link_name] = {"group": link_name, "parts": names}

    known = {p["name"] for p in parts}
    for p in parts:
        if p["host"] not in known:
            p["host"] = None
    (out / "parts.bin").write_bytes(b"".join(chunks))
    (out / "parts.json").write_text(json.dumps({"parts": parts, "bytes": offset}))
    (out / "cad_export.json").write_text(json.dumps({"source": str(a.design), "units": "mm", "links": links}, indent=1))
    kinds = {}
    for p in parts:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    print(f"{len(parts)} parts ({', '.join(f'{n} {k}' for k, n in sorted(kinds.items()))}), "
          f"{offset / 1e6:.1f} MB -> {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
