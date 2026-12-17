"""Export every part of the CAD design separately, for Harambot Studio's assembly view and exploded view.

    uv run python export_parts.py

Writes mico-mujoco/cad/parts.json + parts.bin (millimetres, world frame, design pose). Per part: its link, its
kind and how it explodes:
  - servo / printed / component: separate from the centre of their link;
  - horn: stays on its servo's output shaft (follows the servo, not the link it is screwed to);
  - pieces of one bought part (a servo's colour solids, a bearing's inner race): ride on its first piece (`host`),
    so the part explodes as one object;
  - screw / insert / nut: follow the part they seat on (`host`) and slide out along their axis (`dir`);
  - graphic (eyes, cheeks, mouth...): stays on the part it is painted on;
  - cable (cable runs, splices, plugs; none in v1.1 for now): separate from the centre of their link.
parts.bin holds, per part, float32 vertices (3n) then uint32 triangle indices (3f), at `offset`.
The MuJoCo export (export_mujoco.py) is unaffected.
"""
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "checks"))

from kernel import Part, Vector  # noqa: E402

import part_data  # noqa: E402
import mico_robot as mr  # noqa: E402
from robot_model import LINKS, category  # noqa: E402

OUT = os.environ.get("MICO_CAD_OUT", os.path.join(HERE, "mico-mujoco", "cad"))  # (MICO_CAD_OUT: compare_kernels.py)
MESH_TOL = 0.25  # mm, same tessellation as export_mujoco.py
HOST_KINDS = ("printed", "component", "servo")


def kind_of(name):
    if name.startswith("Screw "):
        return "screw"
    if name.startswith("Insert "):
        return "insert"
    if name.startswith("Nut "):
        return "nut"
    if name.startswith("Horn "):
        return "horn"
    if name.startswith("Servo "):
        return "servo"
    if name.startswith(("Cable ", "Plug ")):
        return "cable"
    cat = category(name)
    return {"graphic": "graphic", "bought": "component"}.get(cat, "printed")


def servo_of_horn(name, names):
    bus = re.match(r"Horn (\d+)", name).group(1)
    return next(n for n in names if re.match(r"Servo %s " % bus, n))


def cylinder_axis(shape):
    """Axis of the largest cylindrical face (inserts, nuts)."""
    best = None
    for f in shape.Faces:
        if isinstance(f.Surface, Part.Cylinder) and (best is None or f.Area > best.Area):
            best = f
    return Vector(best.Surface.Axis).normalize() if best else None


def box_gap(a, b):
    """Distance between two boxes (0 where they overlap): never more than the distance between what they hold."""
    g = [max(lo1 - hi2, lo2 - hi1, 0.0) for lo1, hi1, lo2, hi2 in
         ((a.XMin, a.XMax, b.XMin, b.XMax), (a.YMin, a.YMax, b.YMin, b.YMax), (a.ZMin, a.ZMax, b.ZMin, b.ZMax))]
    return math.sqrt(sum(x * x for x in g))


def nearest_host(p, candidates, point=None, box=None):
    """The candidate (same link, structural kind) closest to the part, or to `point` when given; on a tie, the first.
    Candidates within 2 mm by bounding box are measured exactly, nearest box first, until a box is farther than the
    best distance found (the box gap is a lower bound of the distance). box: a candidate's BoundBox, memoised."""
    target = Part.Vertex(point) if point is not None else p["body"].shape
    tight = target.BoundBox
    bb = target.BoundBox
    bb.enlarge(2.0)
    near = []
    for i, c in enumerate(candidates):
        cbb = box(c) if box else c["body"].shape.BoundBox
        if cbb.intersect(bb):
            near.append((box_gap(cbb, tight), i, c))
    best, best_d, best_i = None, None, None
    for gap, i, c in sorted(near, key=lambda x: (x[0], x[1])):
        if best_d is not None and gap > best_d:
            break
        d = c["body"].shape.distToShape(target)[0]
        if best_d is None or d < best_d or (d == best_d and i < best_i):
            best, best_d, best_i = c, d, i
    return best


def main():
    robot = mr.build()
    mr.delete_parts(robot, mr.PART_STUDIO_DELETED)
    parts, root = [], {}  # root: piece name -> the first piece of its part (servo colour solids)
    for p in robot.parts:
        if p["body"].deleted or p["group"] not in LINKS:
            continue
        pieces, seen = list(mr.visual_parts(p)), {}
        for v in pieces:  # unique names (hosts are by name): "(case)", "(case 2)", ...
            n = seen[v["name"]] = seen.get(v["name"], 0) + 1
            if n > 1:
                v["name"] = v["name"][:-1] + " %d)" % n
        parts += pieces
        for v in pieces[1:]:
            root[v["name"]] = pieces[0]["name"]
    names = [p["name"] for p in parts]
    kinds = {p["name"]: kind_of(p["name"]) for p in parts}

    # Meshes and exact boxes of every part at once (in parallel, cached, shared with export_mujoco.py).
    data = part_data.part_data([p["body"].shape for p in parts], MESH_TOL)
    key_of = {p["name"]: d["key"] for p, d in zip(parts, data)}
    hosts_path = os.path.join(part_data.CACHE_DIR, "hosts.json")  # nearest_host's answers, by the geometry it saw
    try:
        with open(hosts_path) as f:
            hosts = json.load(f)
    except (OSError, ValueError):
        hosts = {}
    boxes = {}

    def host_of(p, candidates, point=None):
        box = lambda c: boxes.setdefault(c["name"], c["body"].shape.BoundBox)  # noqa: E731
        if key_of[p["name"]] is None:  # (FreeCAD's kernel: no geometry keys, no cache)
            return nearest_host(p, candidates, point, box=box)
        k = hashlib.sha256(repr((key_of[p["name"]], None if point is None else tuple(point),
                                 [(c["name"], key_of[c["name"]]) for c in candidates])).encode()).hexdigest()
        if k not in hosts:
            h = nearest_host(p, candidates, point, box=box)
            hosts[k] = h["name"] if h else None
        return next((c for c in candidates if c["name"] == hosts[k]), None)

    out, blob = [], bytearray()
    for p, d in zip(parts, data):
        pts, tris = d["pts"], d["tris"]
        name, shape = p["name"], p["body"].shape
        kind = kinds[name]
        entry = {"name": name, "group": p["group"], "body": LINKS[p["group"]], "kind": kind,
                 "category": category(name), "color": [round(c, 4) for c in p["color"]],
                 "center": list(d["bbox"].Center), "host": None, "dir": None, "length": None}

        if name in root:
            entry["host"] = root[name]
        elif name.startswith("Bearing ") and " inner race " in name:  # on its outer race (other link)
            entry["host"] = name.replace(" inner race ", " outer race ")
        elif kind == "horn":
            entry["host"] = servo_of_horn(name, names)
        elif kind in ("screw", "insert", "nut", "graphic"):
            candidates = [c for c in parts if c["group"] == p["group"] and kinds[c["name"]] in HOST_KINDS]
            meta = p.get("meta", {})
            if kind == "screw":
                u = Vector(*meta["u"])
                host = host_of(p, candidates, Vector(*meta["head_at"]) + u * 0.3)
                entry["dir"] = list(-u)  # out of the hole, head first
                entry["length"] = meta["L"] + meta["k"]
            else:
                host = host_of(p, candidates)
                axis = cylinder_axis(shape) if kind != "graphic" else None
                if axis is not None and host is not None:
                    away = shape.BoundBox.Center - host["body"].shape.BoundBox.Center
                    entry["dir"] = list(axis if axis.dot(away) >= 0 else -axis)
                    entry["length"] = meta.get("insert_len") or meta.get("nut_m") or shape.BoundBox.DiagonalLength
            entry["host"] = host["name"] if host else None

        # Explicit hosts keep sole washers and screws with the removable sole in the exploded view.
        if p.get("meta", {}).get("host") in names:
            entry["host"] = p["meta"]["host"]
        entry.update({"offset": len(blob), "nvert": len(pts), "nface": len(tris)})
        blob += pts.astype("<f4").tobytes()
        blob += tris.astype("<u4").tobytes()
        out.append(entry)

    from rollerblades import append_assembly
    append_assembly(out, blob)

    os.makedirs(part_data.CACHE_DIR, exist_ok=True)
    with open(hosts_path + ".%d.tmp" % os.getpid(), "w") as f:
        json.dump(hosts, f)
    os.replace(hosts_path + ".%d.tmp" % os.getpid(), hosts_path)
    part_data.write_if_changed(os.path.join(OUT, "parts.bin"), bytes(blob))  # (unchanged: not rewritten)
    part_data.write_if_changed(os.path.join(OUT, "parts.json"), json.dumps(
        {"source": "mico_robot.py (FreeCAD)", "units": "mm, world frame, design pose", "bytes": len(blob),
         "parts": out}, indent=1).encode())
    counts = {}
    for e in out:
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
    missing = [e["name"] for e in out if e["kind"] in ("screw", "insert", "nut", "graphic") and not e["host"]]
    print("PARTS %d (%s), %.1f MB -> %s" % (len(out), ", ".join("%d %s" % (n, k) for k, n in sorted(counts.items())),
                                             len(blob) / 1e6, OUT))
    if missing:
        print("NO HOST (explode on their own): " + "; ".join(missing))


if __name__ == "__main__":  # (part_data.py's worker processes import this module: it must not export again)
    main()
