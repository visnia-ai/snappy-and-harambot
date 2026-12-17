"""Export the CAD design (mico_robot.py) for the MuJoCo model: the simulation is built from it 1:1.

    uv run python export_mujoco.py

Writes mico-mujoco/cad/freecad_export.json and mico-mujoco/cad/meshes/*.stl (millimetres, world frame,
design pose):
  - per MuJoCo body: mass, centre of mass and inertia summed exactly from its parts' solids and materials
    (the same masses as the FreeCAD document), and one mesh per colour,
  - per joint: anchor and axis from the mate frames (MuJoCo servo sign convention), and its limits
    (mico_robot.JOINT_LIMITS),
  - bounding boxes of the parts the simulation uses as simple collision shapes.
  - the torso's outer collision envelope and the IMU's CAD mounting frame.
mico-mujoco/mico/freecad_import.py reads it; `python -m mico.model_builder` then rebuilds mico.xml.
"""
import json
import os
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "checks"))

import part_data  # noqa: E402
import mico_robot as mr  # noqa: E402
from robot_model import JOINTS, LINKS  # noqa: E402

OUT = os.environ.get("MICO_CAD_OUT", os.path.join(HERE, "mico-mujoco", "cad"))  # (MICO_CAD_OUT: compare_kernels.py)
MESH_TOL = 0.25  # mm, tessellation deviation of the visual meshes (mass and inertia use the exact solids)

# MuJoCo collision shapes: which CAD parts each simple box covers (design pose bounding box).
@dataclass(frozen=True)
class LinkParts:
    """A COLLISION_PARTS entry: every part of MuJoCo body `body` but small hardware (COLLISION_SKIP) and the parts
    named in `but`, cut to z1..z2 in the design pose (None: no limit)."""
    body: str
    but: tuple = ()
    z1: float | None = None
    z2: float | None = None


COLLISION_SKIP = ("Screw ", "Bearing ", "Insert ", "Nut ", "Washer ")  # (horns are kept: they stand proud)
PALM_TOP_Z = mr.PALM_TOP - mr.ARM_UPPER_EXT - mr.ARM_FORE_EXT + mr.HIP_YAW_LIFT  # top of the hand's box (design pose)
COLLISION_PARTS = {}
for _s, _side in (("L", "left"), ("R", "right")):
    COLLISION_PARTS[f"{_side}_foot_collision"] = [f"Foot {_s}", f"Ankle cheek {_s}", f"Sole {_s} (TPU 95A)"]
    COLLISION_PARTS[f"{_side}_shin_collision"] = [f"Shin {_s}"]
    COLLISION_PARTS[f"{_side}_thigh_collision"] = [f"Thigh {_s}"]
    COLLISION_PARTS[f"{_side}_hand_collision"] = [(f"Forearm {_s}", PALM_TOP_Z), f"Palm pad {_s} (TPU 95A)"]
    # 2026-12-14, the rest of the limbs: before, the arms above the palm, the shoulders, the knee and hip-pitch servos
    # and the hips passed through the floor. A flat floor touches a part's convex hull: these boxes stand off the
    # hulls by 1-6 mm at the 90th percentile of their faces, 5-13 mm at their worst corners.
    for _link in ("hip_yaw", "hip_yoke", "shoulder", "upper_arm"):
        COLLISION_PARTS[f"{_side}_{_link}_collision"] = [LinkParts(f"{_side}_{_link}")]
    COLLISION_PARTS[f"{_side}_thigh_servos_collision"] = [LinkParts(f"{_side}_thigh", but=(f"Thigh {_s}",))]
    COLLISION_PARTS[f"{_side}_forearm_collision"] = [LinkParts(f"{_side}_forearm", z1=PALM_TOP_Z)]
# (a (name, z) entry: the part below z in the design pose (the arms are lifted): the one-piece forearm's palm)
# The backpack is the robot's back: lying on it, the robot rests on the lid's four screw heads (1.3 mm proud of the
# lid), which the torso's rounded envelope misses by 5-27 mm. Without it, the simulated robot rolled 16-19 deg on its
# back in the 2026-12-02 supine sysid where the real one stayed within 0.7 deg (2026-12-14).
COLLISION_PARTS["backpack_collision"] = ["Backpack", "Backpack lid"] + [
    f"Screw backpack lid {i} (DIN 84 M2x6)" for i in range(1, 5)]


GUARD_SKIP = ("Screw ", "Horn ", "Bearing ", "Insert ", "Nut ")  # small parts: CLEARANCE_MM covers them
GUARD_SLICES = 2  # boxes per cluster, cut along one axis: tighter round tapering parts (more contact pairs)


def _boxes(T, R, n=GUARD_SLICES):
    """Boxes with axes R (columns) round triangles T (m x 3 x 3, mm), cut into n along whichever axis gives the
    least volume: each round the triangles clipped to its slice (the corners inside it and the edges' crossings of
    its two planes), so every point of every triangle is in a box. Returns [(centre, half sizes, axes)]."""
    return min((_slices(T, R, n, a) for a in range(3)), key=lambda bs: sum(np.prod(h) for _, h, _ in bs))


def _slices(T, R, n, a):
    L = T @ R
    cuts = np.linspace(L[..., a].min(), L[..., a].max(), n + 1)
    E0, E1 = L.reshape(-1, 3), L[:, [1, 2, 0]].reshape(-1, 3)  # the triangles' edges
    out = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        P = [E0[(E0[:, a] >= lo - 1e-9) & (E0[:, a] <= hi + 1e-9)]]
        for c in (lo, hi):
            d0, d1 = E0[:, a] - c, E1[:, a] - c
            x = d0 * d1 < 0
            P.append(E0[x] + (E1[x] - E0[x]) * (d0[x] / (d0[x] - d1[x]))[:, None])
        P = np.concatenate(P)
        bl, bh = P.min(axis=0), P.max(axis=0)
        out.append((R @ ((bl + bh) / 2), (bh - bl) / 2, R))
    return out


def guard_boxes(robot, group, tris):
    """The clearance policy's boxes round a link (mico_robot.CLEARANCE_LIMBS): per servo case on the link, boxes in
    the case's own frame round the case and every triangle of the link's other parts whose centre is nearer to it
    than to another case (plates on the cases fall to their case); a link without a case gets boxes on its
    triangles' principal axes or the world axes, whichever is smaller. tris: part name -> triangle corners (m x 3 x 3
    mm, design pose). Every triangle lies wholly in its cluster's boxes."""
    names = [n for n in tris if not n.startswith(GUARD_SKIP)]
    cases = [(sid, sv) for sid, sv in sorted(robot.servos.items()) if sv["group"] == group]
    case_name = {sid: next(n for n in names if n.startswith("Servo %d " % sid)) for sid, _ in cases}
    others = np.concatenate([tris[n] for n in names if n not in case_name.values()] or [np.zeros((0, 3, 3))])
    if not cases:
        P = others.reshape(-1, 3)
        pca = np.linalg.svd(P - P.mean(axis=0), full_matrices=False)[2].T
        pca[:, 2] = np.cross(pca[:, 0], pca[:, 1])
        R = min((np.eye(3), pca), key=lambda R: np.prod(np.ptp(P @ R, axis=0)))
        return _boxes(others, R)
    frames, near = [], []
    centres = others.mean(axis=1)
    for sid, sv in cases:
        A = sv["frame"].A
        R = np.array([[A[0], A[1], A[2]], [A[4], A[5], A[6]], [A[8], A[9], A[10]]])
        L = tris[case_name[sid]].reshape(-1, 3) @ R
        lo, hi = L.min(axis=0), L.max(axis=0)
        frames.append((R, tris[case_name[sid]]))
        Lc = centres @ R
        near.append(np.linalg.norm(np.maximum(0, np.maximum(lo - Lc, Lc - hi)), axis=1))  # to the case's box
    owner = np.argmin(np.array(near), axis=0) if len(others) else np.zeros(0, int)
    return [b for k, (R, T) in enumerate(frames) for b in _boxes(np.concatenate([T, others[owner == k]]), R)]


def inertia_of(solids, grams):
    """(mass kg, centre of mass mm, inertia kg mm^2 about the centre of mass, world axes) of a part whose mass is
    spread uniformly over its solids: (Volume, CenterOfMass, MatrixOfInertia) of each (part_data's "solids")."""
    vol = sum(v for v, _, _ in solids)
    rho = grams / 1000.0 / vol
    com = [sum(c[i] * v for v, c, _ in solids) / vol for i in range(3)]
    I = [[0.0] * 3 for _ in range(3)]
    for v, c, M in solids:  # M: about the solid's own centre of mass, unit density
        d = [c[i] - com[i] for i in range(3)]
        dd = sum(x * x for x in d)
        m = rho * v
        for i in range(3):
            for j in range(3):
                I[i][j] += rho * M.A[4 * i + j] + m * ((dd if i == j else 0.0) - d[i] * d[j])
    return grams / 1000.0, com, I


def combine(items):
    m = sum(x[0] for x in items)
    com = [sum(x[0] * x[1][i] for x in items) / m for i in range(3)]
    I = [[0.0] * 3 for _ in range(3)]
    for mi, ci, Ii in items:
        d = [ci[k] - com[k] for k in range(3)]
        dd = sum(x * x for x in d)
        for i in range(3):
            for j in range(3):
                I[i][j] += Ii[i][j] + mi * ((dd if i == j else 0.0) - d[i] * d[j])
    return m, com, I


STL_TRIANGLE = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")])


def write_stl(path, corners):
    """Binary STL of the triangles' corners ((m, 3, 3) array, mm); normals left at zero."""
    rec = np.zeros(len(corners), STL_TRIANGLE)
    rec["corners"] = corners
    part_data.write_if_changed(path, b"mico freecad export (mm)".ljust(80, b" ")
                               + np.uint32(len(corners)).astype("<u4").tobytes() + rec.tobytes())


def main():
    robot = mr.build()
    mr.delete_parts(robot, mr.PART_STUDIO_DELETED)
    os.makedirs(os.path.join(OUT, "meshes"), exist_ok=True)
    written = set()  # (meshes rewritten only where they changed; the rest of the folder is removed at the end)
    parts = [p for p in robot.parts if not p["body"].deleted]
    owner_group = {id(p["body"]): p["group"] for p in parts}
    # Mass properties, exact boxes and visual meshes of every part at once (in parallel, cached; shared with
    # export_parts.py, which meshes the same visual shapes).
    visuals = {id(p["body"]): list(mr.visual_parts(p)) for p in parts if p["group"] in LINKS}
    shapes = [p["body"].shape for p in parts] + [v["body"].shape for vs in visuals.values() for v in vs]
    data = dict(zip(map(id, shapes), part_data.part_data(shapes, MESH_TOL, props=True)))

    links = {}
    for group, body in LINKS.items():
        ps = [p for p in parts if p["group"] == group]
        items, by_colour, names = [], {}, []
        for p in ps:
            d = data[id(p["body"].shape)]
            grams = mr.mass_props(p["name"], d["volume"])[2]
            items.append(inertia_of(d["solids"], grams))
            names.append(p["name"])
            for visual in visuals[id(p["body"])]:
                vd = data[id(visual["body"].shape)]
                pts, tris = vd["pts"], vd["tris"]
                by_colour.setdefault(tuple(round(c, 4) for c in visual["color"]) + (1.0,), []).append(pts[tris])
        m, com, I = combine(items)
        link_meshes = []
        for k, (rgba, tris) in enumerate(sorted(by_colour.items())):
            fn = f"{body}_{k}.stl"
            write_stl(os.path.join(OUT, "meshes", fn), np.concatenate(tris))
            written.add(fn)
            link_meshes.append({"file": fn, "rgba": list(rgba)})
        links[body] = {"group": group, "mass": m, "com": com, "inertia": I, "meshes": link_meshes, "parts": names}

    joints = {}
    mates = {mt["name"]: mt for mt in robot.mates}
    # kinematic tree from the torso: the child of a joint is the link further from the torso
    pairs = {}
    for stem in JOINTS:
        a, b = mates[stem + " servo"], mates[stem + " horn"]
        pairs[stem] = (owner_group[id(a["owner"])], owner_group[id(b["owner"])])
    depth, todo = {"Torso": 0}, ["Torso"]
    while todo:
        g = todo.pop(0)
        for ca, ho in pairs.values():
            for here, there in ((ca, ho), (ho, ca)):
                if here == g and there not in depth:
                    depth[there] = depth[g] + 1
                    todo.append(there)
    for stem, mj in JOINTS.items():
        a, b = mates[stem + " servo"], mates[stem + " horn"]
        A = a["matrix"].A
        anchor = [A[3], A[7], A[11]]
        z = [A[2], A[6], A[10]]
        case_group, horn_group = owner_group[id(a["owner"])], owner_group[id(b["owner"])]
        # MuJoCo convention: + turns the horn positively about the horn axis relative to the case; when the
        # case rides on the child body (ankles) the child turns the other way round.
        child = case_group if depth[case_group] > depth[horn_group] else horn_group
        sign = 1.0 if child == horn_group else -1.0
        joints[mj] = {"anchor": anchor, "axis": [sign * c for c in z], "child": LINKS[child],
                      "parent": LINKS[case_group if child == horn_group else horn_group],
                      "range": list(mr.JOINT_LIMITS[mj])}

    shape_of = {p["name"]: p["body"].shape for p in parts}
    bbox_of = {n: data[id(s)]["bbox"] for n, s in shape_of.items()}  # exact (BoundBox is loose on spline faces)
    link_of = {p["name"]: LINKS.get(p["group"]) for p in parts}

    def cut_bbox(name, z1=None, z2=None):
        """Exact bounding box of a part cut to z1..z2 (None: no limit); None if none of it is there."""
        b = bbox_of[name]
        if (z1 is None or b.ZMin >= z1) and (z2 is None or b.ZMax <= z2):
            return b
        if (z1 is not None and b.ZMax <= z1) or (z2 is not None and b.ZMin >= z2):
            return None
        s = shape_of[name]
        lo = s.BoundBox
        cut = mr.mk_box(lo.XMin - 1, lo.XMax + 1, lo.YMin - 1, lo.YMax + 1,
                        lo.ZMin - 1 if z1 is None else z1, lo.ZMax + 1 if z2 is None else z2)
        return s.common(cut.shape).optimalBoundingBox(False, False)

    collisions = {}
    for geom, names in COLLISION_PARTS.items():
        boxes = []
        for n in names:
            if isinstance(n, LinkParts):
                boxes += [cut_bbox(k, n.z1, n.z2) for k, body in link_of.items()
                          if body == n.body and not k.startswith(COLLISION_SKIP) and k not in n.but]
            elif isinstance(n, tuple):
                boxes.append(cut_bbox(n[0], z2=n[1]))
            else:
                boxes.append(bbox_of[n])
        boxes = [b for b in boxes if b is not None]
        assert boxes, f"{geom}: no CAD parts"
        bb = boxes[0]
        for b in boxes[1:]:
            bb = bb.united(b)
        collisions[geom] = [bb.XMin, bb.XMax, bb.YMin, bb.YMax, bb.ZMin, bb.ZMax]

    guard = {}
    for limb in mr.CLEARANCE_LIMBS.values():
        for group in limb:
            tris = {p["name"]: data[id(p["body"].shape)]["pts"][data[id(p["body"].shape)]["tris"]]
                    for p in parts if p["group"] == group}
            boxes = guard_boxes(robot, group, tris)
            # sanity: the corners, edge midpoints and centre of every triangle the boxes stand for are inside them
            T = np.concatenate([x for n, x in tris.items() if not n.startswith(GUARD_SKIP)])
            Q = np.concatenate([T.reshape(-1, 3), ((T + T[:, [1, 2, 0]]) / 2).reshape(-1, 3), T.mean(axis=1)])
            inside = np.zeros(len(Q), bool)
            for c, h, R in boxes:
                inside |= np.all(np.abs((Q - c) @ R) <= h + 1e-6, axis=1)
            assert inside.all(), "%s: %d points outside its guard boxes" % (group, (~inside).sum())
            guard[LINKS[group]] = [{"center": list(c), "half": list(h), "axes": R.T.tolist()}  # axes: rows
                                   for c, h, R in boxes]
    clearance = {"mm": mr.CLEARANCE_MM, "boxes": guard,
                 "pairs": [[LINKS[a], LINKS[b]] for a, b in mr.clearance_pairs()]}

    imu_frame = robot.imu_mount.A
    imu = {"body": "torso", "pos": list(robot.imu_mount.multiply(mr.v(*mr.IMU_CHIP_CENTER))),
           "pcb_to_body": [[imu_frame[i + j] for j in range(3)] for i in (0, 4, 8)]}
    cam_frame=robot.camera_mount.A
    camera={"body":"head","part":mr.CAMERA_NAME,
            "lens_front":list(robot.camera_mount.multiply(mr.v(*mr.CAMERA_LENS_AT))),
            "optical_axis":[-cam_frame[i] for i in (2,6,10)],
            "pcb_to_body":[[cam_frame[i+j] for j in range(3)] for i in (0,4,8)],
            "horizontal_fov_deg":102,"vertical_fov_deg":67,
            "note":"Nominal maker field of view; no camera calibration or physical validation."}
    out = {"source": "mico_robot.py (FreeCAD)", "units": "mm, kg, kg mm^2, world frame, design pose",
           "links": links, "joints": joints, "collisions": collisions, "clearance": clearance,
           "envelopes": {"torso": {"center": list(mr.v(*mr.TORSO_CENTER) + mr.v(0, 0, mr.HIP_YAW_LIFT)),
                                   "radii": list(mr.TORSO_R), "rear_radius_y": mr.TORSO_REAR_RY}},
           "sensors": {"imu": imu,"camera":camera},
           "total_mass": sum(l["mass"] for l in links.values())}
    for old in set(os.listdir(os.path.join(OUT, "meshes"))) - written:
        os.remove(os.path.join(OUT, "meshes", old))
    part_data.write_if_changed(os.path.join(OUT, "freecad_export.json"), json.dumps(out, indent=1).encode())
    print("EXPORT %d links, %d joints, %.1f g -> %s" % (len(links), len(joints), out["total_mass"] * 1000, OUT))


if __name__ == "__main__":  # (part_data.py's worker processes import this module: it must not export again)
    main()
