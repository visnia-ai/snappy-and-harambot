"""A leg of crab-hd1910-hang put together step by step, to see that every part goes in and every screw can be driven
(the user, 2026-10-24: validate the room for securing and screwing every part). The thigh with the calf and the hip are
built on the bench, joined, and hung on the bottom plate:

- each step's parts come in along a straight path (or a yoke's slide), checked every 0.5 mm for collisions (FCL) against
  the parts of their own sub-assembly, every mesh shrunk 0.05 mm so parts may slide on each other's faces (a servo stack
  between a yoke's arms is a snug fit: 29 + 6 mm ring between arms 35.2 apart);
- each screw's head travels in along its axis, then a modelled screwdriver (blade 3 mm across, handle 15 mm across:
  estimates for a precision Torx T6 / Phillips PH0 driver) is swept along the axis through the parts present: how far a
  blade gets, how long it must be for the handle to clear, and the room round it;
- each horn's M2.5 centre screw (one supplied per servo, not in the CAD) is added from Feetech's size: the yaw horn's
  down through the bearing before the hip is hung, the yokes' last through their arms' centre holes (fitted before the
  yoke, its head, 0.8 mm proud of the horn, catches the arm sliding on); the rear discs ship on the servos, screwed;
- then, with the rest of the body built (shell off), every screw is tried again and every plug pulled and pushed in again:
  what can be serviced without taking the body apart.

The cable runs are not in the sequence (they are laid in their grooves last; check 12 checks their room).

    .venv/bin/python robots/crab-hd1910-hang/analysis/leg_assembly.py [LM LR] [--reload]
        -> out/assembly/leg_<leg>.json (steps, paths, findings) and leg_<leg>.html (the animation: three.js, rotatable)

It reads the parts' meshes from Robot Studio's export (out/studio, `tools.export_parts` after a build) and the
fasteners, frames and plugs from the design (checks.run.load, kept in out/assembly/design.json until the export is
newer, or --reload).
"""
import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

ROBOT = Path(__file__).resolve().parents[1]
REPO = ROBOT.parents[1]
OUT = ROBOT / "out" / "assembly"


def design(reload=False):
    """What the analysis needs from the design, in the CAD's world frame at the zero pose (mm), kept in
    out/assembly/design.json (a load builds the robot, or takes it from the checks' build cache)."""
    path = OUT / "design.json"
    parts_json = ROBOT / "out" / "studio" / "parts.json"
    if not reload and path.exists() and path.stat().st_mtime > parts_json.stat().st_mtime:
        return json.loads(path.read_text())
    sys.path.insert(0, str(REPO))
    from checks.fasteners import screw_data
    from checks.run import load
    d = load(ROBOT)
    T = d.transforms({})
    out = {"links": {}, "parts": {}, "fasteners": [], "bonds": [list(b) for b in d.bonds]}
    for n in d.order:
        L = d.links[n]
        out["links"][n] = {"parent": L.parent, "joint": L.joint, "T": np.asarray(T[n]).round(6).tolist(),
                           "axis": list(L.axis), "origin": list(L.origin)}
        for p in L.parts:
            bb = p.solid.bounding_box()
            out["parts"][f"{n}/{p.name}"] = {"kind": p.kind, "bom": p.bom,
                                            "bb": [[bb.min.X, bb.min.Y, bb.min.Z], [bb.max.X, bb.max.Y, bb.max.Z]]}
    for f in d.fasteners:
        M = np.asarray(T[f.link]) if f.link else np.eye(4)
        sd = f.data or screw_data(f.standard, f.size, f.length)
        out["fasteners"].append({"name": f.name, "link": f.link, "standard": f.standard, "size": f.size, "length": f.length,
                                 "start": (M @ np.r_[f.start, 1])[:3].round(4).tolist(),
                                 "axis": (M[:3, :3] @ np.asarray(f.axis, float)).round(6).tolist(),
                                 "head_d": float(sd["head_d"]), "head_h": float(sd["head_h"]), "clamps": f.clamps,
                                 "thread": f.thread, "kind": f.kind})
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


# the screwdriver (estimates: a precision driver, Torx T6 or Phillips PH0): its blade and its handle
BLADE_D, HANDLE_D, HANDLE_L = 3.0, 15.0, 100.0
BLADES = (40.0, 60.0, 100.0)                 # blade lengths sold for precision drivers (estimate)
CENTRE = dict(size="M2.5", length=6.0, head_d=4.5, head_h=1.8)   # a horn's centre screw (Feetech's M2.5 x 6 "rocker
#                                              screw", one supplied per servo; head sizes estimated), not in the CAD. The
#                                              rear discs ship on the servos (idlers) and take no screw of their own
SHRINK = 0.05                                # mm: every part's mesh shrunk by this for the paths' checks, so that parts
#                                              sliding on each other's faces (a servo between a yoke's arms) only touch
PLUG_H = 6.6                                 # mm: the plug housing's height (TE 179228-3), how far it must come out
SEAT = 0.3                                   # mm: the last of a path, where a part seats, not checked
STEP = 0.5                                   # mm between a path's checked positions


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- meshes (Studio's export, moved to the CAD's frame)
def load_meshes():
    ex = ROBOT / "out" / "studio"                       # (tools.export_parts writes it after a build)
    spec, raw = json.loads((ex / "parts.json").read_text()), (ex / "parts.bin").read_bytes()
    meshes = {}
    for p in spec["parts"]:
        o = p["offset"]
        V = np.frombuffer(raw, dtype=np.float32, count=p["nvert"] * 3, offset=o).reshape(-1, 3).astype(float)
        F = np.frombuffer(raw, dtype=np.uint32, count=p["nface"] * 3, offset=o + p["nvert"] * 12).reshape(-1, 3)
        meshes[p["name"]] = (V, F, p["color"])
    shifts = []        # the export is the CAD's world moved (Studio stands the robot on its floor): found from boxes
    for k in ("LM_hip_link/J0_servo", "LM_hip_link/coxa_bracket", "LM_thigh_link/J1_servo", "LM_calf_link/calf_blade"):
        lo, hi = np.array(D["parts"][k]["bb"])
        M = np.array(D["links"][k.split("/")[0]]["T"])
        c8 = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ M.T
        V = meshes[k][0]
        shifts.append(0.5 * (V.min(0) + V.max(0)) - 0.5 * (c8[:, :3].min(0) + c8[:, :3].max(0)))
    shifts = np.array(shifts)
    assert np.ptp(shifts, axis=0).max() < 0.2, shifts
    sh = shifts.mean(0)
    return {k: (V - sh, F, c) for k, (V, F, c) in meshes.items()}, sh


D, MESH, SHIFT, FAST = {}, {}, None, {}
_TM, _SM = {}, {}


def tmesh(key):
    if key not in _TM:
        V, F, _ = MESH[key]
        _TM[key] = trimesh.Trimesh(V, F, process=False)
    return _TM[key]


def smesh(key):
    """The part's mesh shrunk SHRINK along its vertex normals (merged vertices first, so the normals are averaged)."""
    if key not in _SM:
        m = trimesh.Trimesh(*MESH[key][:2], process=True)
        m.vertices = m.vertices - m.vertex_normals * SHRINK
        _SM[key] = m
    return _SM[key]


def manager(keys, shrunk=False):
    m = trimesh.collision.CollisionManager()
    for k in keys:
        m.add_object(k, smesh(k) if shrunk else tmesh(k))
    return m


def cylinder(p0, u, r, length):
    c = trimesh.creation.cylinder(radius=r, height=length, sections=24)
    c.apply_transform(trimesh.geometry.align_vectors([0, 0, 1.0], unit(u)))
    c.apply_translation(np.asarray(p0, float) + unit(u) * length / 2)
    return c


# ---------------------------------------------------------------- paths
def path_check(moving, static_keys, path, allowed=()):
    """Bring `moving` along `path` (offsets from their place, far first, ending at 0): the first position, more than SEAT
    from the end, where one of them meets a part of static_keys (pairs in `allowed` excepted)."""
    allowed = {frozenset(a) for a in allowed}
    static_keys = [k for k in static_keys if k not in moving]
    if not static_keys:
        return {"ok": True}
    st, mv = manager(static_keys, True), manager(moving, True)
    pts = []
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / STEP)))
        pts += [a + (b - a) * i / n for i in range(n)]
    pts.append(np.asarray(path[-1], float))
    seglen = [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)]
    left = np.r_[np.cumsum(seglen[::-1])[::-1], 0.0]
    for q, lft in zip(pts, left):
        if lft < SEAT:
            break
        T = np.eye(4)
        T[:3, 3] = q
        for k in moving:
            mv.set_transform(k, T)
        hit, names = st.in_collision_other(mv, return_names=True)
        if hit:
            bad = sorted({tuple(sorted(p)) for p in names if frozenset(p) not in allowed})
            if bad:
                return {"ok": False, "mm_from_place": round(float(lft), 1), "parts": [list(p) for p in bad[:4]]}
    return {"ok": True}


AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
SIDE_WORD = {"+x": "the horn side (+x)", "-x": "the rear side (-x)", "+y": "outboard (+y)", "-y": "inboard (-y)",
             "+z": "above", "-z": "below"}


def from_sides(sides, dist=45.0):
    """Candidates coming in from these sides ("+z": from above, moving down), straight."""
    return [(f"in from {SIDE_WORD[s]}", [list(np.asarray(AXES[s], float) * dist), [0, 0, 0]]) for s in sides]


def plan(moving, static_keys, candidates, allowed=()):
    """The first collision-free path of candidates [(label, path)]; every candidate's result kept."""
    tried = []
    for label, path in candidates:
        r = path_check(moving, static_keys, path, allowed)
        tried.append({"label": label, **r})
        if r["ok"]:
            return {"label": label, "path": path, "ok": True, "tried": tried}
    return {"label": candidates[0][0], "path": candidates[0][1], "ok": False, "tried": tried}


# ---------------------------------------------------------------- the screwdriver's sweep
def tool_check(head_top, out, static_keys, head_d, screw_len):
    """Sweep the driver's blade and handle outward along `out` from the screw's head through static_keys: how far a
    blade gets (reach), how long it must be for the handle to clear (need), the room round the blade outside the head's
    recess, and what stops each; and whether the screw's head itself has a straight way in and out (its travel: the
    head's width over the screw's length), which a screw put in or taken out needs and one only turned does not."""
    out = unit(out)
    if not static_keys:
        return {"reach_mm": 200.0, "reach_stopped_by": None, "blade_at_least_mm": 0.0, "handle_stopped_by": None,
                "room_round_blade_mm": None, "blades": list(BLADES), "verdict": "ok", "head_out": True,
                "head_stopped_by": None}
    st = manager(static_keys)
    p0 = np.asarray(head_top, float) + out * 0.05
    reach, reach_by, need, need_by = 200.0, None, 0.0, None
    for i in range(200):
        t = float(i)
        hit, names = st.in_collision_single(cylinder(p0 + out * t, out, BLADE_D / 2, 1.0), return_names=True)
        if hit:
            reach, reach_by = t, sorted(names)[:3]
            break
    head_out, head_by = True, None
    for i in range(int(math.ceil(screw_len + 2))):
        hit, names = st.in_collision_single(cylinder(p0 + out * i, out, head_d / 2 + 0.05, 1.0), return_names=True)
        if hit:
            head_out, head_by = False, sorted(names)[:3]
            break
    for i in range(200):
        t = float(i)
        hit, names = st.in_collision_single(cylinder(p0 + out * t, out, HANDLE_D / 2, 1.0), return_names=True)
        if hit:
            need, need_by = t + 1.0, sorted(names)[:3]
    L = min(reach, 60.0)
    room = None
    if L > 2.5:          # the room round the blade's axis past the first 2 mm (the head's recess, the counterbore)
        room = round(float(st.min_distance_single(cylinder(p0 + out * 2.0, out, 0.01, L - 2.0))) - BLADE_D / 2, 2)
    fits = [b for b in BLADES if need <= b <= reach]
    verdict = "ok" if 60.0 in fits or (fits and need <= 60.0 <= reach) else ("long blade" if fits else (
        "short blade" if need <= reach else "blocked"))
    return {"reach_mm": round(reach, 1), "reach_stopped_by": reach_by, "blade_at_least_mm": round(need, 1),
            "handle_stopped_by": need_by, "room_round_blade_mm": room, "blades": fits, "verdict": verdict,
            "head_out": head_out, "head_stopped_by": head_by}


# ---------------------------------------------------------------- the leg's steps
def build_steps(leg):
    hip, thigh, calf, base = f"{leg}_hip_link", f"{leg}_thigh_link", f"{leg}_calf_link", "base_link"
    P = lambda link, name: f"{link}/{name}"            # noqa: E731
    Tl = {n: np.array(v["T"]) for n, v in D["links"].items()}
    axis_of = lambda link: unit(Tl[link][:3, :3] @ np.array(D["links"][link]["axis"]))   # noqa: E731
    origin = lambda link: Tl[link][:3, 3]                                                   # noqa: E731
    x1, x2, z0 = axis_of(thigh), axis_of(calf), axis_of(hip)
    groups = {}                     # sub-assembly -> its parts so far
    steps = []

    def fastener(name):
        f = FAST[name]
        a, start = unit(f["axis"]), np.array(f["start"])
        part = next(k for k in MESH if k.endswith("/" + name))
        return {"name": name, "part": part, "start": start.tolist(), "axis": a.tolist(), "length": f["length"],
                "size": f["size"], "head_d": f["head_d"], "head_h": f["head_h"],
                "head_top": (start - a * f["head_h"]).tolist(), "clamps": f["clamps"], "thread": f["thread"]}

    def centre(name, face_pt, out, proud, into):
        """A horn's centre screw (not in the CAD): its head `proud` mm out of the face (the CAD's centre
        holes clear it so), its axis into the servo along -out."""
        out = unit(out)
        top = np.asarray(face_pt, float) + out * proud
        start = top - out * CENTRE["head_h"]
        mesh = trimesh.util.concatenate([cylinder(start - out * CENTRE["length"], out, 1.25, CENTRE["length"]),
                                         cylinder(start, out, CENTRE["head_d"] / 2, CENTRE["head_h"])])
        key = f"{into.split('/')[0]}/(centre) {name}"
        MESH[key] = (mesh.vertices, mesh.faces, [0.55, 0.55, 0.58])
        return {"name": name, "part": key, "start": start.tolist(), "axis": (-out).tolist(), "length": CENTRE["length"],
                "size": CENTRE["size"], "head_d": CENTRE["head_d"], "head_h": CENTRE["head_h"], "head_top": top.tolist(),
                "clamps": [], "thread": into, "synthetic": True}

    def plug_dir(plug_key, socket_key):
        V = MESH[plug_key][0]
        c = V.mean(0)
        # the housing's axes from its oriented box (a principal-axis fit on its vertices came out skewed, its latch
        # and pins weighting them): it stands out of the socket along its 6.7 mm side (8 x 4.6 x 6.7)
        to_box, ext = trimesh.bounds.oriented_bounds(V)
        a = np.asarray(to_box)[:3, :3][int(np.argmin([abs(e - 6.7) for e in ext]))]
        sv = MESH[socket_key][0]
        return unit(a if np.dot(0.5 * (sv.min(0) + sv.max(0)) - c, a) > 0 else -a)   # into the socket

    def step(group, title, note="", moving=(), cands=None, allowed=(), screws=(), fixed=False, into=None):
        """One step on sub-assembly `group`: `moving` brought in (planned along cands against the group's parts), or
        the whole sub-assembly `into` joined to `group`; then `screws` driven, each checked against what is there."""
        st = {"group": group, "title": title, "note": note, "moving": list(moving), "screws": [],
              "allowed": [list(a) for a in allowed]}
        have = groups.setdefault(group, [])
        if into:                                   # a sub-assembly joined to this one
            st["moving"] = list(groups[into])
            st["joins"] = into
        if cands is not None and st["moving"]:
            st["plan"] = plan(st["moving"], list(have), cands, allowed)
        elif st["moving"] and not fixed:
            st["plan"] = None
        have += [k for k in st["moving"] if k not in have]
        if into:
            groups[into] = []
        for s in screws:
            s["tool"] = tool_check(s["head_top"], -np.array(s["axis"]), [k for k in have if k != s["part"]],
                                   s["head_d"], s["length"])
            st["screws"].append(s)
            have.append(s["part"])
        st["present_after"] = list(have)
        steps.append(st)
        return st

    def plug(group, nm, link, sock):
        pk, wk = P(link, f"plug_{nm}"), P(link, f"wires_{nm}")
        u = plug_dir(pk, sock)
        step(group, f"Plug {nm} into the {sock.split('/')[1].replace('_', ' ')}", moving=[pk, wk],
             cands=[("pushed into its socket", [list(-u * 25.0), [0, 0, 0]])], allowed=[(pk, sock), (wk, sock)])

    screws_of = lambda prefix: [fastener(n) for n in sorted(FAST) if n.startswith(prefix)]   # noqa: E731

    def sz(prefix):
        """The screws' size as bought ("TP 2 x 6", "M2 x 10"), from the model."""
        got = {(f"TP 2 x {f['length']:g}" if f.get("standard") == "tp" else f"{f['size'].split('-')[0]} x {f['length']:g}")
               for n, f in FAST.items() if n.startswith(prefix)}
        return " / ".join(sorted(got))

    # ---- the thigh (on the bench): the hip-pitch (J1) and knee (J2) servos between the thigh's plates
    J1s, J2s = P(thigh, "J1_servo"), P(thigh, "J2_servo")
    J1h, J1d, ring1 = P(hip, "J1_horn"), P(hip, "J1_disc"), P(hip, "J1_ring_disc")
    J2h, J2d, ring2, blade = P(calf, "J2_horn"), P(calf, "J2_disc"), P(calf, "J2_ring_disc"), P(calf, "calf_blade")
    rear, plates = P(thigh, "thigh_rear"), P(thigh, "thigh_plates")
    step("thigh", "Thigh: the hip-pitch (J1) and knee (J2) servos side by side, their rear discs on as they ship",
         moving=[J1s, J2s, J1d, J2d], fixed=True)
    for nm, sock in (("J1_jump", J1s), ("J2_jump", J2s), ("J1_in", J1s)):
        plug("thigh", nm, thigh, sock)
    step("thigh", "Thigh: the rear plate over the servos' socket side", moving=[rear],
         cands=from_sides(["-x", "-z", "+z", "+y", "-y"]))
    step("thigh", f"Thigh: 4 screws through the rear plate into the servos ({sz(f'{leg}_thigh_thigh_rear_screw')})",
         screws=screws_of(f"{leg}_thigh_thigh_rear_screw"))
    step("thigh", "Thigh: the front plate on the servos' horn side", moving=[plates],
         cands=from_sides(["+x", "-z", "+z", "+y", "-y"]))
    step("thigh", f"Thigh: 4 screws through the front plate into the servos ({sz(f'{leg}_thigh_thigh_plates_screw')})",
         screws=screws_of(f"{leg}_thigh_thigh_plates_screw"))

    # ---- the knee: the horn fixed on its spline, the ring on the rear disc, then the calf's yoke slid over the stack
    o2 = origin(calf)
    step("thigh", "Knee: the horn on the knee servo's spline, turned so its holes meet the calf's", moving=[J2h],
         cands=from_sides(["+x"], 20.0))
    step("thigh", "Knee: the 6 mm ring on the rear disc (the calf's rear arm stands on it; its 2 screws clamp it later)",
         moving=[ring2], cands=from_sides(["-x"], 20.0))
    step("calf", "Calf: the calf blade", moving=[blade], fixed=True)
    step("thigh", "Calf: the calf's yoke slid over the knee servo, its arms on the horn and on the ring", into="calf",
         cands=from_sides(["+y", "-z", "+z"], 60.0))
    step("thigh", f"Calf: 4 screws through the calf's arm into the horn ({sz(f'{leg}_calf_J2_horn')}), 2 through its "
                  f"rear arm and the ring into the disc ({sz(f'{leg}_calf_J2_disc')})", screws=screws_of(f"{leg}_calf_J2_"))
    step("thigh", "Knee: the horn's centre screw (supplied, M2.5 x 6) last, through the calf arm's centre hole: fitted "
                  "first, its head (0.8 mm proud of the horn) catches the arm as the calf slides on",
         screws=[centre(f"{leg}_J2_horn_centre", o2, x2, 0.8, J2s)])
    foot = P(calf, "foot")
    step("thigh", "Calf: the TPU toe pressed over the calf's barbed stub", moving=[foot],
         cands=[("pushed on along the calf", [[0, 25.0, 0], [0, 0, 0]])], allowed=[(foot, blade)])

    # ---- the hip (on the bench): the yaw bearing and the yaw servo in the coxa, its horn fixed
    coxa, brg, brg_in, J0s = P(hip, "coxa_bracket"), P(hip, "J0_bearing_outer"), P(base, f"{leg}_J0_bearing_inner"), \
        P(hip, "J0_servo")
    J0h, J0d = P(base, f"{leg}_J0_horn"), P(base, f"{leg}_J0_disc")
    step("hip", "Hip: the coxa bracket", moving=[coxa], fixed=True)
    step("hip", "Hip: the yaw bearing (6703) pressed into the coxa's seat", moving=[brg, brg_in],
         cands=from_sides(["+z", "-z"], 30.0), allowed=[(brg, coxa), (brg_in, coxa)])
    step("hip", "Hip: the yaw servo into the coxa, its rear disc on as it ships", moving=[J0s, J0d],
         cands=from_sides(["-z", "+z", "+y", "-y", "+x", "-x"], 50.0))
    step("hip", f"Hip: 2 screws through the coxa into the yaw servo ({sz(f'{leg}_hip_tray_screw')}): only before the hip "
                "hangs on the plate",
         screws=screws_of(f"{leg}_hip_tray_screw"))
    for nm in ("J0_in", "J0_out"):
        plug("hip", nm, hip, J0s)
    step("hip", "Hip: the yaw horn on the yaw servo's spline, down through the bearing", moving=[J0h],
         cands=from_sides(["+z"], 20.0))
    o0 = origin(hip)
    step("hip", "Hip: the yaw horn's centre screw (supplied, M2.5 x 6), down through the bearing",
         screws=[centre(f"{leg}_J0_horn_centre", o0, z0, 0.8, J0s)])

    # ---- the hip-pitch joint: the horn fixed on the thigh's J1 servo, then the thigh into the coxa's yoke
    o1 = origin(thigh)
    step("thigh", "Hip pitch: the horn on the hip-pitch servo's spline, turned so its holes meet the coxa's",
         moving=[J1h], cands=from_sides(["+x"], 20.0))
    step("thigh", "Hip pitch: the 6 mm ring on the rear disc", moving=[ring1], cands=from_sides(["-x"], 20.0))
    step("hip", "Leg: the thigh (with the calf) slid into the coxa's yoke, onto the horn and the ring", into="thigh",
         cands=from_sides(["+y", "-z", "+z"], 70.0))
    step("hip", f"Leg: 4 screws through the coxa's arm into the horn ({sz(f'{leg}_hip_J1_horn')}), 2 through its rear arm "
                f"and the ring into the disc ({sz(f'{leg}_hip_J1_disc')})", screws=screws_of(f"{leg}_hip_J1_"))
    step("hip", "Hip pitch: the horn's centre screw (supplied, M2.5 x 6) last, through the coxa arm's centre hole "
                "(fitted first, it catches the arm)", screws=[centre(f"{leg}_J1_horn_centre", o1, x1, 0.8, J1s)])

    # ---- on the body: the leg hung on the bottom plate's boss
    plate = P(base, "plate_bottom")
    step("body", "Body: the bottom plate, bare (its top up)", moving=[plate], fixed=True)
    step("body", "Body: the leg up onto the plate's boss: the bearing's inner ring slides on, the horn under the boss",
         into="hip", cands=from_sides(["-z"], 40.0), allowed=[(brg_in, plate)])
    step("body", f"Body: 4 screws down through the plate and its boss into the yaw horn ({sz(f'base_{leg}_J0_horn_screw')})",
         screws=screws_of(f"base_{leg}_J0_horn_screw"))
    return steps


def service(steps, leg):
    """The screws into the leg again with the rest of the body built (its shell off): which can still be driven? And
    each plug pulled and pushed in again along its socket's axis, the leg built."""
    skip = (f"{leg}_", f"base_{leg}_")
    body = [k for k in MESH if k.startswith("base_link/") and not k.split("/")[1].startswith(("shell", "cable", "wires") + skip)]
    out = []
    for st in steps:
        for s in st["screws"]:
            static = [k for k in dict.fromkeys(steps[-1]["present_after"] + body) if k != s["part"]]
            out.append({"name": s["name"], "step": st["title"],
                        "tool": tool_check(s["head_top"], -np.array(s["axis"]), static, s["head_d"], s["length"])})
    built = [k for k in dict.fromkeys(steps[-1]["present_after"] + body)]
    for st in steps:
        p = st.get("plan")
        if p and st["title"].startswith("Plug "):
            plug_, wires_ = st["moving"]
            r = path_check([plug_, wires_], built, p["path"], allowed=st["allowed"])
            rec = {"name": plug_.split("/")[1], "step": st["title"], "plug": True, "ok": r["ok"],
                   "parts": r.get("parts")}
            if not r["ok"]:
                # how far it pulls straight out; once clear of its pins (the housing 6.6 mm), can it slide out sideways
                # (the plug alone: its wires bend)?
                L = float(np.linalg.norm(p["path"][0]))
                pulled = L - r["mm_from_place"]
                u = np.asarray(p["path"][0], float) / L
                rec["pulls_mm"] = round(pulled, 1)
                rec["exit"] = None
                if pulled > PLUG_H:
                    for pull in np.arange(PLUG_H + 0.5, pulled, 1.0):
                        for nm, d in AXES.items():
                            d = np.asarray(d, float)
                            if abs(d @ u) > 0.9:
                                continue
                            c = path_check([plug_], [k for k in built if k != wires_],
                                           [list(u * pull + d * 30.0), list(u * pull), [0, 0, 0]], allowed=st["allowed"])
                            if c["ok"]:
                                rec["exit"] = f"pulled {pull:.1f} mm, then out toward {SIDE_WORD[nm]}"
                                break
                        if rec["exit"]:
                            break
            out.append(rec)
    return out




Q = 50.0                                   # the page's vertices as int16 at 1/50 mm


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def page(leg, res):
    steps = res["steps"]
    keys = list(dict.fromkeys(k for st in steps for k in st["present_after"]))
    hip_o = np.array(D["links"][f"{leg}_hip_link"]["T"])[:3, 3]

    # ---- where each sub-assembly stands on the bench: back from the path that joins it to the next one
    pos = {"body": np.zeros(3)}
    joins = [(st["joins"], st["group"], np.array(st["plan"]["path"][0], float)) for st in steps if st.get("joins")]
    for _ in range(4):
        for g, into, start in joins:
            if into in pos:
                pos[g] = pos[into] + start
    for st in steps:
        pos.setdefault(st["group"], np.zeros(3))

    parts = {}
    for k in keys:
        V, F, col = MESH[k]
        V, F = np.asarray(V, float), np.asarray(F, np.int64)
        if k.endswith("/plate_bottom"):            # only the plate round this hip
            c = V[F].mean(1)
            keep = (np.abs(c[:, 0] - hip_o[0]) < 38) & (np.abs(c[:, 1] - hip_o[1]) < 42)
            F = F[keep]
            used, F = np.unique(F, return_inverse=True)
            F = F.reshape(-1, 3)
            V = V[used]
        q = np.round(V * Q).astype(np.int16)
        idx = F.astype(np.uint16 if len(V) < 65536 else np.uint32)
        name = k.split("/", 1)[1]
        parts[k] = {"v": b64(q), "i": b64(idx), "i32": idx.dtype == np.uint32, "c": [float(x) for x in col[:3]],
                    "label": name.replace("_", " "), "link": k.split("/")[0]}

    # ---- the timeline: per step, what moves from where (offsets in the world) and which screws go in
    tl = []
    for st in steps:
        g = st["group"]
        moves = []
        if st.get("joins"):
            src = st["joins"]
            path = [list(pos[g] + np.array(p)) for p in st["plan"]["path"]]
            path = [list(pos[src])] + path
            moves.append({"parts": st["moving"], "path": path, "ok": st["plan"]["ok"], "label": st["plan"]["label"]})
        elif st["moving"]:
            p = st.get("plan")
            path = [list(pos[g] + np.array(q)) for q in p["path"]] if p else [list(pos[g]), list(pos[g])]
            moves.append({"parts": st["moving"], "path": path, "ok": True if p is None else p["ok"],
                          "label": "placed" if p is None else p["label"], "fade": p is None})
        screws = []
        for s in st["screws"]:
            t = s["tool"]
            screws.append({"part": s["part"], "name": s["name"], "size": f"{s['size']} x {s['length']:g}",
                           "head": s["head_top"], "axis": s["axis"], "len": s["length"], "off": list(pos[g]),
                           "verdict": t["verdict"], "reach": t["reach_mm"], "need": t["blade_at_least_mm"],
                           "room": t["room_round_blade_mm"], "by": t["reach_stopped_by"], "hby": t["handle_stopped_by"],
                           "head_out": t["head_out"],
                           "synthetic": bool(s.get("synthetic"))})
        tl.append({"title": st["title"], "note": st.get("note", ""), "group": g, "moves": moves, "screws": screws,
                   "frame": st["present_after"]})
    service = [{"name": s["name"], "verdict": s["tool"]["verdict"] if s["tool"]["verdict"] != "ok" else "turns only",
                "reach": s["tool"]["reach_mm"],
                "by": s["tool"]["reach_stopped_by"] if s["tool"]["verdict"] != "ok" else
                ["its head cannot come out past " + ", ".join(s["tool"]["head_stopped_by"] or [])]}
               for s in res["service"] if "tool" in s and (s["tool"]["verdict"] != "ok" or not s["tool"]["head_out"])]
    replug = [{"name": s["name"], "ok": s["ok"], "parts": s["parts"], "pulls": s.get("pulls_mm"), "exit": s.get("exit")}
              for s in res["service"] if s.get("plug")]
    data = {"leg": leg, "q": Q, "parts": parts, "steps": tl, "service": service, "replug": replug, "tool": res["tool"]}
    html = TEMPLATE.replace("/*DATA*/", json.dumps(data))
    out = OUT / f"leg_{leg}.html"
    out.write_text(html)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Leg assembly</title>
<style>
:root{--bg:#f4f3ef;--panel:#ffffff;--ink:#1d1d1b;--muted:#6b6a65;--line:#dedcd5;--ok:#2f8f4e;--warn:#b7791f;--bad:#c2372f;--accent:#2b5fab}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16171a;--panel:#1f2125;--ink:#ecebe6;--muted:#9a9890;--line:#33353a;--ok:#4cb56d;--warn:#e0a33a;--bad:#ec6258;--accent:#7aa7f0}}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
#app{display:grid;grid-template-columns:minmax(300px,380px) 1fr;height:100%}
#side{overflow:auto;border-right:1px solid var(--line);background:var(--panel);padding:14px 16px}
#view{position:relative}canvas{display:block}
h1{font-size:17px;margin:0 0 2px}.sub{color:var(--muted);font-size:12.5px;margin-bottom:10px}
.controls{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:8px 0 10px}
button{font:inherit;padding:5px 10px;border:1px solid var(--line);border-radius:7px;background:var(--bg);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--accent)}select{font:inherit;padding:4px;border-radius:7px;border:1px solid var(--line);background:var(--bg);color:var(--ink)}
label{font-size:12.5px;color:var(--muted);display:flex;gap:4px;align-items:center}
#now{border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:10px}
#now .t{font-weight:600}#now .n{color:var(--muted);font-size:12.5px;margin-top:2px}
table{border-collapse:collapse;width:100%;font-size:12px;margin-top:6px}td,th{padding:3px 4px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:500}.v{font-weight:600;white-space:nowrap}.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
ol{padding-left:22px;margin:6px 0}li{margin:2px 0;cursor:pointer;color:var(--muted);font-size:12.5px}li.cur{color:var(--ink);font-weight:600}li:hover{color:var(--accent)}
.grp{font-size:11px;padding:0 5px;border-radius:5px;border:1px solid var(--line);margin-right:4px}
.legend{display:flex;gap:10px;font-size:12px;margin:6px 0 2px;flex-wrap:wrap}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}
h2{font-size:13.5px;margin:14px 0 4px}p.small{font-size:12px;color:var(--muted);margin:4px 0}
#hud{position:absolute;left:12px;bottom:12px;font-size:12px;color:var(--muted);background:color-mix(in srgb,var(--panel) 85%,transparent);padding:6px 9px;border-radius:8px;border:1px solid var(--line)}
@media (max-width:760px){#app{grid-template-columns:1fr;grid-template-rows:55% 45%}#side{order:2;border-right:0;border-top:1px solid var(--line)}}
</style></head><body><div id="app"><div id="side">
<h1>Leg assembly, step by step</h1>
<div class="sub" id="subt"></div>
<div class="controls"><button id="prev">&#9664; Step</button><button id="play">Play</button><button id="next">Step &#9654;</button>
<select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
<label><input type="checkbox" id="follow" checked>follow</label><label><input type="checkbox" id="tool" checked>driver</label></div>
<div id="now"><div class="t" id="ttl"></div><div class="n" id="note"></div><div id="scr"></div></div>
<div class="legend"><span><span class="dot" style="background:var(--ok)"></span>driver fits (60 mm blade)</span><span><span class="dot" style="background:var(--warn)"></span>needs another blade length</span><span><span class="dot" style="background:var(--bad)"></span>blocked</span></div>
<h2>Steps</h2><ol id="list"></ol>
<h2>Once the rest of the body is built</h2><div id="svc"></div>
<h2>How it was checked</h2>
<p class="small" id="how"></p>
</div><div id="view"><div id="hud">drag to turn, scroll to zoom, right-drag to pan</div></div></div>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {toCreasedNormals} from "three/addons/utils/BufferGeometryUtils.js";
const D = /*DATA*/;
const $ = id => document.getElementById(id);
$("subt").textContent = `crab-hd1910-hang, ${D.leg} leg: the thigh and the hip built on the bench, joined, hung on the bottom plate`;
const T = D.tool;
$("how").textContent = `Each part comes in along a path checked every 0.5 mm for collisions (FCL) against the parts of its own sub-assembly, the meshes shrunk ${T.shrink} mm so parts may slide on each other's faces. Each screw: the head's travel in, then a screwdriver blade ${T.blade_d} mm across and a handle ${T.handle_d} mm across (estimates for a precision Torx/Phillips driver) swept along its axis through the parts present. Blades of ${T.blades.join(", ")} mm considered. Each horn's M2.5 centre screw (one supplied per servo) is drawn from Feetech's size (head ${T.centre.head_d} x ${T.centre.head_h} mm, an estimate), the yokes' last, through their arms' centre holes (fitted first, its head catches the arm as the yoke slides on); the CAD does not model it. The rear discs come on the servos, already screwed. The bottom plate is shown only round this hip.`;
const view = $("view");
const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
scene.background = new THREE.Color(dark ? 0x3a3c42 : 0xe9e8e3);   // mid tones: the servos are near black
const camera = new THREE.PerspectiveCamera(35, 1, 1, 5000); camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x666655, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(200, -300, 400); scene.add(sun);
const fill = new THREE.DirectionalLight(0xffffff, 0.5); fill.position.set(-300, 200, -100); scene.add(fill);
function dec(b64, T) { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); }
const meshes = {};
for (const [k, p] of Object.entries(D.parts)) {
  const q = dec(p.v, Int16Array), pos = new Float32Array(q.length); for (let i = 0; i < q.length; i++) pos[i] = q[i] / D.q;
  let g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(dec(p.i, p.i32 ? Uint32Array : Uint16Array), 1));
  g = toCreasedNormals(g, Math.PI / 6);
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({color: new THREE.Color(...p.c), roughness: 0.7, metalness: 0.05, transparent: true}));
  m.visible = false; m.userData.key = k; scene.add(m); meshes[k] = m;
}
// the driver: blade and handle along +z from the screw's head
const css = getComputedStyle(document.documentElement);
const vcol = v => v === "ok" ? 0x2f8f4e : (v === "blocked" ? 0xc2372f : 0xb7791f);
const driver = new THREE.Group(); scene.add(driver);
const bladeM = new THREE.Mesh(new THREE.CylinderGeometry(T.blade_d / 2, T.blade_d / 2, 1, 20), new THREE.MeshStandardMaterial({color: 0xd8dde3, metalness: 0.5, roughness: 0.3}));
const handleM = new THREE.Mesh(new THREE.CylinderGeometry(T.handle_d / 2, T.handle_d / 2, T.handle_l, 28), new THREE.MeshStandardMaterial({color: 0x2f8f4e, roughness: 0.6, transparent: true, opacity: 0.8}));
bladeM.rotation.x = Math.PI / 2; handleM.rotation.x = Math.PI / 2; driver.add(bladeM, handleM); driver.visible = false;
// the timeline
const S = D.steps;
const MOVE = 1.6, SCREW = 1.3, HOLD = 0.7;
const dur = S.map(s => (s.moves.length ? MOVE : 0.3) + s.screws.length * SCREW + HOLD);
const start = []; let acc = 0; for (const d of dur) { start.push(acc); acc += d; } const TOTAL = acc;
const placedBy = {}; S.forEach((s, i) => { for (const mv of s.moves) for (const k of mv.parts) if (!(k in placedBy)) placedBy[k] = i; for (const sc of s.screws) placedBy[sc.part] = i; });
// where each part sits after each step (its final place + its sub-assembly's offset)
const after = []; { const cur = {}; S.forEach((s, i) => { for (const mv of s.moves) for (const k of mv.parts) cur[k] = mv.path[mv.path.length - 1]; for (const sc of s.screws) cur[sc.part] = sc.off; after.push({...cur}); }); }
function along(path, f) {
  const L = []; let tot = 0; for (let i = 1; i < path.length; i++) { const d = Math.hypot(...path[i].map((x, j) => x - path[i - 1][j])); L.push(d); tot += d; }
  if (tot < 1e-9) return path[path.length - 1];
  let d = f * tot; for (let i = 1; i < path.length; i++) { if (d <= L[i - 1] || i === path.length - 1) { const t = L[i - 1] ? Math.min(1, d / L[i - 1]) : 1; return path[i - 1].map((x, j) => x + (path[i][j] - x) * t); } d -= L[i - 1]; }
}
const ease = t => t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
let time = 0, playing = false, speed = 1, cur = -1;
function stepAt(t) { for (let i = S.length - 1; i >= 0; i--) if (t >= start[i]) return i; return 0; }
function setPose(t) {
  const i = stepAt(t), s = S[i], lt = t - start[i];
  const base = i > 0 ? after[i - 1] : {};
  for (const [k, m] of Object.entries(meshes)) {
    const pi = placedBy[k];
    m.visible = pi !== undefined && pi < i; m.material.opacity = 1; m.material.emissive?.setHex(0);
    if (m.visible) { const o = base[k]; m.position.set(o[0], o[1], o[2]); m.quaternion.identity(); }
  }
  // this step's moves
  const fm = s.moves.length ? Math.min(1, lt / MOVE) : 1;
  for (const mv of s.moves) for (const k of mv.parts) {
    const m = meshes[k]; if (!m) continue; m.visible = true;
    const p = mv.fade ? mv.path[mv.path.length - 1] : along(mv.path, ease(fm)); m.position.set(p[0], p[1], p[2]);
    if (mv.fade) m.material.opacity = Math.min(1, 0.15 + fm);
    m.material.emissive.setHex(mv.ok ? 0x1f4fa0 : 0xa02020);
  }
  // this step's screws, one after another
  driver.visible = false;
  const t0 = s.moves.length ? MOVE : 0.3;
  s.screws.forEach((sc, j) => {
    const m = meshes[sc.part]; if (!m) return;
    const a = new THREE.Vector3(...sc.axis), out = a.clone().negate();
    const ls = lt - t0 - j * SCREW; if (ls < 0) { m.visible = false; return; }
    m.visible = true; const f = Math.min(1, ls / (SCREW * 0.8)), back = (1 - ease(f)) * (sc.len + 10);
    // turned about its own axis through its head, and backed out along it: x' = q (x - head) + head + off + out back
    const head = new THREE.Vector3(...sc.head), q = new THREE.Quaternion().setFromAxisAngle(a, (1 - f) * 10);
    const pivot = head.clone().add(new THREE.Vector3(...sc.off));
    m.quaternion.copy(q);
    m.position.copy(head).sub(head.clone().applyQuaternion(q)).add(new THREE.Vector3(...sc.off)).add(out.clone().multiplyScalar(back));
    m.material.emissive.setHex(0x222222);
    if (ls < SCREW && $("tool").checked) {
      driver.visible = true;
      const blade = sc.verdict === "ok" ? 60 : Math.max(sc.need, 8);
      const tip = pivot.clone().add(out.clone().multiplyScalar(back));
      bladeM.scale.set(1, blade, 1); bladeM.position.set(0, 0, blade / 2); handleM.position.set(0, 0, blade + T.handle_l / 2);
      handleM.material.color.setHex(vcol(sc.verdict));
      driver.position.copy(tip); driver.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), out);
    }
  });
  if (i !== cur) { cur = i; showStep(i); }
}
const VIEW = new THREE.Vector3(0.9, -1.1, 0.7).normalize();
function side(a) {          // the view across a direction (a screw's axis, a path), nearest the default view, a little from above
  a = a.clone().normalize(); const d = VIEW.clone().sub(a.clone().multiplyScalar(VIEW.dot(a)));
  if (d.length() < 0.2) d.copy(new THREE.Vector3().crossVectors(a, new THREE.Vector3(0, 0, 1)));
  return d.normalize().add(new THREE.Vector3(0, 0, 0.35)).normalize();
}
function frameOn(i) {       // the whole sub-assembly being worked on, seen across the step's screw or path
  const s = S[i], box = new THREE.Box3(), pos = after[i];
  for (const k of s.frame) { const m = meshes[k]; if (!m || !pos[k]) continue; m.geometry.computeBoundingBox(); const b = m.geometry.boundingBox.clone(); b.translate(new THREE.Vector3(...pos[k])); box.union(b); }
  for (const mv of s.moves) for (const p of mv.path) box.expandByPoint(new THREE.Vector3(...p).add(box.getCenter(new THREE.Vector3()).sub(new THREE.Vector3(...mv.path[mv.path.length - 1]))));
  for (const sc of s.screws) { const h = new THREE.Vector3(...sc.head).add(new THREE.Vector3(...sc.off)); box.expandByPoint(h);
    box.expandByPoint(h.clone().add(new THREE.Vector3(...sc.axis).multiplyScalar(-(sc.verdict === "ok" ? 75 : sc.need + 15)))); }
  if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3()), R = Math.max(25, box.getSize(new THREE.Vector3()).length() / 2);
  const vf = THREE.MathUtils.degToRad(camera.fov), hf = 2 * Math.atan(Math.tan(vf / 2) * camera.aspect);
  const r = 1.08 * R / Math.sin(Math.min(vf, hf) / 2);           // the distance that fits the bounding sphere
  let dir = VIEW.clone();
  if (s.screws.length) dir = side(new THREE.Vector3(...s.screws[0].axis));
  else if (s.moves.length) { const p = s.moves[0].path, u = new THREE.Vector3(...p[p.length - 1]).sub(new THREE.Vector3(...p[0])); if (u.length() > 1) dir = side(u); }
  goal = {c, r, dir, t0: performance.now()};
}
let goal = null;
function fmt(x) { return x === null || x === undefined ? "-" : (x >= 200 ? "free" : x.toFixed(1)); }
function showStep(i) {
  const s = S[i];
  $("ttl").textContent = `${i + 1}. ${s.title}`;
  $("note").textContent = [s.note, ...s.moves.map(m => `Path: ${m.label}${m.ok ? ", clear" : ", BLOCKED"}`)].filter(Boolean).join(" · ");
  if (s.screws.length) {
    let h = `<table><tr><th>screw</th><th>driver</th><th>blade gets</th><th>blade &ge;</th><th>room</th></tr>`;
    for (const sc of s.screws) {
      const cls = sc.verdict === "ok" ? "ok" : (sc.verdict === "blocked" ? "bad" : "warn");
      h += `<tr><td>${sc.name.replace(D.leg + "_", "").replaceAll("_", " ")}<br><span style="color:var(--muted)">${sc.size}${sc.synthetic ? " (supplied)" : ""}</span></td><td class="v ${cls}">${sc.verdict}</td><td>${fmt(sc.reach)} mm${sc.by ? "<br>" + sc.by.join(", ") : ""}</td><td>${fmt(sc.need)} mm</td><td>${sc.room === null ? "-" : sc.room.toFixed(2) + " mm"}</td></tr>`;
    }
    $("scr").innerHTML = h + "</table>";
  } else $("scr").innerHTML = "";
  document.querySelectorAll("#list li").forEach((li, j) => li.classList.toggle("cur", j === i));
  if ($("follow").checked) frameOn(i);
}
S.forEach((s, i) => { const li = document.createElement("li"); li.innerHTML = `<span class="grp">${s.group}</span>${s.title}`; li.onclick = () => { time = start[i]; playing = false; $("play").textContent = "Play"; cur = -1; }; $("list").appendChild(li); });
$("svc").innerHTML = D.service.length ? `<table><tr><th>screw</th><th></th><th>stopped by</th></tr>` + D.service.map(s => `<tr><td>${s.name.replace(D.leg + "_", "").replaceAll("_", " ")}</td><td class="v bad">${s.verdict}</td><td>${s.reach} mm: ${(s.by || []).join(", ")}</td></tr>`).join("") + "</table><p class='small'>Every other screw can still be driven with the body built.</p>" : "<p class='small'>Every screw can still be driven.</p>";
{ const bad = D.replug.filter(r => !r.ok), pl = n => n.replace("plug_", "");
  $("svc").innerHTML += "<h2>Plugs, the leg built</h2>" + (bad.length ? "<table><tr><th>plug</th><th>straight out</th><th>then</th></tr>" + bad.map(r => `<tr><td>${pl(r.name)}</td><td>${r.pulls} mm, then meets ${(r.parts || []).map(p => p.filter(x => !x.includes(pl(r.name))).map(x => x.split("/")[1].replaceAll("_", " ")).join("")).join(", ")}</td><td class="v ${r.exit ? "ok" : "bad"}">${r.exit || "no way out of its gap sideways"}</td></tr>`).join("") + "</table>" : "") + `<p class='small'>${D.replug.length - bad.length} of ${D.replug.length} plugs pull straight out and go back in; a plug clears its pins once out ${6.6} mm.</p>`; }
$("play").onclick = () => { playing = !playing; if (time >= TOTAL) time = 0; $("play").textContent = playing ? "Pause" : "Play"; };
$("next").onclick = () => { const i = Math.min(S.length - 1, stepAt(time) + 1); time = start[i] + dur[i] - 0.01; playing = false; $("play").textContent = "Play"; };
$("prev").onclick = () => { const i = Math.max(0, stepAt(time) - (time - start[stepAt(time)] < 0.3 ? 1 : 0)); time = start[i]; playing = false; $("play").textContent = "Play"; cur = -1; };
$("speed").onchange = e => speed = +e.target.value;
// first view: everything there will be
{ const box = new THREE.Box3(); const last = after[after.length - 1]; for (const [k, m] of Object.entries(meshes)) { m.geometry.computeBoundingBox(); const b = m.geometry.boundingBox.clone(); const o = last[k] || [0, 0, 0]; b.translate(new THREE.Vector3(...o)); box.union(b); }
  const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(c); camera.position.copy(c).add(new THREE.Vector3(0.9, -1.1, 0.7).normalize().multiplyScalar(r * 1.3)); }
function resize() { const w = view.clientWidth, h = view.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); }
addEventListener("resize", resize); resize();
let last = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (playing) { time += dt * speed; if (time >= TOTAL) { time = TOTAL - 0.001; playing = false; $("play").textContent = "Play"; } }
  setPose(time);
  if (goal && $("follow").checked && now - goal.t0 < 1400) {      // settle on the step, then leave the view to the user
    controls.target.lerp(goal.c, 0.12);
    camera.position.lerp(goal.c.clone().add(goal.dir.clone().multiplyScalar(goal.r)), 0.12);
  }
  controls.update(); renderer.render(scene, camera); requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
// for checking a moment without playing: jump there and draw it
window.__asm = {start, dur, S, seek(t) { time = t; setPose(time); if (goal) { controls.target.copy(goal.c); camera.position.copy(goal.c.clone().add(goal.dir.clone().multiplyScalar(goal.r))); } controls.update(); renderer.render(scene, camera); return cur; }};
</script></body></html>
"""


def run(leg):
    steps = build_steps(leg)
    res = {"leg": leg, "tool": {"blade_d": BLADE_D, "handle_d": HANDLE_D, "handle_l": HANDLE_L, "blades": BLADES,
                                "centre": CENTRE, "shrink": SHRINK},
           "steps": steps, "service": service(steps, leg)}
    for i, st in enumerate(steps):
        p = st.get("plan")
        print(f"{i + 1:2d}. [{st['group']}] {st['title']}" + (f"  (path: {p['label']})" if p and p["ok"] else ""))
        if p and not p["ok"]:
            for t in p["tried"]:
                print(f"      BLOCKED {t['label']}: {t['mm_from_place']} mm from its place, {t['parts']}")
        for s in st["screws"]:
            t = s["tool"]
            print(f"      {s['name']:34s} {t['verdict']:11s} blade gets {t['reach_mm']:5.1f}, must be >= "
                  f"{t['blade_at_least_mm']:4.1f}, room {t['room_round_blade_mm']}"
                  + ("" if t["head_out"] else f"  HEAD HAS NO STRAIGHT WAY IN: {t['head_stopped_by']}"))
    print("with the rest of the body built (shell off), not reachable:")
    for s in res["service"]:
        if "tool" in s and s["tool"]["verdict"] != "ok":
            t = s["tool"]
            print(f"      {s['name']:34s} {t['verdict']}: the blade gets {t['reach_mm']} mm, {t['reach_stopped_by']}")
        elif "tool" in s and not s["tool"]["head_out"]:
            print(f"      {s['name']:34s} turns, but its head cannot come out straight: {s['tool']['head_stopped_by']}")
        elif s.get("plug") and not s["ok"]:
            print(f"      plug {s['name']}: pulls {s['pulls_mm']} mm straight out, then meets {s['parts']}; "
                  f"{s['exit'] or 'no way out of its gap sideways'}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"leg_{leg}.json").write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    page(leg, json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    D.update(design("--reload" in sys.argv))
    m, sh = load_meshes()
    MESH.update(m)
    SHIFT = sh
    FAST.update({f["name"]: f for f in D["fasteners"]})
    for leg in args or ["LM", "LR"]:
        run(leg)
