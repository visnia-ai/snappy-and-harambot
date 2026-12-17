"""Check 12, cables: every connector is plugged, no cable is bent tighter than it may be, and each harness is reported.

A design models its cables as checks.design.Cable pieces (runs, splices, plugs; see design.py) and names the parts
that take a plug (`sockets`: part key -> what goes in, e.g. "TTL bus"). The check:
- every socket has a plug in it (a Cable of kind "plug" naming that part in `plugs`);
- every run's centreline bends no tighter than FIXED_K x its diameter where it is fixed (stranded wire, bent once at
  assembly), or FLEX_K x where it flexes with a joint (bend radius measured on the centreline: the circle through
  each three neighbouring points of it, or the radius the CAD recorded when it gives no points);
- per harness, as numbers to watch: length, runs, the runs that flex, the joints it crosses (from the links its
  pieces ride on), splices, plugs, and the holes cut for it (bores whose reason starts with "cable" and names it);
- every closed opening a run passes through in a printed part of its own link lets the harness's plug through
  (CLAUDE.md: "any opening a cable passes through during assembly passes its largest connector, or the design says
  how the cable goes in"): at each place a run comes near a part, the part is cut across the run; if the run lies in a
  void the cut closes all round (within OPEN_REACH), the void must fit the plug's leading face at some angle. A slit
  or notch open to the part's edge passes (the cable is laid in from the side); so does an opening the design
  records an assembly note for (`cable_entries`, reported instead).
A design with no cable model gets a warning, not a pass. (After Mico's check_cables and cables.py.)
"""

from __future__ import annotations

import numpy as np

from .common import Finding, Result

FIXED_K, FLEX_K = 1.0, 4.0
ROUNDING = 0.1                 # mm: slack for the sampling of a bend (Mico's route corners are rounded to 0.1 mm)


def bend_radius(points) -> float:
    """Smallest radius of the circle through three neighbouring points of a centreline (inf for a straight line)."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return float("inf")
    a, b, c = P[:-2], P[1:-1], P[2:]
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)          # twice the triangle's area
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ab * bc * ca / (2 * area2)
    r = np.where(area2 > 1e-12 * np.maximum(ab * bc, 1e-12), r, np.inf)
    # a point doubled (zero-length step) says nothing about the bend
    r = np.where((ab > 1e-9) & (bc > 1e-9), r, np.inf)
    return float(r.min()) if len(r) else float("inf")


def tightest(points) -> tuple | None:
    """The centreline point where it bends tightest (the middle of the three bend_radius() finds), or None."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return None
    a, b, c = P[:-2], P[1:-1], P[2:]
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ab * bc * ca / (2 * area2)
    r = np.where((area2 > 1e-12 * np.maximum(ab * bc, 1e-12)) & (ab > 1e-9) & (bc > 1e-9), r, np.inf)
    return tuple(float(v) for v in b[int(np.argmin(r))]) if np.isfinite(r).any() else None


def path_length(points) -> float:
    P = np.asarray(points, float)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


NEAR = 6.0                     # mm: a run this close to a part is looked at for an opening round it
OPEN_REACH = 40.0              # mm: a void the cut does not close within this of the run counts as open (or wide)
RAYS = 36                      # directions round the run in each cut
PLUG_CLEAR = 0.4               # mm: the plug's face needs this much more than its size to go through


def resample(points, step: float = 1.0):
    """A centreline at `step` mm, with its unit tangents: (Q, T), numpy throughout."""
    P = np.asarray(points, float)
    if len(P) < 2:
        return P, np.zeros_like(P)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-9]
    P = P[keep]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if len(P) < 2:
        return P, np.zeros_like(P)
    t = np.r_[np.arange(0.0, s[-1], step), s[-1]]
    Q = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], axis=1)
    T = np.gradient(Q, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    return Q, T


def cut_across(mesh, p, t, reach: float = OPEN_REACH, rays: int = RAYS):
    """The part `mesh` cut by the plane through p normal to t: from p, the distance to the cut's outline in `rays`
    directions in that plane (inf where none within `reach`), and whether p lies in the part's material."""
    import trimesh

    segs = trimesh.intersections.mesh_plane(mesh, plane_normal=t, plane_origin=p)
    if len(segs) == 0:
        return np.full(rays, np.inf), False
    u = np.cross(t, [1.0, 0, 0] if abs(t[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(t, u)
    rel = segs - p
    A = np.stack([rel[:, 0] @ u, rel[:, 0] @ v], axis=1)            # (m, 2) segment ends in the plane
    E = np.stack([rel[:, 1] @ u, rel[:, 1] @ v], axis=1) - A
    th = np.arange(rays) * (2 * np.pi / rays)
    D = np.stack([np.cos(th), np.sin(th)], axis=1)                  # (k, 2) ray directions
    cr = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]  # noqa: E731
    den = cr(D[:, None, :], E[None, :, :])                          # (k, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_ = cr(A[None, :, :], E[None, :, :]) / den                  # along the ray
        lam = cr(A[None, :, :], D[:, None, :]) / den                # along the segment
    hit = (np.abs(den) > 1e-12) & (s_ > 1e-6) & (lam >= -1e-9) & (lam <= 1 + 1e-9)
    # in material: an odd number of crossings to infinity, along a direction off the mesh's usual angles (a ray
    # through a vertex two cut segments share counted it twice)
    g = np.array([np.cos(0.3771), np.sin(0.3771)])
    dg = cr(g[None, :], E)
    with np.errstate(divide="ignore", invalid="ignore"):
        sg, lg = cr(A, E) / dg, cr(A, np.broadcast_to(g, A.shape)) / dg
    inside = bool(((np.abs(dg) > 1e-12) & (sg > 1e-6) & (lg > 0) & (lg < 1)).sum() % 2)
    d = np.where(hit, s_, np.inf).min(axis=1)
    d[d > reach] = np.inf
    return d, inside


def void_round(mesh, p, t, basis=None):
    """The opening the run lies in where the part is cut across it at p (plane normal t): (outline, islands) as 2D
    loops in that plane (p at the origin), or None when p is outside the part's outline (the run passes beside it, or
    through a slit open to its edge) or in its material."""
    from matplotlib.path import Path as MPath

    sec = mesh.section(plane_origin=p, plane_normal=t)
    if sec is None:
        return None
    u, v = basis if basis is not None else _basis(t)
    loops = []
    for L in sec.discrete:
        if len(L) < 4 or np.linalg.norm(L[0] - L[-1]) > 1e-3:
            continue                                                   # an open path: not a loop
        rel = L - p
        loops.append(np.stack([rel @ u, rel @ v], axis=1))
    if not loops:
        return None
    paths = [MPath(L) for L in loops]
    holds = [k for k, P_ in enumerate(paths) if P_.contains_point((0.0, 0.0))]
    if len(holds) % 2 == 1 or not holds:
        return None                                                    # in material, or outside the part's outline
    area = lambda L: abs(0.5 * np.sum(L[:-1, 0] * L[1:, 1] - L[1:, 0] * L[:-1, 1]))   # noqa: E731
    k0 = min(holds, key=lambda k: area(loops[k]))                      # the opening's own outline
    islands = [loops[k] for k in range(len(loops)) if k not in holds and paths[k0].contains_point(loops[k][0])]
    return loops[k0], islands


def _basis(t):
    u = np.cross(t, [1.0, 0, 0] if abs(t[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(t, u)


def plug_fits(outline, islands, size, clear: float = PLUG_CLEAR) -> bool:
    """Whether a w x h face fits somewhere in the opening (outline minus islands), at some angle."""
    from matplotlib.path import Path as MPath

    hw, hh = (size[0] + clear) / 2, (size[1] + clear) / 2
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    if (hi - lo).min() < 2 * min(hw, hh):
        return False
    step = max(0.6, float((hi - lo).max()) / 60)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    C = np.stack([gx.ravel(), gy.ravel()], axis=1)
    # with its middle and the points along its main axis (a grid misses a narrow slot's centreline)
    mid = outline.mean(axis=0)
    ax0 = np.linalg.svd(outline - mid, full_matrices=False)[2][0]
    C = np.vstack([C, mid + np.outer(np.arange(-40, 41) * (step / 2), ax0)])
    out_p, isl_p = MPath(outline), [MPath(I) for I in islands]
    C = C[out_p.contains_points(C)]
    if not len(C):
        return False
    # the room round each centre: its distance to the outline's and islands' edges (numpy, all edges at once)
    E = np.concatenate([np.stack([L[:-1], L[1:]], axis=1) for L in [outline] + list(islands)])   # (m, 2, 2)
    a, d = E[:, 0], E[:, 1] - E[:, 0]
    tt = np.clip(np.einsum("cmk,mk->cm", C[:, None, :] - a[None], d) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    room = np.linalg.norm(C[:, None, :] - (a[None] + tt[..., None] * d[None]), axis=2).min(axis=1)
    if room.max() >= np.hypot(hw, hh):
        return True                                                    # a circle round the whole face fits
    C = C[room >= min(hw, hh)][:1500]                                  # only centres with room for its short side
    f = np.linspace(-1, 1, 5)
    edge = np.concatenate([np.stack([f * hw, np.full(5, hh)], 1), np.stack([f * hw, np.full(5, -hh)], 1),
                           np.stack([np.full(5, hw), f * hh], 1), np.stack([np.full(5, -hw), f * hh], 1)])
    # the angles tried: every 5 deg, and the opening's own: its principal axis and its outline's straight edges'
    # directions (a slot at 39.3 deg takes the plug only along it)
    X = outline - outline.mean(axis=0)
    ax = np.linalg.svd(X, full_matrices=False)[2][0]
    seg = np.diff(outline, axis=0)
    long_ = seg[np.linalg.norm(seg, axis=1) > 0.5]
    own = [np.arctan2(ax[1], ax[0])] + list(np.arctan2(long_[:, 1], long_[:, 0]))
    angs = np.unique(np.round(np.r_[np.radians(np.arange(0, 180, 5.0)), np.mod(own, np.pi)], 3))
    for ang in angs:
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        pts = (C[:, None, :] + (edge @ R.T)[None]).reshape(-1, 2)
        ok = out_p.contains_points(pts)
        for I in isl_p:
            ok &= ~I.contains_points(pts)
        if ok.reshape(len(C), -1).all(axis=1).any():
            return True
    return False


def plug_size(plug, mesh=None):
    """The smallest opening a plug goes through: its `passes`, else its part's two smallest extents (oriented box)."""
    if getattr(plug, "passes", None):
        return tuple(float(v) for v in plug.passes)
    if mesh is not None and len(mesh.faces):
        e = np.sort(mesh.bounding_box_oriented.primitive.extents)
        return float(e[0]), float(e[1])
    return None


def openings(cables, meshes: dict, sizes: dict, entries: dict | None = None, step: float = 1.0) -> list:
    """[(run, harness, part, point, (narrowest, widest) mm, plug size, noted)]: the closed openings in printed parts
    that a run passes through and its harness's plug cannot. meshes: part key "link/part" -> mesh in the link's frame
    (the printed parts); sizes: harness -> its smallest plug's (w, h)."""
    out, seen = [], set()
    by_link = {}
    for key, m in meshes.items():
        by_link.setdefault(key.split("/")[0], []).append((key, m))
    for c in cables:
        if c.kind != "run" or c.points is None or len(c.points) < 2 or c.harness not in sizes:
            continue
        Q, T = resample(c.points, step)
        for key, m in by_link.get(c.link, []):
            lo, hi = m.bounds[0] - NEAR, m.bounds[1] + NEAR
            idx = np.flatnonzero(((Q >= lo) & (Q <= hi)).all(axis=1))
            if not len(idx):
                continue
            import trimesh

            _, dist, _ = trimesh.proximity.closest_point(m, Q[idx])
            near = idx[dist < NEAR]
            if not len(near):
                continue
            groups = np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)  # each stretch of the run near the part
            for g in groups:
                worst = None
                for i in (g if len(g) <= 7 else g[np.linspace(0, len(g) - 1, 7).astype(int)]):
                    d, inside = cut_across(m, Q[i], T[i])
                    if inside or not np.isfinite(d).all():
                        continue                                       # in the part (a clash: the clash checks), or open
                    vr = void_round(m, Q[i], T[i])
                    if vr is None:
                        continue                                       # open to an edge
                    # the plug may go through square to the part rather than along the run: the cut across the run,
                    # then cuts along the link's axes (a plate's own plane)
                    fit = plug_fits(vr[0], vr[1], sizes[c.harness])
                    for ax in np.eye(3):
                        if fit or abs(ax @ T[i]) < 0.5:
                            continue
                        va = void_round(m, Q[i], ax)
                        fit = va is not None and plug_fits(va[0], va[1], sizes[c.harness])
                    if fit:
                        continue                                       # the plug goes through it
                    w = d[: len(d) // 2] + d[len(d) // 2:]
                    if worst is None or w.min() < worst[1][0]:
                        worst = (Q[i], (float(w.min()), float(np.ptp(vr[0], axis=0).max())))
                if worst is None:
                    continue
                tag = (c.harness, key, tuple(np.round(worst[0] / 3.0).astype(int)))
                if tag in seen:
                    continue
                seen.add(tag)
                out.append((c.name, c.harness, key, tuple(float(v) for v in worst[0]), worst[1], sizes[c.harness],
                            (entries or {}).get(key)))
    return out


def _joints_between(links: set, parent: dict) -> list:
    """Joints on the tree paths that join a set of links: parent is link -> (parent link, joint) or None."""
    if len(links) < 2:
        return []

    def up(n):
        path = [n]
        while parent.get(n):
            n = parent[n][0]
            path.append(n)
        return path

    paths = {n: up(n) for n in links}                  # (the root has no parent: its path is itself)
    common = set.intersection(*(set(p) for p in paths.values()))
    top = next((n for n in next(iter(paths.values())) if n in common), None)   # the deepest link they share
    if top is None:                                     # the tree is not known (no parent given)
        return []
    out = []
    for p in paths.values():
        for n in p:
            if n == top:
                break
            out.append(parent[n][1])
    return sorted(set(out))


def check(cables: list | None, sockets: dict | None = None, bores: list | None = None, parent: dict | None = None,
          fixed_k: float = FIXED_K, flex_k: float = FLEX_K, meshes: dict | None = None, plug_meshes: dict | None = None,
          entries: dict | None = None) -> Result:
    """cables: checks.design.Cable pieces, or None when the design has no cable model. sockets: part key -> what
    must be plugged into it. bores: checks.design.Bore (or (part, tool, reason)) for the hole report. parent: link
    -> (parent link, joint), for the joints a harness crosses. meshes: the printed parts' meshes (part key -> mesh,
    link frame) for the openings the runs pass through (not looked at when None); plug_meshes: plug name -> its
    part's mesh, for a plug without `passes`; entries: part key -> how a cable goes into its closed opening."""
    res = Result("cables")
    if cables is None:
        res.findings.append(Finding("cables", "design", "no cable model: the connectors, bend radii and routes are "
                                    "not checked (checks.design.Cable)", "warn"))
        res.summary = {"harnesses": 0}
        return res
    plugged = {}
    for c in cables:
        if c.kind == "plug":
            for k in c.plugs:
                plugged.setdefault(k, []).append(c.name)
    for key, what in sorted((sockets or {}).items()):
        if key not in plugged:
            res.findings.append(Finding("cables", key, f"nothing plugged into it ({what})"))    # (the runner adds its link)
    harness = {}
    for c in cables:
        s = harness.setdefault(c.harness, {"length_mm": 0.0, "runs": 0, "flex": 0, "splices": 0, "plugs": 0,
                                           "links": set(), "min_bend_mm": float("inf")})
        s["links"].add(c.link)
        if c.kind == "plug":
            s["plugs"] += 1
            continue
        if c.kind == "splice":
            s["splices"] += 1
            continue
        s["runs"] += 1
        s["flex"] += bool(c.flex)
        if c.points is not None and len(c.points) >= 2:
            length, bend = path_length(c.points), bend_radius(c.points)
        else:
            length, bend = (c.length or 0.0), (c.bend_r if c.bend_r is not None else float("inf"))
        s["length_mm"] += length
        s["min_bend_mm"] = min(s["min_bend_mm"], bend)
        k = flex_k if c.flex else fixed_k
        if c.points is None and c.bend_r is None:
            res.findings.append(Finding("cables", c.name, "run has neither a centreline nor a recorded bend radius",
                                        "warn"))
        elif bend < k * c.diameter - ROUNDING:
            res.findings.append(Finding("cables", c.name, f"bend radius {bend:.1f} mm < {k:g} x its {c.diameter:g} mm "
                                        f"diameter ({'flexes with a joint' if c.flex else 'fixed'})", value=bend,
                                        link=c.link, point=tightest(c.points) if c.points is not None else None))
    holes = {}
    for b in bores or []:
        part, _, reason = (b.part, b.tool, b.reason) if hasattr(b, "reason") else b
        if reason.lower().startswith("cable"):
            holes.setdefault(part, []).append(reason.split(":", 1)[-1].strip())
    table = {}
    for h, s in sorted(harness.items()):
        crosses = _joints_between(s["links"], parent or {})
        cut = sum(1 for why in (w for ws in holes.values() for w in ws) if h.lower() in why.lower())
        table[h] = {"length_mm": round(s["length_mm"], 1), "runs": s["runs"], "flex_runs": s["flex"],
                    "joints_crossed": crosses, "splices": s["splices"], "plugs": s["plugs"],
                    "holes_naming_it": cut, "min_bend_mm": round(s["min_bend_mm"], 2) if np.isfinite(s["min_bend_mm"]) else None}
        res.findings.append(Finding("cables", h, f"{s['length_mm']:.0f} mm in {s['runs']} runs ({s['flex']} flex), "
                                    f"crosses {len(crosses)} joints{': ' + ', '.join(crosses) if crosses else ''}; "
                                    f"{s['plugs']} plugs, {s['splices']} splices", "info"))
    for part, why in sorted(holes.items()):
        res.findings.append(Finding("cables", part, f"{len(why)} holes cut for cables: " + "; ".join(why), "info"))
    if not harness:
        res.findings.append(Finding("cables", "design", "the cable model is empty: no cables modelled"))
    too_small = []
    if meshes is not None:
        sizes = {}
        for c in cables:
            if c.kind == "plug":
                sz = plug_size(c, (plug_meshes or {}).get(c.name))
                if sz is not None and (c.harness not in sizes or sz[0] * sz[1] < sizes[c.harness][0] * sizes[c.harness][1]):
                    sizes[c.harness] = sz
        for h in sorted(harness):
            if h not in sizes and harness[h]["runs"]:
                res.findings.append(Finding("cables", h, "no plug size known: its openings are not checked (a plug's "
                                            "`passes`, or a part named as the plug)", "warn"))
        too_small = openings(cables, meshes, sizes, entries)
        for run, h, part, pt, (w0, w1), sz, note in too_small:
            what = (f"{h}: the cable passes a closed opening in {part} {w0:.1f} to {w1:.1f} mm across, which its "
                    f"{sz[0]:g} x {sz[1]:g} mm plug cannot pass")
            if note:
                res.findings.append(Finding("cables", part, f"{what}; it goes in as the design says: {note}", "info",
                                            link=part.split("/")[0], point=pt))
            else:
                res.findings.append(Finding("cables", part, f"{what}: open it to an edge, make it plug-sized, or record "
                                            "how the cable goes in (cable_entries)", value=w0, link=part.split("/")[0],
                                            point=pt))
    res.summary = {"harnesses": table, "sockets": len(sockets or {}), "holes_for_cables": {k: len(v) for k, v in holes.items()},
                   "openings_too_small": [{"part": o[2], "harness": o[1], "across_mm": [round(o[4][0], 1), round(o[4][1], 1)],
                                           "noted": bool(o[6])} for o in too_small]}
    return res
