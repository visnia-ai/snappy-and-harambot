"""Check 2, motion: move each joint through its whole range and make sure no moving part touches another part.

Each joint is swept through STEPS positions across its range, the rest of the robot held at the standing pose, and every
part the joint carries is tested against every part it does not carry:
- broadphase, once per sweep: each moving part's box, swept over the whole range (its box at every position, grown by
  the most any point of it strays from the chord between two neighbouring positions: rho (1 - cos(step / 2))), against
  each fixed part's box at the standing pose. A pair whose boxes never meet is done.
- conservative advancement: where a pair is apart, FCL's exact distance d between the two meshes, and the fastest any
  point of the moving part travels (rho mm per rad: its farthest vertex from the joint's axis), prove the pair apart for
  the next d / rho rad. Positions inside that are not tested, and the gap between two positions is proven clear the same
  way, so a part thin enough to slip between two positions is still found ("thin contacts").
- exact FCL collision at every position not proven clear: the same test, at the same positions, as testing them all.
So the positions that make parts touch are exactly those that testing every position finds, and the gaps between them
are searched too: proven clear where the parts stay apart by more than rho x 1/FINE of a gap, and where they pass closer
than that, tested at FINE times the positions' density (each such step counted in the summary as "close"; a gap left
after MAX_STEPS advances is counted as "unproven_gaps", never as clear).
Parts of one rigid link are assembled together and never tested against each other. Also reported: contacts already
present at the standing pose, and for each joint the widest range around the standing pose that stays clear.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import fcl
import numpy as np
import trimesh

from .common import Finding, Result, at

STEPS = 240
EPS = 1e-3          # mm: two parts this close are tested for touching there
FINE = 8            # a gap between two positions the distance cannot prove clear (the parts pass within rho x a
#                     FINE-th of it of each other) is sampled at FINE times the positions' density instead
MAX_STEPS = 64      # advances from one position before the rest of the way to the next is left to that position


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    origin: tuple            # in the parent link's frame, mm
    axis: tuple
    range: tuple             # the range the joint is allowed to use, rad


def rot(axis, q) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(q, axis)


def _transform(T: np.ndarray) -> fcl.Transform:
    return fcl.Transform(T[:3, :3], T[:3, 3])


def _mesh_id(mesh) -> str:
    import hashlib

    h = hashlib.sha1(np.ascontiguousarray(mesh.vertices, float).tobytes())
    h.update(np.ascontiguousarray(mesh.faces, np.int64).tobytes())
    return h.hexdigest()


def _pair_key(*xs) -> str:
    """A pair's sweep, by everything it depends on: both meshes, where the fixed one stands, where the moving one is at
    each position, the axis it turns about, and this module's numbers (STEPS aside, the positions themselves)."""
    import hashlib

    h = hashlib.sha1(f"{EPS!r}/{FINE}/{MAX_STEPS}".encode())
    for x in xs:
        h.update(np.ascontiguousarray(x, float).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
        h.update(b"|")
    return h.hexdigest()


class Robot:
    def __init__(self, root: str, joints: list[Joint], parts: dict[str, list[tuple[str, trimesh.Trimesh]]]):
        self.root, self.joints = root, {j.name: j for j in joints}
        self.by_child = {j.child: j for j in joints}
        self.links = [root] + [j.child for j in joints]
        self.items = []                                      # (link, part name, fcl object, local box corners)
        self.verts = []                                      # each item's mesh vertices, in its link's frame
        self.ids = []                                        # each item's mesh, as a content hash
        for link in self.links:
            for name, mesh in parts.get(link, []):
                bvh = fcl.BVHModel()
                bvh.beginModel(len(mesh.vertices), len(mesh.faces))
                bvh.addSubModel(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
                bvh.endModel()
                lo, hi = mesh.bounds
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                self.items.append((link, name, fcl.CollisionObject(bvh, fcl.Transform()), corners))
                self.verts.append(np.asarray(mesh.vertices, float))
                self.ids.append(_mesh_id(mesh))
        self.link_of = np.array([self.links.index(i[0]) for i in self.items], int)
        self.allowed: set = set()                            # frozensets of two part names meant to touch (a servo
        #                                                      case and its own horn, which turn against each other)
        self.memo = None                                     # optional (get, put) of one pair's sweep, by key (str):
        #                                                      checks.run keeps them, so a changed part re-sweeps only
        #                                                      the pairs it is in

    def with_ranges(self, ranges: dict) -> "Robot":
        """The same robot (the same parts, not rebuilt) with other joint ranges: joint -> (lo, hi)."""
        r = Robot.__new__(Robot)
        r.__dict__.update(self.__dict__)
        r.joints = {n: Joint(j.name, j.parent, j.child, j.origin, j.axis, tuple(ranges.get(n, j.range)))
                    for n, j in self.joints.items()}
        r.by_child = {j.child: j for j in r.joints.values()}
        return r

    def transforms(self, q: dict) -> dict[str, np.ndarray]:
        T = {self.root: np.eye(4)}
        for link in self.links[1:]:
            j = self.by_child[link]
            A = rot(j.axis, q.get(j.name, 0.0))
            A[:3, 3] = j.origin
            T[link] = T[j.parent] @ A
        return T

    def moved(self, T0: dict, pose: dict, links: set[str]) -> dict[str, np.ndarray]:
        """transforms(pose) where only `links` (a subtree) differ from T0: only they are worked out again, by the same
        operations, so the numbers are the same as transforms() gives."""
        T = dict(T0)
        for link in self.links[1:]:
            if link in links:
                j = self.by_child[link]
                A = rot(j.axis, pose.get(j.name, 0.0))
                A[:3, 3] = j.origin
                T[link] = T[j.parent] @ A
        return T

    def subtree(self, link: str) -> set[str]:
        out, todo = {link}, [link]
        while todo:
            n = todo.pop()
            for j in self.joints.values():
                if j.parent == n and j.child not in out:
                    out.add(j.child)
                    todo.append(j.child)
        return out

    def key(self, k: int) -> str:
        return f"{self.items[k][0]}/{self.items[k][1]}"

    def _allowed(self, a: int, b: int) -> bool:
        return bool(self.allowed) and frozenset((self.items[a][1], self.items[b][1])) in self.allowed

    def contacts(self, q: dict, moving: set[str] | None = None) -> list[tuple[str, str]]:
        """Pairs of parts touching at pose q (with `moving`, only a moving part against a fixed one)."""
        T = self.transforms(q)
        boxes = np.empty((len(self.items), 2, 3))
        for k, (link, _, obj, corners) in enumerate(self.items):
            Tk = T[link]
            w = corners @ Tk[:3, :3].T + Tk[:3, 3]
            boxes[k] = w.min(0), w.max(0)
            obj.setTransform(_transform(Tk))
        lo, hi = boxes[:, 0], boxes[:, 1]
        overlap = (lo[:, None] <= hi[None]).all(-1) & (lo[None] <= hi[:, None]).all(-1)
        same = self.link_of[:, None] == self.link_of[None]
        cand = overlap & ~same
        if moving is not None:
            m = np.array([i[0] in moving for i in self.items])
            cand &= m[:, None] & ~m[None]
        else:
            cand &= np.triu(np.ones_like(cand), 1).astype(bool)
        out = []
        for a, b in zip(*np.nonzero(cand)):
            if self._allowed(a, b):
                continue
            if fcl.collide(self.items[a][2], self.items[b][2], fcl.CollisionRequest(), fcl.CollisionResult()):
                out.append((self.key(a), self.key(b)))
        return out

    def contact_point(self, a: int, b: int, T: dict) -> tuple[str, tuple] | tuple[None, None]:
        """(link of part a, a point where a and b touch in that link's frame) with the links placed by T, or Nones."""
        oa, ob = self.items[a][2], self.items[b][2]
        oa.setTransform(_transform(T[self.items[a][0]]))
        ob.setTransform(_transform(T[self.items[b][0]]))
        res = fcl.CollisionResult()
        fcl.collide(oa, ob, fcl.CollisionRequest(num_max_contacts=100, enable_contact=True), res)
        if not res.contacts:
            return None, None
        Ta = T[self.items[a][0]]
        # FCL's contact points between meshes are rough (often a corner of a triangle that crosses the other mesh): the
        # middle of up to 100 of them marks the place
        p = np.mean([np.asarray(c.pos, float) for c in res.contacts], axis=0)
        return self.items[a][0], tuple(float(v) for v in Ta[:3, :3].T @ (p - Ta[:3, 3]))

    def sweep(self, j: Joint, home: dict, qs: np.ndarray, moving: set[str]) -> tuple[list, list, dict]:
        """Joint j through the positions qs, the rest at `home`: (per position, the (moving item, fixed item) index
        pairs touching there, in item order; the thin contacts, (gap index i, q, a, b) for a pair touching between
        qs[i] and qs[i + 1] but at neither; numbers about the sweep)."""
        n = len(qs)
        T0 = self.transforms(home)
        Ts = [self.moved(T0, {**home, j.name: float(q)}, moving) for q in qs]
        qh = float(home.get(j.name, 0.0))
        Tp = T0[j.parent]
        axis = Tp[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))
        point = Tp[:3, :3] @ np.asarray(j.origin, float) + Tp[:3, 3]
        mov = [k for k, it in enumerate(self.items) if it[0] in moving]
        fixed = [k for k, it in enumerate(self.items) if it[0] not in moving]
        stats = {"pairs": 0, "collide": 0, "distance": 0, "thin": 0, "close": 0, "unproven_gaps": 0, "memo": 0}
        hits: list[list] = [[] for _ in range(n)]
        thin: list = []
        if not mov or not fixed:
            return hits, thin, stats

        def off_axis(P):                                     # distance of world points from the joint's axis
            v = P - point
            return np.linalg.norm(v - np.outer(v @ axis, axis), axis=1)

        # the fixed parts, placed once; their boxes at the standing pose
        sbox = {}
        for k in fixed:
            Tk = T0[self.items[k][0]]
            self.items[k][2].setTransform(_transform(Tk))
            w = self.items[k][3] @ Tk[:3, :3].T + Tk[:3, 3]
            sbox[k] = (w.min(0), w.max(0))
        step = float(np.max(np.abs(np.diff(qs)))) if n > 1 else 0.0
        S = np.array([sbox[k] for k in fixed])                # (fixed, 2, 3)
        pairs = []
        for k in mov:
            link, corners = self.items[k][0], self.items[k][3]
            W = np.array([corners @ T[link][:3, :3].T + T[link][:3, 3] for T in Ts])       # (n, 8, 3)
            home_w = self.verts[k] @ T0[link][:3, :3].T + T0[link][:3, 3]
            rho = float(off_axis(home_w).max()) if len(home_w) else 0.0
            grow = float(off_axis(W[0]).max()) * (1 - np.cos(step / 2)) + 1e-9
            lo, hi = W.reshape(-1, 3).min(0) - grow, W.reshape(-1, 3).max(0) + grow
            meet = (S[:, 0] <= hi).all(1) & (S[:, 1] >= lo).all(1)
            for s in np.array(fixed)[meet]:
                if not self._allowed(k, s):
                    pairs.append((k, int(s), rho, W))
        stats["pairs"] = len(pairs)
        moving_T = {}                                        # the moving link's transform at every position
        for k, s, rho, W in pairs:
            key = None
            if self.memo is not None:
                link = self.items[k][0]
                if link not in moving_T:
                    moving_T[link] = np.array([T[link] for T in Ts])
                key = _pair_key(self.ids[k], self.ids[s], T0[self.items[s][0]], moving_T[link], axis, point, qh, qs)
                hit = self.memo[0](key)
            if key is not None and hit is not None:
                contact, gaps, mine = hit
                stats["memo"] += 1
            else:
                mine = {"collide": 0, "distance": 0, "close": 0, "unproven_gaps": 0}
                contact, gaps = self._sweep_pair(k, s, qs, Ts, T0, W, sbox[s], rho, axis, point, qh, mine)
                if key is not None:
                    self.memo[1](key, (contact, gaps, mine))
            for n_ in mine:
                stats[n_] += mine[n_]
            for i in np.flatnonzero(contact):
                hits[i].append((k, s))
            thin += [(i, q, k, s) for i, q in gaps]
        for h in hits:
            h.sort()
        stats["thin"] = len(thin)
        return hits, thin, stats

    def _sweep_pair(self, k, s, qs, Ts, T0, W, box, rho, axis, point, qh, stats) -> tuple[np.ndarray, list]:
        """One moving part k against one fixed part s over the positions qs: (touching at each position, the thin
        contacts [(gap index, q)])."""
        oa, ob = self.items[k][2], self.items[s][2]
        link = self.items[k][0]
        n = len(qs)
        contact = np.zeros(n, bool)
        thin = []
        blo, bhi = box

        def collide(T) -> bool:
            stats["collide"] += 1
            oa.setTransform(_transform(T))
            return fcl.collide(oa, ob, fcl.CollisionRequest(), fcl.CollisionResult())

        def distance(T) -> float:
            stats["distance"] += 1
            oa.setTransform(_transform(T))
            return max(0.0, fcl.distance(oa, ob, fcl.DistanceRequest(), fcl.DistanceResult()))

        def at_q(q) -> np.ndarray:                          # the moving link between positions: turned about the axis
            R = trimesh.transformations.rotation_matrix(q - qh, axis, point)
            return R @ T0[link]

        g, pending = 0, None                                # g: the next position to test; pending: a contact in a gap
        while g < n:
            w = W[g]                                         # the box test before FCL, as for every pair
            touch = bool((w.min(0) <= bhi).all() and (blo <= w.max(0)).all()) and collide(Ts[g][link])
            contact[g] = touch
            if pending is not None:
                if not touch:                                # touching between two positions, at neither: thin
                    thin.append(pending)
                pending = None
            g += 1
            if touch or g == n:
                continue
            # advance from the free position qs[g - 1]: positions passed are proven clear, so is the gap up to q
            q, T, tries = float(qs[g - 1]), Ts[g - 1][link], 0
            fine = float(qs[g] - qs[g - 1]) / FINE
            while True:
                d = distance(T)
                if d <= EPS and q > qs[g - 1] and collide(T):
                    pending = (g - 1, q)                     # touching inside the gap; thin unless qs[g] touches too
                    break
                if rho <= 0:                                 # on the axis: it does not move
                    g = n
                    break
                if d / rho >= fine:                          # clear for d / rho: positions passed need no test
                    q_next = q + d / rho
                    if q_next >= qs[-1]:
                        g = n                                # clear to the end of the range
                        break
                    g = max(g, bisect.bisect_left(qs, q_next))
                else:                                        # passing close: the gap sampled FINE times finer
                    stats["close"] += 1
                    q_next = q + fine
                    if q_next >= qs[g]:                      # the next position is tested exactly
                        break
                q, T = q_next, at_q(q_next)
                tries += 1
                if tries > MAX_STEPS:
                    stats["unproven_gaps"] += 1
                    break
        return contact, thin


def check(robot: Robot, home: dict, steps: int = STEPS, joints: list[str] | None = None) -> Result:
    """Contacts at the standing pose, then each joint (or those named) through `steps` positions over its range."""
    res = Result("motion")
    at_home = robot.contacts(home)
    T_home = robot.transforms(home)
    index = {robot.key(k): k for k in range(len(robot.items))}
    for a, b in at_home:
        link, p = robot.contact_point(index[a], index[b], T_home)
        res.findings.append(Finding("motion", a, f"touches {b} at the standing pose", link=link, point=p))
    home_pairs = set(at_home)
    table = {}
    for j in robot.joints.values():
        if joints is not None and j.name not in joints:
            continue
        f, table[j.name] = sweep_joint(robot, j, home, steps, home_pairs)
        res.findings += f
    res.summary = table
    return res


def sweep_joint(robot: Robot, j: Joint, home: dict, steps: int, home_pairs: set) -> tuple[list[Finding], dict]:
    """One joint's findings and its row of the summary (see check)."""
    moving = robot.subtree(j.child)
    lo, hi = j.range
    qs = np.linspace(lo, hi, steps)
    pairs, gaps, stats = robot.sweep(j, home, qs, moving)
    key = robot.key

    def new(a, b):                                          # a contact that is not there at the standing pose already
        return (key(a), key(b)) not in home_pairs and (key(b), key(a)) not in home_pairs

    hits = [[(key(a), key(b)) for a, b in ps if new(a, b)] for ps in pairs]
    thin = [(i, q, a, b) for i, q, a, b in gaps if new(a, b)]
    in_gap = np.zeros(max(len(qs) - 1, 0), bool)
    for i, *_ in thin:
        in_gap[i] = True
    h = home.get(j.name, 0.0)
    i0 = int(np.argmin(np.abs(qs - h)))
    a = b = i0
    while a > 0 and not hits[a - 1] and not in_gap[a - 1]:
        a -= 1
    while b < len(qs) - 1 and not hits[b + 1] and not in_gap[b]:
        b += 1
    bad = [(float(q), c) for q, c in zip(qs, hits) if c]
    row = {"range": (round(lo, 3), round(hi, 3)), "clear": (round(float(qs[a]), 3), round(float(qs[b]), 3)),
           "positions": steps, "touching_positions": len(bad), "thin_contacts": len(thin),
           "pairs": stats["pairs"], "close": stats["close"], "unproven_gaps": stats["unproven_gaps"]}
    if robot.memo is not None:
        row["pairs_remembered"] = stats["memo"]
    out = []

    def where(q, ka, kb):                                   # the contact's link and point in that link's frame
        T = robot.transforms({**home, j.name: float(q)})
        return robot.contact_point(robot_index(robot, ka), robot_index(robot, kb), T)

    thin_note = ""
    if thin:
        i, q, ta, tb = min(thin, key=lambda x: (abs(x[1] - h), x[1]))
        thin_note = (f"{len(thin)} thin contacts between positions (parts that touch between two positions and at "
                     f"neither), nearest at {q:.3f}: {key(ta)} / {key(tb)}")
    if bad:
        first = min(bad, key=lambda x: abs(x[0] - h))
        link, p = where(first[0], *first[1][0])
        out.append(Finding("motion", j.name, f"{len(bad)} of {steps} positions in its range "
                           f"{lo:.2f}..{hi:.2f} rad make parts touch; clear only from {qs[a]:.2f} to "
                           f"{qs[b]:.2f}; nearest contact at {first[0]:.2f}: {first[1][0][0]} / {first[1][0][1]}"
                           + (f"; and {thin_note}" if thin else ""), value=len(bad), link=link, point=p))
    elif thin:
        i, q, ta, tb = min(thin, key=lambda x: (abs(x[1] - h), x[1]))
        link, p = where(q, key(ta), key(tb))
        out.append(Finding("motion", j.name, f"no position in its range {lo:.2f}..{hi:.2f} rad makes parts touch, "
                           f"but {thin_note}; clear only from {qs[a]:.2f} to {qs[b]:.2f}", value=len(thin),
                           link=link, point=p))
    return out, row


def robot_index(robot: Robot, key: str) -> int:
    return next(k for k in range(len(robot.items)) if robot.key(k) == key)


def interference(parts: dict[str, list[tuple[str, object, object]]], allowed: set | None = None,
                 min_mm3: float = 0.01) -> Result:
    """Parts fixed to one another must not overlap: touching is fine, sharing volume is not.

    parts: link -> [(name, mesh, solid)]. Pairs whose boxes do not overlap are skipped; pairs whose meshes
    touch are confirmed with an exact intersection of the solids. `allowed` holds (a, b) name pairs that
    are meant to overlap, such as a screw in its thread.
    """
    res = Result("interference")
    hits = 0
    for link, items in parts.items():
        objs = []
        for name, mesh, solid in items:
            bvh = fcl.BVHModel()
            bvh.beginModel(len(mesh.vertices), len(mesh.faces))
            bvh.addSubModel(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
            bvh.endModel()
            objs.append((name, mesh.bounds, fcl.CollisionObject(bvh, fcl.Transform()), solid))
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                (a, ba, oa, sa), (b, bb, ob, sb) = objs[i], objs[j]
                if (ba[1] < bb[0]).any() or (bb[1] < ba[0]).any():
                    continue
                if allowed and any(pair in allowed for pair in ((a, b), (b, a), (a, "*"), (b, "*"))):
                    continue
                if not fcl.collide(oa, ob, fcl.CollisionRequest(), fcl.CollisionResult()):
                    continue
                common, where = None, None
                try:
                    common = sa & sb
                    v = 0.0 if common is None else float(common.volume)   # None: build123d found nothing in common
                except Exception:
                    v = float("nan")
                if not v <= min_mm3:
                    hits += 1
                    try:                                    # the middle of the shared volume, in the link's frame
                        where = at(common.center())
                    except Exception:
                        pass
                    res.findings.append(Finding("interference", f"{link}/{a}", f"overlaps {link}/{b} by {v:.2f} mm3", value=v,
                                                link=link, point=where))
    res.summary = {"overlaps": hits}
    return res


def centre_of_mass(masses: dict, transforms: dict, feet: dict, gait_groups: list | None = None,
                   min_margin: float = 0.15) -> Result:
    """Where the robot's weight sits over its feet, standing and on each group of feet it walks on.

    masses: link -> (mass kg, centre of mass in the link frame, mm). feet: name -> (link, point in the link frame, mm).
    The stability margin is the distance from the centre of mass, seen from above, to the nearest edge of the
    polygon its feet make, as a share of that polygon's inscribed radius: 1 is dead centre, 0 is on the edge.
    It fails below `min_margin`, standing or on any gait group, and the offset from the centre is reported so
    the layout can be moved toward it.
    """
    from scipy.spatial import ConvexHull

    res = Result("centre of mass")
    M = sum(m for m, _ in masses.values())
    com = sum(m * (transforms[n][:3, :3] @ np.asarray(c, float) + transforms[n][:3, 3]) for n, (m, c) in masses.items()) / M
    pts = {k: transforms[link][:3, :3] @ np.asarray(p, float) + transforms[link][:3, 3] for k, (link, p) in feet.items()}

    def margin(names):
        xy = np.array([pts[k][:2] for k in names])
        hull = ConvexHull(xy)
        eq = hull.equations                                 # a x + b y + c <= 0 inside, (a, b) unit
        dist = -(eq[:, :2] @ com[:2] + eq[:, 2])            # positive inside
        centre = xy[hull.vertices].mean(0)
        inscribed = float(np.min(-(eq[:, :2] @ centre + eq[:, 2])))
        return float(dist.min()), float(dist.min() / inscribed) if inscribed > 0 else 0.0, centre

    table = {}
    groups = [("standing", list(feet))] + [(f"walking on {', '.join(g)}", g) for g in (gait_groups or [])]
    for label, names in groups:
        mm, share, centre = margin(names)
        table[label] = {"margin_mm": round(mm, 1), "margin_share": round(share, 2),
                        "offset_from_centre_mm": [round(float(v), 1) for v in com[:2] - centre]}
        if share < min_margin:
            res.findings.append(Finding("centre of mass", label, f"centre of mass is {mm:.1f} mm inside the edge of the "
                                        f"support ({share:.0%} of the way to its centre; needs {min_margin:.0%}); it sits "
                                        f"{com[0] - centre[0]:+.1f} mm forward, {com[1] - centre[1]:+.1f} mm left of the centre",
                                        value=share, point=com, frame="world"))
    res.summary = {"mass_kg": round(M, 3), "com_mm": [round(float(v), 1) for v in com],
                   "height_mm": round(float(com[2] - min(p[2] for p in pts.values())), 1), "support": table}
    return res
