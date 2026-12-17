"""Run the design checks on one design and write a report.

    .venv/bin/python -m checks.run robots/crab-bot           # after the design's CAD has been rebuilt
    .venv/bin/python -m checks.run robots/crab-bot --quick   # without pictures
    .venv/bin/python -m checks.run robots/crab-bot --full    # also sweep every joint over its full mechanical range
    .venv/bin/python -m checks.run robots/crab-bot --only spec,motion     # just these (or --skip edges,pictures)
    .venv/bin/python -m checks.run robots/crab-bot --profile # also write a cProfile of the run, report.prof
    .venv/bin/python -m checks.run robots/crab-bot --rebuild # build the design afresh, not from the build cache
    .venv/bin/python -m checks.run robots/crab-bot --no-cache  # no caches at all: everything built and checked afresh
    .venv/bin/python -m checks.run robots/crab-bot --jobs 4  # worker processes (default: one per core, up to 8)

The design folder supplies `checks_config.py` with `inputs()` (see checks/design.py). Output goes to
the folder the design names, normally <design>/out*/checks/: report.md, report.json and pictures/.
report.json's timing_s holds every stage, from the checkers' self-tests, the CAD build and the meshing to each check,
and the run's total; its meshes say how many triangles each tessellation level made (or loaded); its cache what came
from the caches. The command exits 1 when a check it ran fails. Test the checkers first:
.venv/bin/python -m pytest checks/tests. The runner also proves each checker before it uses it (checks/selftests.py):
a checker that misses its known error is not run, and the report says FAIL.

Caches (checks/cache.py, under out*/checks/cache/): the design's build, kept until a file it depends on changes, and
each check's results, kept by the content of the parts it looked at, the checker's source and its other inputs; a run
after a change re-checks what the change touched. Per-part, per-link and per-joint work runs in worker processes.
"""

from __future__ import annotations

import argparse
import cProfile
import dataclasses
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from checks import (attachment, cache, cables, common, edges, fasteners, fits, geometry, holes, motion, pictures,
                    printability, printfiles, selftests, sources, spec)
from checks.common import Finding, Result, to_mesh
from checks.design import DesignInputs

ROOT = Path(__file__).resolve().parent.parent

# Every check, in the order a run makes them. motion-full sweeps each joint over its whole mechanical range: it is
# informational, not part of pass or fail, and costs as much as the motion check itself, so it runs only when asked.
CHECKS = ("spec", "spec-mjcf", "motion", "motion-full", "interference", "centre-of-mass", "geometry", "edges",
          "printability", "print-files", "fasteners", "holes", "fits", "attachment", "cables", "part-models", "pictures")
# the checker whose known error (checks/selftests.py) proves a check, where the names differ
GATE = {"motion-full": "motion", "centre-of-mass": "centre of mass", "part-models": "part models",
        "print-files": "print files"}
MIN_PARALLEL = 3                # fewer tasks than this run in this process: starting workers would cost more
COARSE = (0.1, 0.4)             # mm, rad: the meshes the motion and interference checks (and edge seats) use


def selected(quick: bool = False, full: bool = False, only=None, skip=()) -> list[str]:
    """The checks a run makes: `only` those if given, else all but motion-full; motion-full too with `full`; never
    the pictures with `quick`, nor any in `skip`."""
    unknown = sorted((set(only or ()) | set(skip)) - set(CHECKS))
    if unknown:
        raise ValueError(f"no check named {', '.join(unknown)}; the checks are {', '.join(CHECKS)}")
    want = set(only) if only else set(CHECKS) - {"motion-full"}
    if full:
        want.add("motion-full")
    if quick:
        want.discard("pictures")
    return [c for c in CHECKS if c in want and c not in skip]


def _why_not(c: str, quick: bool, full: bool, only, skip) -> str:
    if c in (skip or ()):
        return "--skip"
    if only:
        return "not in --only" if c not in only else "--quick"
    return {"motion-full": "only with --full", "pictures": "--quick"}.get(c, "not asked for")


def load(design_dir: Path, cached: bool = True, rebuild: bool = False, info: dict | None = None) -> DesignInputs:
    """The design's DesignInputs: from its build cache when nothing the last build depended on changed (checks/cache.py),
    else built by importing its checks_config and calling inputs(). info, if given, says which (and why)."""
    design_dir = Path(design_dir).resolve()
    if str(design_dir) not in sys.path:
        sys.path.insert(0, str(design_dir))

    def build():
        cfg_path = design_dir / "checks_config.py"
        spec_ = importlib.util.spec_from_file_location(f"checks_config_{design_dir.name.replace('-', '_')}", cfg_path)
        mod = importlib.util.module_from_spec(spec_)
        # compiled from the source, not through its .pyc: Python trusts a .pyc by the source's size and whole-second
        # mtime, so a config changed within a second to the same length (10 -> 11 mm) would run as it was before
        exec(compile(cfg_path.read_bytes(), str(cfg_path), "exec"), mod.__dict__)
        return mod.inputs()

    if not cached:
        return build()
    d, what = cache.load_build(design_dir, build, rebuild)
    if info is not None:
        info.update(what)
    return d


def _fuse(solids):
    fused = solids[0]
    for s in solids[1:]:
        fused = fused + s
    return fused


def printed_parts(d: DesignInputs, fuse=None) -> dict:
    """Each printed part once: parts in one print group are fused (by `fuse(solids)` if given); mirrored links are
    left to their originals."""
    out, groups = {}, {}
    for n in d.order:
        if d.mirrored_prefix and n.startswith(d.mirrored_prefix):
            continue
        for p in d.links[n].parts:
            if not p.printable:
                continue
            if p.group:
                groups.setdefault(f"{n}/{p.group}", []).append(p.solid)
            else:
                out[f"{n}/{p.name}"] = p.solid
    for key, solids in groups.items():
        out[key] = (fuse or _fuse)(solids)
    return out


def _triangles(meshes) -> str:
    meshes = [m for m in meshes if m is not None]
    return f"{len(meshes)} meshes, {sum(len(m.faces) for m in meshes) / 1000:,.0f}k tris"


# ------------------------------------------------------------------ work done per part, per link or per joint
# (module-level functions, so that worker processes can run them; each takes plain values and returns plain values)
def _walls(solid) -> dict:
    """geometry.walls(solid): the wall rays, measured once per B-rep and kept in the cache."""
    store = common.CACHE
    if store is None or store.folder is None:
        return geometry.walls(solid)
    key = store.key("walls", "geometry", cache.shape_hash(solid))
    w = store.get("walls", key)
    if w is None:
        w = geometry.walls(solid)
        store.put("walls", key, w)
    return w


def _geometry_part(name, solid, plane, printer, multi):
    return geometry.check_part(name, solid, plane, printer, multi, w=_walls(solid))


def _printability_part(name, solid, up, printer):
    return printability.check_part(name, solid, up, printer, geometry.thinnest(_walls(solid)))


def _edges_part(name, solid, allowed, bought, up, rule="strict"):
    return edges.check_part(name, solid, allowed, [to_mesh(s, *COARSE) for s in bought], up, rule=rule)


def _holes_part(key, solid, mine, reasons, tools, printed):
    return holes.check_part(key, solid, mine, reasons, tools, printed)


def _print_file(key, solid, path, up, printer):
    return printfiles.check_file(key, solid, path, up, printer, key.split("/")[0])


def _fasteners_link(parts, fs, printed, printer):
    missing = []
    r = fasteners.check(parts, fs, printed, printer, missing)
    return r.findings, r.summary, missing


def _fits_link(parts, fs, printer):
    r = fits.check(parts, fs, printer)
    return r.findings, r.summary


def _interference_link(link, items, allowed):
    r = motion.interference({link: [(name, to_mesh(s, *COARSE), s) for name, s in items]}, allowed)
    return r.findings, r.summary["overlaps"]


def _mjcf_gaps(body_mesh, solids):
    # the reference, finer than the MJCF: printed parts at 0.01 mm, bought ones (whose makers' models can be very
    # detailed) at 0.03 mm, still finer than the 0.05 mm the designs export them at
    import trimesh

    ref = trimesh.util.concatenate([to_mesh(s, 0.01, 0.05) if printed else to_mesh(s, 0.03, 0.2) for s, printed in solids])
    return spec.mesh_gaps(body_mesh, ref)


def _motion_joints(root, joints, meshes, allowed, home, steps, names, home_pairs):
    robot = motion.Robot(root, joints, meshes)
    robot.allowed = allowed
    robot.memo = _pair_memo(common.CACHE)
    return [motion.sweep_joint(robot, robot.joints[n], home, steps, home_pairs) for n in names]


def _pair_memo(store):
    """(get, put) of one moving part's sweep against one fixed part, in the result cache (motion.Robot.memo)."""
    if store is None or store.folder is None:
        return None
    return (lambda key: store.get("motion-pair", store.key("motion-pair", "motion", key)),
            lambda key, value: store.put("motion-pair", store.key("motion-pair", "motion", key), value))


def _work(fn, args, folder):
    """In a worker process: fn(*args) with the run's mesh cache, and the meshes it made (for the report)."""
    common.CACHE = cache.Store(folder) if folder else None
    common.MESH_LOG.clear()
    try:
        r = fn(*args)
    finally:
        cache._SHAPES.clear()                           # the shapes this task was sent, with their hashes
    return r, {k: dict(v) for k, v in common.MESH_LOG.items()}, (common.CACHE.stats if common.CACHE else {})


def _premesh(solid, tolerance, angular):
    to_mesh(solid, tolerance, angular)                  # into the cache, under the hash the shape was sent with


class Pool:
    """Runs tasks, (fn, args), in up to `jobs` worker processes (joblib's loky), or here when there are few."""

    def __init__(self, jobs: int, store: cache.Store):
        self.jobs, self.store = max(1, int(jobs)), store

    def map(self, tasks: list) -> list:
        if self.jobs <= 1 or len(tasks) < MIN_PARALLEL:
            return [fn(*args) for fn, args in tasks]
        from joblib import Parallel, delayed

        cache.register()                                    # build123d's shapes, pickled to the workers as B-reps
        folder = str(self.store.folder) if self.store.folder else None
        with cache.sending():                               # ... with the hashes this process knows them by
            done = Parallel(n_jobs=min(self.jobs, len(tasks)), backend="loky")(
                delayed(_work)(fn, args, folder) for fn, args in tasks)
        for _, log, stats in done:                          # the workers' meshes and cache use, counted as if here
            for k, v in log.items():
                mine = common.MESH_LOG.setdefault(k, {"meshes": 0, "cached": 0, "triangles": 0, "faces_left_out": 0,
                                                      "s": 0.0})
                for f, x in v.items():
                    mine[f] = mine.get(f, 0) + x
            for k, (h, m) in stats.items():
                s = self.store.stats.setdefault(k, [0, 0])
                s[0] += h
                s[1] += m
        return [r for r, _, _ in done]

    def premesh(self, items: list) -> int:
        """Mesh (solid, tolerance, angular) items into the mesh cache in the workers, largest first, where the cache
        lacks them: a stage that then meshes them one after another here loads them instead. Returns how many."""
        if self.store.folder is None or self.jobs <= 1:
            return 0
        todo = {}
        for s, t, a in items:
            key = self.store.key("mesh", "common", cache.shape_hash(s), float(t), float(a))
            if key not in todo and not self.store.has("mesh", key):
                todo[key] = (s, t, a)
        tasks = sorted(todo.values(), key=lambda x: -cache.shape_size(x[0]))
        self.map([(_premesh, x) for x in tasks])
        return len(tasks)

    def cached(self, kind: str, module: str, tasks: list) -> list:
        """[(key inputs, fn, args)] -> each fn(*args), from the cache where its key (kind, the checker module's source,
        the key inputs) was computed before; the rest computed (in parallel) and stored."""
        store = self.store
        keys = [store.key(kind, module, *inputs) if store.folder else None for inputs, _, _ in tasks]
        out = [store.get(kind, k) if k else None for k in keys]
        miss = [i for i, v in enumerate(out) if v is None]
        for i, v in zip(miss, self.map([(tasks[i][1], tasks[i][2]) for i in miss])):
            out[i] = v
            if keys[i]:
                store.put(kind, keys[i], v)
        return out

    def per_part(self, kind: str, module: str, tasks: dict) -> dict:
        """name -> (key inputs, fn, args) for a check of one part, fn(name, ...) -> (findings, row): name -> (findings,
        row). A part with the same B-rep and inputs as one checked before (under any name) gets that one's answer,
        relabelled with its own name."""
        names = list(tasks)
        got = self.cached(kind, module, [(tasks[n][0], _named, (n, tasks[n][1], tasks[n][2])) for n in names])
        return {n: (_relabel(f, was, n), row) for n, (was, f, row) in zip(names, got)}


def _named(name, fn, args):
    f, row = fn(name, *args)
    return name, f, row


def _relabel(findings: list, was: str, name: str) -> list:
    return [dataclasses.replace(f, part=name) if f.part == was and was != name else f for f in findings]


def default_jobs() -> int:
    return int(os.environ.get("CHECKS_JOBS") or min(8, os.cpu_count() or 1))


def _gate(name: str, store: cache.Store) -> tuple[bool, str]:
    """selftests.run_one(name), kept in the cache while the self-tests and every checker they use are unchanged (a
    gate replaced at run time, as the tests do, is always run)."""
    fn = selftests.GATES.get(name)
    if fn is None or store.folder is None or getattr(selftests, getattr(fn, "__name__", ""), None) is not fn:
        return selftests.run_one(name)
    key = store.key("selftest", "selftests", name)
    hit = store.get("selftest", key)
    if hit is None:
        hit = selftests.run_one(name)
        if hit[0]:                                          # a failure is run again next time
            store.put("selftest", key, hit)
    return tuple(hit)


def run(design_dir: Path, quick: bool = False, full: bool = False, only=None, skip=(), profile: bool = False,
        cached: bool = True, rebuild: bool = False, jobs: int | None = None) -> dict:
    checks = selected(quick, full, only, skip)
    want = set(checks)
    # C functions (OpenCascade's among them) are not listed apart: their time counts to the Python function that called
    # them. With them, Python 3.12's cProfile lost its call stack on the crab's build (its CALL and C_RETURN events do
    # not always pair), and load() with every function above it went missing from the profile.
    prof = cProfile.Profile(builtins=False) if profile else None
    if prof:
        prof.enable()
    start = time.perf_counter()
    results: list[Result] = []
    ran = set()                                         # the checks made (by their names in CHECKS)
    timing = {}

    def stage(name, fn, note=lambda r: ""):
        """A step that prepares what the checks look at: timed, not judged."""
        t = time.perf_counter()
        r = fn()
        timing[name] = round(time.perf_counter() - t, 1)
        print(f"{name:15s} {note(r):21s}{timing[name]:6.1f} s")
        return r

    def timed(name, fn):
        if name.replace(" ", "-") not in want:
            return None
        r = gated(name, fn, gates)
        timing[name] = r.summary.pop("_seconds", 0.0) if isinstance(r.summary, dict) else 0.0
        results.append(r)
        ran.add(name.replace(" ", "-"))
        print(f"{name:15s} {'pass' if r.passed else 'FAIL'}  {len(r.failures):4d} failures  {timing[name]:6.1f} s")
        return r

    build = {}
    d = stage("build", lambda: load(design_dir, cached, rebuild, build),
              lambda d: d.name + (" (cache)" if build.get("cached") else ""))
    out = d.out_dir
    out.mkdir(parents=True, exist_ok=True)
    store = cache.Store(out / "cache" if cached else None)
    pool = Pool(default_jobs() if jobs is None else jobs, store)
    saved_cache, common.CACHE = common.CACHE, None
    try:
        # 9 at run time: each checker the run uses first finds its known error (checks/selftests.py); one that misses it
        # is not run, and nothing is prepared for it alone
        gates: dict[str, tuple[bool, str]] = stage(
            "selftests", lambda: {g: _gate(g, store) for g in dict.fromkeys(GATE.get(c, c) for c in checks)},
            lambda g: f"{sum(ok for ok, _ in g.values())} of {len(g)} proven")
        runs = {c for c in checks if gates[GATE.get(c, c)][0]}
        common.MESH_LOG.clear()                         # the design's meshes from here on, not the self-tests' toys
        common.CACHE = store if cached else None
        full_range = _checks(d, design_dir, runs, want, stage, timed, store, pool, results, ran, timing)
    finally:
        common.CACHE = saved_cache
    for r in results:                                   # every finding on a link says which (Studio's Checks tab)
        for f in r.findings:
            _locate(f, d)

    timing["total"] = round(time.perf_counter() - start, 1)
    not_run = {c: _why_not(c, quick, full, only, skip) for c in CHECKS if c not in want}
    not_run.update({c: "the design names no feet" if c == "centre-of-mass" else "nothing to check"
                    for c in checks if c not in ran})
    report = {"design": d.name, "time": time.strftime("%Y-%m-%d %H:%M"), "printer": d.printer.name, "checks": checks,
              "not_run": {c: not_run[c] for c in CHECKS if c in not_run}, "timing_s": timing,
              "meshes": {k: {**v, "s": round(v["s"], 1)} for k, v in common.MESH_LOG.items()},
              "cache": {"build": build, "results": store.report(), "jobs": pool.jobs},
              "selftest": {k: {"ok": ok, "why": why} for k, (ok, why) in gates.items()},
              "results": {r.check: {"passed": r.passed, "failures": len(r.failures),
                                    "findings": [vars(f) for f in r.findings], "summary": _plain(r.summary)} for r in results}}
    if full_range is not None:
        report["full_range"] = _plain(full_range)
    (out / "report.json").write_text(json.dumps(_plain(report), indent=1, default=str))
    (out / "report.md").write_text(markdown(report))
    store.prune()
    print(f"{'total':15s} {'':21s}{timing['total']:6.1f} s\n\nreport: {out / 'report.md'}")
    if prof:
        prof.disable()
        prof.dump_stats(out / "report.prof")
        print(f"profile: {out / 'report.prof'}  (read it with: .venv/bin/python -m pstats {out / 'report.prof'})")
    return report


def _locate(f: Finding, d: DesignInputs) -> None:
    """Set a finding's link from its part ("link/part", or a link's own name) when the checker did not."""
    if f.link is not None or f.frame == "world":
        return
    if f.part in d.links:
        f.link = f.part
    elif "/" in f.part and f.part.split("/", 1)[0] in d.links:
        f.link = f.part.split("/", 1)[0]


def _checks(d, design_dir, runs, want, stage, timed, store, pool, results, ran, timing) -> None:
    """Every check the run makes, in order (run() times them and writes the report)."""
    L = d.links
    parts = {f"{n}/{p.name}": p for n in d.order for p in L[n].parts}
    mirrored = lambda n: bool(d.mirrored_prefix) and n.startswith(d.mirrored_prefix)  # noqa: E731
    H = {}
    if store.folder is not None:
        H = stage("part-hashes", lambda: {k: cache.shape_hash(p.solid) for k, p in parts.items()},
                  lambda h: f"{len(h)} parts")
    hash_of = lambda k, s: H.get(k) or cache.shape_hash(s)    # noqa: E731
    printed = {}
    if runs & {"geometry", "edges", "printability", "pictures"}:
        def fuse(solids):
            got = pool.cached("fuse", "run", [([cache.shape_hash(s) for s in solids], _fuse, (solids,))])
            return got[0]

        printed = stage("fuse-groups", lambda: printed_parts(d, fuse if store.folder else None),
                        lambda p: f"{len(p)} printed parts")
    PH = {k: hash_of(k, s) for k, s in printed.items()} if store.folder else {}

    # 1 spec: dimensions, then the MJCF against the CAD
    timed("spec", lambda: spec.check_dimensions({k: p.solid for k, p in parts.items()}, d.spec_items, distances=d.distances))
    if "spec-mjcf" in runs:
        links = []
        for n in d.order:
            lk = L[n]
            m, com, inertia = d.props[n]
            links.append(dict(name=n, parent=lk.parent, joint=lk.joint, origin=lk.origin, axis=lk.axis,
                              range=d.declared.get(lk.joint, (0, 0)), mass=m, com=com, inertia=inertia))

        def link_gaps():
            # each body's MJCF mesh against the CAD's parts of its link, per link, kept by their contents
            bodies = spec.body_meshes(str(d.mjcf))
            names = [n for n in d.order if bodies.get(n) is not None and L[n].parts]
            tasks = [([cache.digest(bodies[n]), [(hash_of(f"{n}/{p.name}", p.solid), p.printable) for p in L[n].parts]],
                      _mjcf_gaps, (bodies[n], [(p.solid, p.printable) for p in L[n].parts])) for n in names]
            if store.folder is not None:                # the links not measured yet: their meshes first, part by part
                todo = [n for n, t in zip(names, tasks) if not store.has("mjcf-gaps", store.key("mjcf-gaps", "spec", *t[0]))]
                pool.premesh([(p.solid, *((0.01, 0.05) if p.printable else (0.03, 0.2))) for n in todo for p in L[n].parts])
            return dict(zip(names, pool.cached("mjcf-gaps", "spec", tasks)))

        gaps = stage("mesh-reference", link_gaps, lambda g: f"{len(g)} links")
        rng = np.random.default_rng(0)
        poses = [d.home] + [{j: float(rng.uniform(*r)) for j, r in d.declared.items()} for _ in range(4)]

        class Reference(dict):                          # the CAD's mesh of a link, made only if a link's gaps are not
            def get(self, n, default=None):             # known (a body without a visual mesh, a link without parts)
                import trimesh

                ps = L[n].parts if n in L else []
                return trimesh.util.concatenate([to_mesh(p.solid, 0.01, 0.05) if p.printable else
                                                 to_mesh(p.solid, 0.03, 0.2) for p in ps]) if ps else default

    timed("spec-mjcf", lambda: spec.check_mjcf(str(d.mjcf), links, Reference(), d.collision_parts, poses,
                                               gaps=lambda n, mesh: gaps.get(n)))

    # 2 motion: declared ranges clear, the full mechanical range reported (with --full); parts at rest; centre of mass
    allowed = {frozenset(pair) for pair in d.overlap_ok if "*" not in pair}  # meant to touch: not a contact
    swept = {n: [p for p in L[n].parts if p.kind != "cable-flex"] for n in d.order}  # a run across a joint bends
    joints = {lk.joint: (lk.parent, n, tuple(lk.origin), tuple(lk.axis)) for n, lk in L.items() if lk.joint}

    def motion_key(ranges):
        return [d.order[0], sorted((j, *v, tuple(ranges[j])) for j, v in joints.items()),
                {n: [(p.name, hash_of(f"{n}/{p.name}", p.solid)) for p in ps] for n, ps in swept.items()},
                allowed, d.home, motion.STEPS, COARSE]

    prepared = {}                                       # the coarse meshes and the robot, made once for both sweeps

    def sweep(ranges):
        """(findings, summary) of the motion check with these joint ranges: from the cache, or swept per joint in
        worker processes (each builds the robot from the coarse meshes)."""
        key = store.key("motion", "motion", motion_key(ranges)) if store.folder else None
        hit = store.get("motion", key) if key else None
        if hit is not None:
            return hit
        if not prepared:
            def coarse():
                pool.premesh([(p.solid, *COARSE) for ps in swept.values() for p in ps])     # in parallel, if not kept
                return {n: [(p.name, to_mesh(p.solid, *COARSE)) for p in ps] for n, ps in swept.items()}

            prepared["meshes"] = stage("mesh-coarse", coarse, lambda c: _triangles(m for v in c.values() for _, m in v))

            def robot():
                js_ = [motion.Joint(j, parent, child, origin, axis, tuple(d.declared[j]))
                       for j, (parent, child, origin, axis) in joints.items()]
                r = motion.Robot(d.order[0], js_, prepared["meshes"])
                r.allowed = allowed
                return r

            prepared["robot"] = stage("fcl-robot", robot, lambda r: f"{len(r.items)} parts")
        meshes, rob = prepared["meshes"], prepared["robot"].with_ranges(ranges)
        rob.memo = _pair_memo(store)
        js = list(rob.joints.values())
        res = Result("motion")
        at_home = rob.contacts(d.home)
        T_home = rob.transforms(d.home)
        index = {rob.key(k): k for k in range(len(rob.items))}
        for a, b in at_home:
            link, p = rob.contact_point(index[a], index[b], T_home)
            res.findings.append(Finding("motion", a, f"touches {b} at the standing pose", link=link, point=p))
        names, home_pairs = list(rob.joints), set(at_home)
        if pool.jobs > 1 and len(names) >= MIN_PARALLEL:
            chunks = [c for c in (names[i::pool.jobs] for i in range(pool.jobs)) if c]
            got = pool.map([(_motion_joints, (d.order[0], js, meshes, allowed, d.home, motion.STEPS, c, home_pairs))
                            for c in chunks])
            rows = {n: fr for c, g in zip(chunks, got) for n, fr in zip(c, g)}
        else:
            rows = dict(zip(names, _motion_joints_on(rob, d.home, motion.STEPS, names, home_pairs)))
        for n in names:                                 # in the robot's joint order, whichever worker swept it
            res.findings += rows[n][0]
        res.summary = {n: rows[n][1] for n in names}
        value = (res.findings, res.summary)
        if key:
            store.put("motion", key, value)
        return value

    timed("motion", lambda: Result("motion", *sweep(d.declared)))
    full_range = None
    if "motion-full" in want:
        if "motion-full" in runs:
            limits = {lk.joint: lk.limit for lk in L.values() if lk.joint}
            t = time.perf_counter()
            full_range = sweep(limits)[1]
            timing["motion-full"] = round(time.perf_counter() - t, 1)
            print(f"{'motion-full':15s} {'not judged':21s}{timing['motion-full']:6.1f} s")
        else:
            full_range = {}                             # the motion checker missed its known error: not swept
        ran.add("motion-full")
    same_print = {(a.name, b.name) for n in d.order for a in L[n].parts for b in L[n].parts
                  if a.group and a.group == b.group and a is not b}          # one print: its pieces are one solid
    overlap = set(d.overlap_ok) | same_print

    def interference_all():
        res = Result("interference")
        names = [n for n in d.order if not mirrored(n)]
        got = pool.cached("interference", "motion", [
            ([n, [(p.name, hash_of(f"{n}/{p.name}", p.solid)) for p in L[n].parts], overlap], _interference_link,
             (n, [(p.name, p.solid) for p in L[n].parts], overlap)) for n in names])
        hits = 0
        for f, h in got:
            res.findings += f
            hits += h
        res.summary = {"overlaps": hits}
        return res

    timed("interference", interference_all)
    if d.feet:
        Tw = d.transforms(d.home)
        masses = {n: (d.props[n][0], np.asarray(d.props[n][1]) * 1000) for n in d.order}
        timed("centre of mass", lambda: motion.centre_of_mass(masses, Tw, d.feet, d.gait_groups))

    # 3-5 per printed part, held to the printer the design names (checks/printer.py; the P1S by default)
    if runs & {"geometry", "edges", "printability"}:
        print(f"printer: {d.printer.name}")
    multi = {f"{n}/{p.name}" for n in d.order for p in L[n].parts if p.printable and p.multi}
    ph = lambda k: PH.get(k) or cache.shape_hash(printed[k])  # noqa: E731

    def geometry_all():
        planes = {k: v for k, v in d.symmetric.items() if k in printed}
        got = pool.per_part("geometry", "geometry", {
            k: ([ph(k), planes.get(k), d.printer, k in multi], _geometry_part, (s, planes.get(k), d.printer, k in multi))
            for k, s in printed.items()})
        r = Result("geometry")
        for k in printed:
            r.findings += got[k][0]
        r.summary = geometry.summary({k: row for k, (_, row) in got.items()})
        if d.twins:                     # left/right twins by name, and parts on the mirror plane (opt-in)
            Th = d.transforms(d.home)
            point, normal = d.twin_plane or ((0, 0, 0), (0, 1, 0))      # default: y = 0, for x-forward robots
            Tk = {k: Th[k.split("/")[0]] for k in printed}
            r.findings += pool.cached("twins", "geometry", [
                ([[(k, ph(k)) for k in printed], Tk, d.twins, point, normal, d.twin_ok], geometry.twins,
                 (printed, Tk, d.twins, point, normal, d.twin_ok))])[0]
        return r

    timed("geometry", geometry_all)

    def edges_all():
        # the bought parts of each link, for the "seat" category: a printed face that sits on one of them may stay sharp
        bought = {}
        for n in d.order:
            if mirrored(n):
                continue
            solids = [p for p in L[n].parts if not p.printable]
            for p in L[n].parts:
                if p.printable:
                    bought[f"{n}/{p.group or p.name}"] = solids
        tasks = {}
        for k, s in printed.items():
            allowed_k = [(p, r, why) for p, r, why, *_ in d.sharp_ok.get(k, [])]
            b = bought.get(k, [])
            tasks[k] = ([ph(k), allowed_k, [(hash_of(f"{k.split('/')[0]}/{p.name}", p.solid)) for p in b], COARSE,
                         d.print_up.get(k), d.edge_rule], _edges_part,
                        (s, allowed_k, [p.solid for p in b], d.print_up.get(k), d.edge_rule))
        got = pool.per_part("edges", "edges", tasks)
        r = Result("edges")
        for k in printed:
            r.findings += got[k][0]
        rows = {k: row for k, (_, row) in got.items()}
        r.findings = edges.allowance(r.findings, rows, d.edge_rule)    # "reference": over the whole robot
        r.summary = edges.summary(rows, d.edge_rule)
        return r

    timed("edges", edges_all)
    colours = {}
    for n in d.order:
        if mirrored(n):
            continue
        for p in L[n].parts:
            if p.printable and p.group:
                colours.setdefault(f"{n}/{p.group}", []).append(tuple(p.color))

    def printability_all():
        got = pool.per_part("printability", "printability", {
            k: ([ph(k), d.print_up.get(k), d.printer], _printability_part, (s, d.print_up.get(k), d.printer))
            for k, s in printed.items()})
        r = Result("printability")
        for k in printed:
            r.findings += got[k][0]
        r.findings += printability.colours(colours, d.printer)
        r.summary = {k: got[k][1] for k in printed}
        return r

    timed("printability", printability_all)

    # 13 the print files: what the slicer gets is the part (one task a file, cached by the part's B-rep and the file's
    # bytes)
    def print_files_all():
        res = Result("print files")
        if not d.print_files:
            res.summary = {"files": 0, "note": "the design exports no print files"}
            return res
        import hashlib
        keys = [k for k in d.print_files if k in parts]
        got = pool.cached("print-files", "printfiles", [
            ([k, hash_of(k, parts[k].solid), hashlib.sha256(Path(d.print_files[k][0]).read_bytes()).hexdigest()
              if Path(d.print_files[k][0]).exists() else "missing", d.print_files[k][1], d.printer],
             _print_file, (k, parts[k].solid, str(d.print_files[k][0]), d.print_files[k][1], d.printer))
            for k in keys])
        for f in got:
            res.findings += f
        res.findings += [Finding("print files", k, "a print file for a part the design does not have")
                         for k in d.print_files if k not in parts]
        res.summary = {"files": len(d.print_files), "failed": len({f.part for f in res.failures})}
        return res
    timed("print files", print_files_all)

    # 6-7 per link, in the link's frame
    printed_keys = {f"{n}/{p.name}" for n in d.order for p in L[n].parts if p.printable}
    link_parts = {}
    for n in d.order:
        if mirrored(n):
            continue
        fs = [f for f in d.fasteners if f.link == n]
        own = {f.name for f in fs}                      # the screws' own solids: the checkers build theirs from the library
        link_parts[n] = (fs, {f"{n}/{p.name}": p.solid for p in L[n].parts if p.name not in own})

    def fasteners_all():
        res = Result("fasteners")
        names = list(link_parts)
        got = pool.cached("fasteners", "fasteners", [
            ([[(k, hash_of(k, s)) for k, s in lp.items()], fs, sorted(k for k in lp if k in printed_keys), d.printer],
             _fasteners_link, (lp, fs, {k for k in lp if k in printed_keys}, d.printer))
            for fs, lp in (link_parts[n] for n in names)])
        missing = []                                    # fasteners the library lacks, over every link: one summary
        for n, (f, summary, miss) in zip(names, got):
            res.findings += f
            res.summary[n] = summary
            missing += miss
        if missing:
            res.findings.append(fasteners.library_finding(missing))
        return res

    def holes_all():
        res = Result("holes")
        tasks, where = {}, {}
        for n, (fs, lp) in link_parts.items():
            tools = holes.tools_by_part([b for b in d.bores if _bore_part(b) in lp])
            for k, s in lp.items():
                mine, reasons, tl = holes.fasteners_of(k, fs), d.hole_reasons.get(k, []), tools.get(k, [])
                tasks[k] = ([hash_of(k, s), mine, reasons, [(cache.shape_hash(t), why) for t, why in tl],
                             k in printed_keys], _holes_part, (s, mine, reasons, tl, k in printed_keys))
                where[k] = n
        got = pool.per_part("holes", "holes", tasks)
        for k in tasks:
            res.findings += got[k][0]
            res.summary.setdefault(where[k], {})[k] = got[k][1]
        for n in link_parts:
            res.summary.setdefault(n, {})
        return res

    def fits_all():
        res = Result("fits")
        names = list(link_parts)
        mine = {n: [x for x in d.fits if x.link == n] for n in names}
        got = pool.cached("fits", "fits", [
            ([[(k, hash_of(k, s)) for k, s in link_parts[n][1].items() if any(x.part == k for x in mine[n])], mine[n],
              d.printer], _fits_link, (link_parts[n][1], mine[n], d.printer)) for n in names])
        for n, (f, summary) in zip(names, got):
            res.findings += f
            res.summary[n] = summary
        res.findings += [Finding("fits", x.name, f"names no link the checks know: {x.link!r}")
                         for x in d.fits if x.link not in L]
        return res

    timed("fasteners", fasteners_all)
    timed("holes", holes_all)
    timed("fits", fits_all)

    # 11 every part held to its link: fasteners and recorded bonds
    def attachment_all():
        if not d.bonds:
            return Result("attachment", [Finding("attachment", "design", "no bonds recorded (DesignInputs.bonds): "
                                                 "check skipped", "info")], {"skipped": True})
        res = Result("attachment")
        # one graph for the whole robot, as Mico's check builds it: a part may hang on its link's main part through
        # a piece of another link (a cable run anchored across a joint)
        joins = attachment.joins_of(d.fasteners)
        for f in d.fasteners:
            if f"{f.link}/{f.name}" in parts:
                joins[f.name] = joins[f.name] | {f"{f.link}/{f.name}"}
        held_by_fastener = {f"{f.link}/{f.name}" for f in d.fasteners} | {f.inserted for f in d.fasteners if f.inserted}
        for n in d.order:
            if mirrored(n):
                continue
            keys = {f"{n}/{p.name}": p for p in L[n].parts}
            skip_ = (held_by_fastener & set(keys)) | {k for k, p in keys.items() if p.kind in attachment.SKIP_KINDS}
            vol = {k: float(p.solid.volume) for k, p in keys.items()}
            main = max((k for k, p in keys.items() if p.printable), key=lambda k: vol[k], default=None)
            r = attachment.check(vol, joins, d.bonds, main, skip_)
            res.findings += r.findings
            res.summary[n] = r.summary
        return res

    timed("attachment", attachment_all)

    # 12 cables: connectors plugged, bend radii, a report per harness
    parent = {n: (lk.parent, lk.joint) for n, lk in L.items() if lk.parent}
    def cables_all():
        # the printed parts of the links runs lie in (the openings they pass), the plugs' parts (their sizes)
        runs_in = {c.link for c in (d.cables or []) if c.kind == "run"}
        ms = {k: to_mesh(p.solid, *COARSE) for k, p in parts.items()
              if p.printable and k.split("/")[0] in runs_in and not mirrored(k.split("/")[0])}
        pm = {c.name: to_mesh(parts[c.name].solid, *COARSE) for c in (d.cables or [])
              if c.kind == "plug" and not c.passes and c.name in parts}
        return cables.check(d.cables, d.sockets, d.bores, parent, meshes=ms, plug_meshes=pm, entries=d.cable_entries)

    timed("cables", cables_all)

    # 10 bought parts: modelled from STEP files (the maker's, or a reliable third party's)
    bom = {f"{n}/{p.name}": p.bom for n in d.order for p in L[n].parts
           if not p.printable and p.bom and not mirrored(n)}
    timed("part models", lambda: sources.check(bom, d.model_sources, d.root or design_dir, d.models_loaded))

    # 8 pictures
    if "pictures" in runs:
        Tw = d.transforms(d.home)
        colour = {k: tuple(parts[k].color) if k in parts else (0.8, 0.4, 0.3, 1) for k in printed}
        asm_key = [[(k, hash_of(k, p.solid), tuple(p.color)) for k, p in parts.items()], Tw, d.title]
    timed("pictures", lambda: _pictures(d, parts, printed, colour, Tw, asm_key, hash_of, ph, store, stage))
    return full_range


def _motion_joints_on(robot, home, steps, names, home_pairs):
    return [motion.sweep_joint(robot, robot.joints[n], home, steps, home_pairs) for n in names]


def _pictures(d, parts, printed, colour, Tw, asm_key, hash_of, ph, store, stage) -> Result:
    """Check 8: the part sheets and the assembly view, each drawn again only when what it shows changed."""
    out_dir = d.out_dir / "pictures"
    res = Result("pictures")
    for old in (out_dir / "parts").glob("*.png"):          # sheets of parts that no longer exist would mislead
        old.unlink()
    sheets = {}
    todo = {}
    for k, s in printed.items():
        path = out_dir / "parts" / f"{k.replace('/', '__')}.png"
        key = store.key("picture", "pictures", k, ph(k), colour[k], (0.05, 0.2)) if store.folder else None
        hit = store.get("picture", key) if key else None
        if hit is None:
            todo[k] = (path, key)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(hit[0])
        sheets[k] = {"file": str(path), "section_loops": hit[1]}
    akey = store.key("picture", "pictures", "assembly", *asm_key) if store.folder else None
    ahit = store.get("picture", akey) if akey else None
    if todo or ahit is None:
        asm, part_meshes = stage("mesh-pictures", lambda: (
            [(k, to_mesh(p.solid, 0.08, 0.3), tuple(p.color), k.split("/")[0]) for k, p in parts.items()]
            if ahit is None else [], {k: to_mesh(printed[k], 0.05, 0.2) for k in todo}),
            lambda m: _triangles([a[1] for a in m[0]] + list(m[1].values())))
        for k, (path, key) in todo.items():
            loops = pictures.part_sheet(k, part_meshes[k], colour.get(k, (0.7, 0.7, 0.7, 1)), path)
            sheets[k] = {"file": str(path), "section_loops": loops}
            if key:
                store.put("picture", key, (path.read_bytes(), loops))
        if ahit is None:
            pictures.assembly_sheet(asm, Tw, out_dir / "assembly.png", d.title)
            if akey:
                store.put("picture", akey, ((out_dir / "assembly.png").read_bytes(), None))
    if ahit is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "assembly.png").write_bytes(ahit[0])
    sheets["assembly"] = {"file": str(out_dir / "assembly.png")}
    res.summary = {k: sheets[k] for k in [*printed, "assembly"] if k in sheets}
    return res


def gated(name: str, fn, gates: dict | None = None) -> Result:
    """Run a checker only after it has found its known error (checks/selftests.py); otherwise a FAIL saying why."""
    gates = {} if gates is None else gates
    if name not in gates:
        gates[name] = selftests.run_one(name)
    ok, why = gates[name]
    t = time.perf_counter()
    if ok:
        r = fn()
    else:
        r = Result(name, [Finding(name, "checker", "not run: the checker did not find its known error ("
                                  f"{why.splitlines()[0] if why else 'no reason given'})")])
    if not isinstance(r.summary, dict):
        r.summary = {"value": r.summary}
    r.summary["_seconds"] = round(time.perf_counter() - t, 1)
    return r


def _bore_part(b) -> str:
    return b.part if hasattr(b, "part") else b[0]


def _plain(x):
    """Plain JSON values: numpy numbers as Python's, and NaN or infinity (a part with no hole has no smallest hole) as
    null, so report.json is strict JSON that any reader (Studio's API) takes."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def markdown(report: dict) -> str:
    lines = [f"# Design checks: {report['design']}, {report['time']}", "", f"Printed parts held to: {report.get('printer', '')}", ""]
    unproven = [k for k, v in report.get("selftest", {}).items() if not v["ok"]]
    lines += ["Every checker first found its known error (checks/selftests.py)." if not unproven else
              f"**Not run: {', '.join(unproven)}**: the checker missed its known error (checks/selftests.py).", "",
              "| Check | Result | Failures | Warnings |", "|---|---|---|---|"]
    for name, r in report["results"].items():
        warns = sum(1 for f in r["findings"] if f["severity"] == "warn")
        lines.append(f"| {name} | {'pass' if r['passed'] else '**fail**'} | {r['failures']} | {warns} |")
    if report.get("not_run"):
        why = {}
        for k, v in report["not_run"].items():
            why.setdefault(v, []).append(k)
        lines += ["", "Not run: " + "; ".join(f"{', '.join(ks)} ({v})" for v, ks in why.items()) + "."]
    com = report["results"].get("centre of mass")
    if com and "support" in com["summary"]:
        s = com["summary"]
        lines += ["", f"Centre of mass {s['com_mm']} mm, {s['height_mm']} mm above the feet, {s['mass_kg']} kg.", "",
                  "| Support | Margin | Share of the way to the centre | Offset from the centre (x, y) mm |", "|---|---|---|---|"]
        for k, v in s["support"].items():
            lines.append(f"| {k} | {v['margin_mm']} mm | {v['margin_share']:.0%} | {v['offset_from_centre_mm']} |")
    for name, r in report["results"].items():
        fails = [f for f in r["findings"] if f["severity"] == "fail"]
        if not fails:
            continue
        lines += ["", f"## {name}: {len(fails)} failures", ""]
        for f in fails[:60]:
            lines.append(f"- `{f['part']}` {f['message']}")
        if len(fails) > 60:
            lines.append(f"- ... and {len(fails) - 60} more (report.json)")
    cab = report["results"].get("cables")
    if cab and isinstance(cab["summary"].get("harnesses"), dict) and cab["summary"]["harnesses"]:
        lines += ["", "## Cable harnesses", "", "| Harness | Length mm | Runs (flex) | Joints crossed | Plugs | Splices | "
                  "Tightest bend mm |", "|---|---|---|---|---|---|---|"]
        for h, s in cab["summary"]["harnesses"].items():
            lines.append(f"| {h} | {s['length_mm']:.0f} | {s['runs']} ({s['flex_runs']}) | {', '.join(s['joints_crossed']) or '-'} "
                         f"| {s['plugs']} | {s['splices']} | {s['min_bend_mm']} |")
    warned = [(name, f) for name, r in report["results"].items() for f in r["findings"] if f["severity"] == "warn"]
    if warned:
        lines += ["", f"## Warnings: {len(warned)}", ""]
        for name, f in warned[:80]:
            lines.append(f"- {name}: `{f['part']}` {f['message']}")
        if len(warned) > 80:
            lines.append(f"- ... and {len(warned) - 80} more (report.json)")
    if "full_range" in report:
        lines += ["", "## Joint ranges clear of contact, over the full mechanical range", ""]
        if not report["full_range"]:
            lines.append("Not swept: the motion checker missed its known error (checks/selftests.py).")
        else:
            lines += ["| Joint | Mechanical range | Clear around the standing pose |", "|---|---|---|"]
            for j, v in report["full_range"].items():
                lines.append(f"| {j} | {v['range'][0]:.2f} to {v['range'][1]:.2f} | {v['clear'][0]:.2f} to {v['clear'][1]:.2f} |")
    lines += ["", "## Time", "", "| Stage | s |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report["timing_s"].items()]
    if report.get("meshes"):
        lines += ["", "| Tessellation (tolerance mm / angular rad) | Meshes | Triangles | Faces left out | s |",
                  "|---|---|---|---|---|"]
        lines += [f"| {k} | {v['meshes']} | {v['triangles']:,} | {v['faces_left_out']} | {v['s']} |"
                  for k, v in report["meshes"].items()]
    return "\n".join(lines) + "\n"


def _names(text: str) -> list[str]:
    return [x.strip().replace(" ", "-") for x in text.split(",") if x.strip()]


def main(argv=None) -> int:
    """Run the checks a command line asks for; 1 if any of them fails, else 0."""
    ap = argparse.ArgumentParser(prog="python -m checks.run", description=__doc__.split("\n")[0])
    ap.add_argument("design", help="design folder, e.g. robots/crab-bot")
    ap.add_argument("--quick", action="store_true", help="skip the pictures")
    ap.add_argument("--full", action="store_true",
                    help="also sweep every joint over its full mechanical range (reported, not part of pass or fail)")
    ap.add_argument("--only", type=_names, action="extend", metavar="CHECKS",
                    help=f"run only these checks, comma-separated: {', '.join(CHECKS)}")
    ap.add_argument("--skip", type=_names, action="extend", default=[], metavar="CHECKS", help="skip these checks")
    ap.add_argument("--profile", action="store_true", help="write a cProfile of the run, report.prof, next to the report")
    ap.add_argument("--rebuild", action="store_true", help="build the design afresh, not from its build cache "
                    "(also CHECKS_REBUILD=1)")
    ap.add_argument("--no-cache", action="store_true", help="use no caches: build and check everything afresh, and "
                    "store nothing")
    ap.add_argument("--jobs", type=int, default=None, help="worker processes for per-part, per-link and per-joint work "
                    "(default: CHECKS_JOBS, else one per core, up to 8; 1: none)")
    a = ap.parse_args(argv)
    try:
        selected(a.quick, a.full, a.only, a.skip)
    except ValueError as e:
        ap.error(str(e))
    rep = run(Path(a.design).resolve(), a.quick, a.full, a.only, a.skip, a.profile, cached=not a.no_cache,
              rebuild=a.rebuild, jobs=a.jobs)
    failed = [k for k, r in rep["results"].items() if not r["passed"]]
    if failed:
        print(f"FAIL: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
