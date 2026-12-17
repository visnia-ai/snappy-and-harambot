"""Run the design checklist on the robot (headless):

    [CHECKS_ONLY=motion,holes] [CHECKS_QUICK=1] [CHECKS_OUT=dir] uv run python checks/run_checks.py   # (in monkey/)

Without CHECKS_ONLY the sections run as three parallel processes and the reports are merged.

1. every checker is first given a part with a known error (selftest.py); a checker that misses it is not run,
2. the robot is built from mico_robot.py and each check runs on it,
3. the findings go to checks/out/report.json and checks/out/report.md.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import checks as C  # noqa: E402
import robot_model  # noqa: E402
import selftest  # noqa: E402

OUT = os.environ.get("CHECKS_OUT", os.path.join(HERE, "out"))
PERMITTED = os.path.join(HERE, "permitted_sharp_edges.json")
CACHE = os.path.join(HERE, ".cache")  # voxel grids by part geometry
ORDER = ["spec", "motion", "geometry", "edges", "print", "fasteners", "holes"]  # (no cables: not modelled in v1.1 for now)
# The edge check (item 4) is not part of the default run: edge rounding was dropped from the design. It still
# runs on request (CHECKS_ONLY=edges) and then lists every unrounded edge.
DEFAULT = [k for k in ORDER if k != "edges"]
# extra checkers that run inside a section (each with its own known-error test)
EXTRA = {"motion": ["clash"], "fasteners": ["attachment", "head"]}


def log(*a):
    print(*a, flush=True)


def main(argv):
    only = os.environ.get("CHECKS_ONLY", "").split(",") if os.environ.get("CHECKS_ONLY") else None
    quick = "--quick" in argv or bool(os.environ.get("CHECKS_QUICK"))
    for a in argv:
        if a.startswith("--only"):
            only = argv[argv.index(a) + 1].split(",") if a == "--only" else a.split("=", 1)[1].split(",")
    todo = [k for k in ORDER if (k in only if only else k in DEFAULT)]
    os.makedirs(OUT, exist_ok=True)

    log("== self-tests (known errors)")
    st = selftest.run(todo + [x for k in todo for x in EXTRA.get(k, [])])
    proven = []
    for k, (ok, why) in st.items():
        log(f"  {'PASS' if ok else 'FAIL'} {k:10s} {why}")
        if ok:
            proven.append(k)

    t0 = time.time()
    robot = robot_model.load()
    log(f"== robot: {len(robot.parts)} parts, {len(robot.joints)} joints ({time.time() - t0:.1f} s)")
    rep = C.Report()
    C.MESH_CACHE = CACHE
    walls = {}
    printed = robot.printed()
    for k in todo:
        if k not in proven:
            rep.add(k, C.FAIL, "checker", "not run: the checker did not find its known error")
            continue
        t0 = time.time()
        if k == "spec":
            C.check_spec(robot, rep)
        elif k == "motion":
            vox = C.check_clash(robot, rep, cache_dir=CACHE) if "clash" in proven else {}
            if "clash" not in proven:
                rep.add(k, C.FAIL, "checker", "clash check not run: it did not find its known error")
            C.check_motion(robot, rep, steps=121 if quick else 241, log=log, voxels=vox, cache_dir=CACHE)
        elif k == "geometry":
            for p in printed:
                walls[p.name] = C.check_geometry_part(p.name, p.shape, rep, multi=p.multi, inlay=p.inlay)
            C.check_symmetry(C.symmetry_cases(robot), rep)
        elif k == "edges":
            perm = C.load_permitted(PERMITTED)
            for p in printed:
                C.check_edges_part(p.name, p.shape, rep, perm)
        elif k == "print":
            for p in printed:
                if p.name not in walls:
                    walls[p.name] = C.check_geometry_part(p.name, p.shape, C.Report(), multi=p.multi,
                                                          inlay=p.inlay)
                P, t, A = walls[p.name]
                C.check_print_part(p.name, p.shape, rep, wall_min=C.robust_wall_min(t, A))
        elif k == "fasteners":
            if "head" not in proven:
                rep.add(k, C.FAIL, "checker", "fastener check not run: its head-collision test failed its known errors")
                continue
            C.check_fasteners(robot, rep, log=log)
            if not [p for p in robot.parts if p.name.startswith("Screw ")]:
                rep.add("fasteners", C.FAIL, "robot", "no fasteners in the design")
            if "attachment" in proven:
                C.check_attachment(robot, rep, getattr(rep, "joins", {}), robot.bonds)
            else:
                rep.add(k, C.FAIL, "checker", "attachment check not run: it did not find its known error")
        elif k == "holes":
            C.check_holes(robot, rep, robot.reasons)
        elif k == "cables":
            C.check_cables(robot, rep)
        n = {s: rep.count(k, s) for s in (C.FAIL, C.WARN, C.INFO)}
        log(f"== {k:10s} {time.time() - t0:6.1f} s   FAIL {n['FAIL']:3d}  WARN {n['WARN']:3d}  INFO {n['INFO']:3d}")

    tag = ("_" + "_".join(todo)) if only else ""
    with open(os.path.join(OUT, f"report{tag}.json"), "w") as f:
        json.dump({"selftest": {k: {"ok": ok, "why": why} for k, (ok, why) in st.items()}, "findings": rep.items}, f, indent=1, default=str)
    with open(os.path.join(OUT, f"report{tag}.md"), "w") as f:
        f.write("# Harambot design checks\n\n")
        for k in todo:
            items = rep.of(k)
            f.write(f"## {k}  (FAIL {rep.count(k, C.FAIL)}, WARN {rep.count(k, C.WARN)})\n\n")
            for x in sorted(items, key=lambda x: ["FAIL", "WARN", "INFO"].index(x["status"])):
                f.write(f"- **{x['status']}** {x['item']}: {x['msg']}\n")
            f.write("\n")
    log(f"report: {os.path.join(OUT, f'report{tag}.md')}")
    return rep


GROUPS = ["spec,geometry,print,holes", "motion", "fasteners"]  # run as parallel processes


def run_parallel():
    """All sections at once, one process per group (same interpreter and kernel), then one merged report."""
    import subprocess

    exe = sys.executable
    t0 = time.time()
    procs = [subprocess.Popen([exe, os.path.abspath(__file__)], env=dict(os.environ, CHECKS_ONLY=g),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for g in GROUPS]
    findings, st = [], {}
    for g, pr in zip(GROUPS, procs):
        out = pr.communicate()[0]
        log("\n".join(l for l in out.splitlines() if l.startswith(("==", "  PASS", "  FAIL"))))
        with open(os.path.join(OUT, "report_" + g.replace(",", "_") + ".json")) as f:
            d = json.load(f)
        findings += d["findings"]
        st.update(d["selftest"])
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump({"selftest": st, "findings": findings}, f, indent=1)
    rep = C.Report()
    rep.items = findings
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("# Harambot design checks\n\n")
        for k in DEFAULT:
            f.write(f"## {k}  (FAIL {rep.count(k, C.FAIL)}, WARN {rep.count(k, C.WARN)})\n\n")
            for x in sorted(rep.of(k), key=lambda x: ["FAIL", "WARN", "INFO"].index(x["status"])):
                f.write(f"- **{x['status']}** {x['item']}: {x['msg']}\n")
            f.write("\n")
    log(f"== all checks {time.time() - t0:.0f} s: " + ", ".join(f"{k} FAIL {rep.count(k, C.FAIL)}" for k in DEFAULT))
    log(f"report: {os.path.join(OUT, 'report.md')}")


if os.environ.get("CHECKS_ONLY") or os.environ.get("CHECKS_SERIAL"):
    main(sys.argv)
else:
    run_parallel()
