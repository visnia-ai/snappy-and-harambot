"""The whole repository, end to end: what to run before a push.

    .venv/bin/python tools/integration_test.py                 # everything (rebuilds every robot: long, Mico ~10 min)
    .venv/bin/python tools/integration_test.py --no-build      # use the generated outputs already on disk
    .venv/bin/python tools/integration_test.py --only tests,checks --robot crab-mini

Steps, in order (each timed; --only/--skip choose them):
- lock      `uv lock --check`: uv.lock matches pyproject.toml
- build     each robot's `[[build.cad]]` steps from its robot.toml (out*/: STEP, meshes, MJCF, tree.json); first, as
            some tests read generated files (Mico's getup reference must match the model it was made for)
- tests     the workspace's pytest suite (checks, gym, studio, Mico)
- robot-tests  every robot folder's own tests (robots/*/**/tests, history/ left out): they call the shared checks too
- web       Studio's web app builds (`npm run build`, TypeScript included)
- checks    `checks.run <design> --quick` on every design with a checks_config.py
- gym       `robogym check` on every gym manifest whose MJCF is built
- parts     `tools.export_parts` for every robot.toml that names a parts folder (Mico has its own exporter)
- studio    one Studio process: every robot's /robot, /checks, /build/bom and (unless --fast) /model, and a live
            session that loads the robot's newest policy and steps (Policies)
- sync      robot-lab's pending work (`tools/sync_robot_lab.py`, dry run): changes and conflicts

A design's own check failures are its findings, reported in the table, not failures of the integration: a step fails
when a tool errors (a crash, a checker the self-test gate refuses, a test failure, a build that stops). Exit 1 if any
step failed. The report goes to out/integration/report.json (generated, not committed).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = str(REPO / ".venv" / "bin" / "python")
STEPS = ("lock", "build", "tests", "robot-tests", "web", "checks", "gym", "parts", "studio", "sync")
OUT = REPO / "out" / "integration"


def robots() -> list[dict]:
    """Every robot.toml (the template left out): its id, folder, design folder and table."""
    out = []
    for f in sorted(REPO.glob("robots/**/robot.toml")):
        if "_template" in f.parts or "history" in f.parts:
            continue
        cfg = tomllib.loads(f.read_text())
        design = (f.parent / cfg["design"]).resolve() if cfg.get("design") else f.parent
        out.append({"id": cfg.get("id", f.parent.name), "dir": f.parent, "design": design, "cfg": cfg})
    return out


def run(cmd: list[str], cwd: Path = REPO, timeout: float | None = None, env: dict | None = None) -> tuple[int, str]:
    """(exit code, last 4000 characters of the output); 124 on a timeout."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, **(env or {})})
        return p.returncode, (p.stdout + p.stderr)[-4000:]
    except subprocess.TimeoutExpired as e:
        return 124, f"timed out after {timeout} s\n{(e.stdout or b'')[-2000:]!r}"


class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, step: str, item: str, ok: bool, note: str = "", seconds: float = 0.0, log: str = ""):
        self.rows.append({"step": step, "item": item, "ok": ok, "note": note, "seconds": round(seconds, 1),
                          "log": log if not ok else ""})
        mark = "ok  " if ok else "FAIL"
        print(f"{mark} {step:12s} {item:34s} {seconds:7.1f} s  {note}", flush=True)

    @property
    def failed(self) -> list[dict]:
        return [r for r in self.rows if not r["ok"]]


def step_lock(rep: Report, a) -> None:
    uv = shutil.which("uv")
    if not uv:
        rep.add("lock", "uv.lock", True, "uv not found: skipped")
        return
    t = time.time()
    code, log = run([uv, "lock", "--check"])
    rep.add("lock", "uv.lock", code == 0, "matches pyproject.toml" if code == 0 else "out of date", time.time() - t, log)


def step_tests(rep: Report, a) -> None:
    t = time.time()
    code, log = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    tail = [ln for ln in log.splitlines() if " passed" in ln or " failed" in ln or " error" in ln]
    rep.add("tests", "workspace", code == 0, tail[-1].strip() if tail else "", time.time() - t, log)


def step_robot_tests(rep: Report, a) -> None:
    covered = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]["testpaths"]
    for d in sorted(p for p in (REPO / "robots").iterdir() if p.is_dir()):
        files = sorted(str(f) for f in d.glob("**/tests/test_*.py")
                       if "history" not in f.relative_to(d).parts and "node_modules" not in f.parts
                       and not any(f.resolve().is_relative_to(REPO / c) for c in covered))
        if not files:
            continue
        t = time.time()
        code, log = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files])
        tail = [ln for ln in log.splitlines() if " passed" in ln or " failed" in ln]
        rep.add("robot-tests", d.name, code == 0, tail[-1].strip() if tail else "", time.time() - t, log)


def step_web(rep: Report, a) -> None:
    web = REPO / "studio" / "web"
    npm = shutil.which("npm")
    if not npm:
        rep.add("web", "studio/web", False, "npm not found")
        return
    t = time.time()
    if not (web / "node_modules").exists():
        code, log = run([npm, "ci"], cwd=web)
        if code:
            rep.add("web", "studio/web", False, "npm ci failed", time.time() - t, log)
            return
    code, log = run([npm, "run", "build"], cwd=web)
    rep.add("web", "studio/web", code == 0, "built" if code == 0 else "build failed", time.time() - t, log)


def _designs(rs: list[dict], a) -> list[dict]:
    """One entry per design folder (Mico's robogym registration shares Mico's: the robot.toml in the design folder
    itself, which says how to build it, wins), filtered by --robot."""
    seen, out = set(), []
    for r in sorted(rs, key=lambda r: r["dir"] != r["design"]):
        if a.robot and r["id"] not in a.robot:
            continue
        if r["design"] in seen:
            continue
        seen.add(r["design"])
        out.append(r)
    return out


def step_build(rep: Report, a, rs) -> None:
    for r in _designs(rs, a):
        steps = (r["cfg"].get("build") or {}).get("cad") or []
        if not steps:
            continue
        t, ok, log = time.time(), True, ""
        for s in steps:
            cwd = r["design"] / s.get("cwd", ".")
            code, log = run([PY, *shlex.split(s["run"])], cwd=cwd, timeout=a.timeout)
            if code:
                ok = False
                log = f"{s['run']} (in {cwd.relative_to(REPO)}) exited {code}\n{log}"
                break
        rep.add("build", r["id"], ok, f"{len(steps)} step(s)" if ok else "a build step failed", time.time() - t, log)


def step_checks(rep: Report, a, rs) -> None:
    for r in _designs(rs, a):
        if not (r["design"] / "checks_config.py").exists():
            continue
        t = time.time()
        rel = str(r["design"].relative_to(REPO))
        code, log = run([PY, "-m", "checks.run", rel, "--quick"], timeout=a.timeout)
        report = _newest_report(r)
        note, ok = "", code in (0, 1) and report is not None
        if report:
            res = json.loads(report.read_text())
            fails = [f"{c} ({v.get('failures', '?')})" for c, v in (res.get("results") or {}).items()
                     if not v.get("passed", True)]
            refused = [g for g, v in (res.get("selftest") or {}).items() if not v.get("ok")]
            ok = ok and not refused                 # a checker that misses its known error is a broken tool
            note = (f"design FAILs: {', '.join(fails)}" if fails else "every check passes") + \
                   (f"; self-test gate refused {', '.join(refused)}" if refused else "")
        rep.add("checks", r["id"], ok, note or f"exit {code}, no report", time.time() - t, log)


def _newest_report(r: dict) -> Path | None:
    named = (r["cfg"].get("studio") or {}).get("checks")
    cands = [r["design"] / named / "report.json"] if named else []
    cands += sorted(r["design"].glob("out*/checks/report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    fresh = [p for p in cands if p.exists() and p.stat().st_mtime > time.time() - 6 * 3600]
    return fresh[0] if fresh else None


def step_gym(rep: Report, a, rs) -> None:
    wanted = {Path((r["cfg"].get("gym") or {}).get("manifest", "")).stem for r in rs if not a.robot or r["id"] in a.robot}
    for m in sorted((REPO / "gym" / "robots").glob("*.toml")):
        if a.robot and m.stem not in wanted:
            continue
        mj = tomllib.loads(m.read_text()).get("mjcf")
        if mj and not (m.parent / mj).resolve().exists():
            rep.add("gym", m.stem, True, "MJCF not built: skipped")
            continue
        t = time.time()
        code, log = run([str(REPO / ".venv" / "bin" / "robogym"), "check", m.stem], cwd=REPO / "gym", timeout=a.timeout)
        rep.add("gym", m.stem, code == 0, log.strip().splitlines()[-1][:90] if code == 0 and log.strip() else "",
                time.time() - t, log)


def step_parts(rep: Report, a, rs) -> None:
    for r in _designs(rs, a):
        parts = (r["cfg"].get("studio") or {}).get("parts")
        if not parts or not (r["design"] / "checks_config.py").exists() or r["id"].startswith("mico"):
            continue
        t = time.time()
        code, log = run([PY, "-m", "tools.export_parts", str(r["design"].relative_to(REPO))], timeout=a.timeout)
        made = (r["dir"] / parts / "parts.json")
        n = len(json.loads(made.read_text()).get("parts", [])) if code == 0 and made.exists() else 0
        rep.add("parts", r["id"], code == 0 and n > 0, f"{n} parts", time.time() - t, log)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str, timeout: float) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:                       # noqa: BLE001 (a refused connection, a timeout: the row says which)
        return 0, str(e).encode()


def step_studio(rep: Report, a, rs) -> None:
    port = _free_port()
    log = OUT / "studio.log"
    with open(log, "w") as fh:
        proc = subprocess.Popen([PY, "-m", "studio", "--no-browser", "--port", str(port)], cwd=REPO, stdout=fh,
                                stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        t = time.time()
        while time.time() - t < 120 and _get(base + "/api/robots", 5)[0] != 200:
            time.sleep(1)
        code, body = _get(base + "/api/robots", 10)
        listed = {r["id"] for r in json.loads(body)} if code == 200 else set()
        shown = [r for r in rs if (r["cfg"].get("studio") or {}).get("adapter")
                 and not (r["cfg"].get("studio") or {}).get("hidden")]          # hidden ones stay off the menu
        rep.add("studio", "/api/robots", code == 200 and {r["id"] for r in shown} <= listed,
                f"{len(listed)} robots", time.time() - t, log.read_text()[-2000:])
        for r in shown:
            if a.robot and r["id"] not in a.robot:
                continue
            t, bad = time.time(), []
            st = r["cfg"].get("studio") or {}
            if st.get("adapter") == "design" and not st.get("mjcf"):   # a concept: no model yet, its documents only
                routes = ["checks", "build/bom"]
            else:
                routes = ["robot", "checks", "build/bom"] + ([] if a.fast else ["model"])
            if st.get("electronics") or (r["dir"] / "electronics.json").exists():
                routes.append("electronics")
            for route in routes:
                c, b = _get(f"{base}/api/r/{r['id']}/{route}", a.timeout or 900)
                if c != 200:
                    bad.append(f"/{route} {c}: {b[:160].decode(errors='replace')}")
            rep.add("studio", r["id"], not bad, ", ".join(routes) if not bad else "; ".join(bad), time.time() - t)
            if not a.fast:
                _live(rep, base, r["id"], a.timeout or 900)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _live(rep: Report, base: str, rid: str, timeout: float) -> None:
    """Policies: open the robot's live session, load its newest compatible policy and see it step. A broken live session
    (e.g. a first task the robot cannot run) passes every route above and fails only here."""
    code, body = _get(f"{base}/api/r/{rid}/runs", timeout)
    runs = [x for x in json.loads(body) if x.get("compatible", True) and x.get("checkpoints")] if code == 200 else []
    if not runs:
        rep.add("studio", f"{rid} policies", True, "no trained policy: skipped")
        return
    run = max(runs, key=lambda x: x.get("modified", 0))["name"]
    code, body = _get(f"{base}/api/r/{rid}/runs/{run}/checkpoints", timeout)
    cks = [c for c in json.loads(body) if c.get("compatible", True)] if code == 200 else []
    if not cks:
        rep.add("studio", f"{rid} policies", False, f"{run}: no compatible checkpoint ({code})")
        return
    try:
        from websockets.sync.client import connect
    except ImportError:
        rep.add("studio", f"{rid} policies", True, "websockets not installed: skipped")
        return
    t, frames, errors = time.time(), 0, []
    try:
        with connect(base.replace("http", "ws") + f"/ws/r/{rid}/live", open_timeout=timeout) as ws:
            ws.send(json.dumps({"type": "policy", "run": run, "file": cks[-1]["file"]}))
            end = time.time() + 60
            while time.time() < end and frames < 50:
                msg = json.loads(ws.recv(timeout=timeout))
                if msg.get("type") == "error":
                    errors.append(msg.get("message", "")[:200])
                    break
                frames += msg.get("type") == "frame"
    except Exception as e:  # noqa: BLE001 (a refused or dropped connection is the finding)
        errors.append(f"{type(e).__name__}: {e}"[:200])
    rep.add("studio", f"{rid} policies", frames >= 50 and not errors,
            f"{run}/{cks[-1]['file']}: {frames} frames" + (f"; {errors[0]}" if errors else ""), time.time() - t)


def step_sync(rep: Report, a) -> None:
    src = Path(a.robot_lab).expanduser()
    if not src.exists():
        rep.add("sync", "robot-lab", True, f"{src} not found: skipped")
        return
    t = time.time()
    code, log = run([PY, "tools/sync_robot_lab.py", "--from", str(src)])
    conflicts = [ln for ln in log.splitlines() if ln.startswith("CONFLICT")]
    pending = [ln for ln in log.splitlines() if ln.split(" ", 1)[0] in ("new", "changed", "merged")]
    rep.add("sync", "robot-lab", code == 0 and not conflicts,
            f"{len(pending)} file(s) to bring over, {len(conflicts)} conflict(s)", time.time() - t, log)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help=f"comma-separated steps: {', '.join(STEPS)}")
    ap.add_argument("--skip", default="", help="comma-separated steps to leave out")
    ap.add_argument("--no-build", action="store_true", help="use the generated outputs on disk (skips 'build')")
    ap.add_argument("--fast", action="store_true", help="Studio: leave out /model (the refine's takes minutes)")
    ap.add_argument("--robot", action="append", help="robot.toml id (repeatable): only these robots")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per command (default 3600)")
    ap.add_argument("--robot-lab", default="~/Documents/robot-lab", help="robot-lab checkout for the sync step")
    a = ap.parse_args()
    want = [s for s in (a.only.split(",") if a.only else STEPS) if s not in a.skip.split(",")]
    if a.no_build and "build" in want:
        want.remove("build")
    unknown = set(want) - set(STEPS)
    if unknown:
        ap.error(f"no step named {', '.join(sorted(unknown))}")
    OUT.mkdir(parents=True, exist_ok=True)
    rs, rep, t0 = robots(), Report(), time.time()
    for s in STEPS:
        if s not in want:
            continue
        fn = globals()["step_" + s.replace("-", "_")]
        fn(rep, a, rs) if fn.__code__.co_argcount == 3 else fn(rep, a)
    (OUT / "report.json").write_text(json.dumps({"when": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": want,
                                                 "seconds": round(time.time() - t0, 1), "rows": rep.rows}, indent=1))
    print(f"\n{len(rep.rows) - len(rep.failed)} of {len(rep.rows)} ok in {time.time() - t0:.0f} s -> "
          f"{(OUT / 'report.json').relative_to(REPO)}")
    for r in rep.failed:
        print(f"\nFAIL {r['step']} {r['item']}: {r['note']}\n{r['log'][-1500:]}")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
