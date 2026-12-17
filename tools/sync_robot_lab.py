"""Bring robot-lab's latest work into this repository, and rewrite robot-lab's paths to this layout.

robot-lab (~/Documents/robot-lab, no remote) keeps evolving in its own design sessions while this repository takes
over. Until those sessions move here, run this before pushing:

    .venv/bin/python tools/sync_robot_lab.py --from ~/Documents/robot-lab            # dry run: what would change
    .venv/bin/python tools/sync_robot_lab.py --from ~/Documents/robot-lab --apply    # commit and merge it

What it copies: robot-lab's tracked and untracked files (not its ignored ones), with designs/<x>/ landing in
robots/<x>/ and designs/PARTS.md in parts/PARTS.md. Generated files are skipped wherever they sit: out*/ folders (also
inside history/ snapshots), build logs, pickles, and .brep kernel dumps (a snapshot's Python rebuilds them). robot-lab's own agent
docs (AGENTS.md, CLAUDE.md, README.md) and its pyproject/uv.lock are not copied: this repository has its own.
Then every copied text file gets the path rewrite (`rewrite_paths`), except archival folders (history/, vendor
records), which keep the paths they were written with.

`--rewrite-only` applies the path rewrite to this repository's own files without copying anything.

Merging: robot-lab's files are committed, as they are now, onto the branch `robot-lab-mirror` (a vendor branch: it
starts at the import, IMPORT, and holds robot-lab's tree as of each sync), and that branch is merged into the current
one with git. So git takes the last synced state as the base of every file: a file only robot-lab changed is taken, a
file only this repository changed stays (e.g. gym/robots/crab-xl.toml's calibrated XL330 reference), and a file both
changed is merged line by line. The dry run predicts the merge (`git merge-tree`) without touching the working tree;
--apply refuses when it would conflict (listing the files) unless --allow-conflicts, which leaves git's usual
conflict markers to resolve or `git merge --abort`. A file robot-lab deleted is listed, not deleted. The mirror branch
is local machinery for these syncs; without it, the next sync starts again from the import.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
IMPORT = "3b26047"   # robot-lab's working tree as imported (2333271), moved under robots/: the base of every merge

# robot-lab path -> path here. Order matters: the specific rules first.
RULES = [
    (re.compile(r"(?<![\w-])designs/PARTS\.md"), "parts/PARTS.md"),
    (re.compile(r"(?<![\w-])designs/"), "robots/"),
    (re.compile(r"(?<![\w-])monkey/mico-mujoco"), "robots/mico/mico-mujoco"),
    (re.compile(r"(?<![\w-])monkey/"), "robots/mico/"),
]
TEXT = {".py", ".md", ".toml", ".json", ".txt", ".html", ".js", ".ts", ".tsx", ".sh", ".cfg", ".yaml", ".yml"}
ARCHIVAL = ("/history/", "/vendor/", "/reference/")      # records of what was: their paths stay as written
NOT_COPIED = {"AGENTS.md", "CLAUDE.md", "README.md", "pyproject.toml", "uv.lock", ".gitignore"}
SKIP = (re.compile(r"^designs/[^/]+/concepts/out/"), re.compile(r"\.pkl$"), re.compile(r"(^|/)\.DS_Store$"),
        re.compile(r"^unification/"), re.compile(r"(^|/)\.claude/"), re.compile(r"^designs/[^/]+/out[^/]*\.log$"),
        re.compile(r"(^|/)out(_[^/]*)?/"), re.compile(r"\.brep$"),      # generated: out*/ anywhere, CAD kernel dumps
        re.compile(r"(^|/)MUJOCO_LOG\.TXT$"))


def target(rel: str) -> str:
    """Where a robot-lab file goes here."""
    if rel == "designs/PARTS.md":
        return "parts/PARTS.md"
    if rel.startswith("designs/"):
        return "robots/" + rel[len("designs/"):]
    return rel


def rewrite_paths(text: str) -> str:
    for pattern, repl in RULES:
        text = pattern.sub(repl, text)
    return text


def rewritable(rel: str) -> bool:
    if "/docs/" in "/" + rel and rel.endswith(".json"):       # iteration reports and manifests: records too
        return False
    return Path(rel).suffix in TEXT and not any(a in "/" + rel for a in ARCHIVAL)


def robot_lab_files(src: Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(src), "ls-files", "-co", "--exclude-standard"], check=True,
                         capture_output=True, text=True).stdout.splitlines()
    return [f for f in out if f not in NOT_COPIED and not any(p.search(f) for p in SKIP) and (src / f).is_file()]


MIRROR = "robot-lab-mirror"


def git(*args: str, env: dict | None = None, data: bytes | None = None, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(REPO), *args], input=data, capture_output=True,
                       env={**os.environ, **(env or {})})
    if check and r.returncode:
        raise SystemExit(f"git {' '.join(args)}: {r.stderr.decode().strip()}")
    return r.stdout.decode()


def _rewritten(rel: str, data: bytes) -> bytes:
    if rewritable(rel):
        try:
            return rewrite_paths(data.decode()).encode()
        except UnicodeDecodeError:
            pass
    return data


def mirror_tip(src: Path) -> str:
    """The mirror branch's commit. The first time: the import with robot-lab's files path-rewritten, as this repository
    saw them after the rewrite (IMPORT itself predates it, so every rewritten file would look changed)."""
    tip = git("rev-parse", "--verify", "-q", f"refs/heads/{MIRROR}", check=False).strip()
    if tip:
        return tip
    have = {ln.split("\t", 1)[1] for ln in git("ls-tree", "-r", IMPORT).splitlines()}
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git("read-tree", IMPORT, env=env)
        info = []
        for rel in robot_lab_files(src):
            t = target(rel)
            if t in have and rewritable(rel):
                old = subprocess.run(["git", "-C", str(REPO), "show", f"{IMPORT}:{t}"], capture_output=True).stdout
                new = _rewritten(rel, old)
                if new != old:
                    sha = git("hash-object", "-w", f"--path={t}", "--stdin", data=new).strip()
                    info.append(f"100644 {sha}\t{t}")
        if info:
            git("update-index", "--index-info", env=env, data=("\n".join(info) + "\n").encode())
        tree = git("write-tree", env=env).strip()
    tip = git("commit-tree", tree, "-p", IMPORT, "-m", "robot-lab as imported, with this layout's paths").strip()
    git("update-ref", f"refs/heads/{MIRROR}", tip)
    return tip


def snapshot(src: Path) -> tuple[str, str, list[str]]:
    """A commit on top of the mirror's tip holding robot-lab's files as they are now (the branch is not moved):
    (tip, new commit, files robot-lab no longer has that an earlier sync brought)."""
    tip = mirror_tip(src)
    files = robot_lab_files(src)
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git("read-tree", tip, env=env)
        info = []
        for rel in files:
            # --path applies the path's filters, so a file Git LFS tracks (.gitattributes) is stored as its pointer
            sha = git("hash-object", "-w", f"--path={target(rel)}", "--stdin",
                      data=_rewritten(rel, (src / rel).read_bytes())).strip()
            mode = "100755" if os.access(src / rel, os.X_OK) else "100644"
            info.append(f"{mode} {sha}\t{target(rel)}")
        git("update-index", "--add", "--index-info", env=env, data=("\n".join(info) + "\n").encode())
        tree = git("write-tree", env=env).strip()
    if tree == git("rev-parse", f"{tip}^{{tree}}").strip():
        return tip, tip, []
    when = time.strftime("%Y-%m-%d %H:%M")
    new = git("commit-tree", tree, "-p", tip, "-m", f"robot-lab as of {when} (tools/sync_robot_lab.py)").strip()
    synced = {ln.split("\t", 1)[1] for ln in git("diff", "--name-status", IMPORT, tip).splitlines()
              if ln[:1] in "AM"}
    gone = sorted(synced - {target(r) for r in files})
    return tip, new, gone


def sync(src: Path, apply: bool, allow_conflicts: bool = False) -> int:
    tip, new, gone = snapshot(src)
    for g in gone:
        print("robot-lab no longer has (delete by hand if it should go) " + g)
    if new == tip:
        print("robot-lab has nothing new since the last sync")
        return 0
    changes = [ln.split("\t") for ln in git("diff", "--name-status", tip, new).splitlines()]
    out = git("merge-tree", "--write-tree", "--name-only", "--no-messages", "HEAD", new, check=False).splitlines()
    conflicts = [c for c in out[1:] if c.strip()]
    for status, path in changes:
        print({"A": "new     ", "M": "changed ", "D": "deleted "}.get(status[0], status + " ") + path)
    for c in dict.fromkeys(conflicts):
        print("CONFLICT (merge by hand) " + c)
    if apply:
        if conflicts and not allow_conflicts:
            raise SystemExit(f"{len(set(conflicts))} conflict(s): nothing written (--allow-conflicts to merge anyway)")
        git("update-ref", f"refs/heads/{MIRROR}", new, tip)
        r = subprocess.run(["git", "-C", str(REPO), "merge", "--no-ff", "--no-edit", "-m",
                            f"Sync robot-lab's work ({time.strftime('%Y-%m-%d %H:%M')}, tools/sync_robot_lab.py)",
                            MIRROR])
        if r.returncode:
            raise SystemExit("the merge stopped: resolve the conflicts and commit, or `git merge --abort`")
    return len(changes)


def rewrite_here(apply: bool) -> int:
    files = subprocess.run(["git", "-C", str(REPO), "ls-files"], check=True, capture_output=True,
                           text=True).stdout.splitlines()
    changed = 0
    for rel in files:
        p = REPO / rel
        if not rewritable(rel) or not p.is_file() or rel.startswith("tools/sync_robot_lab.py"):
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        new = rewrite_paths(text)
        if new != text:
            changed += 1
            print("rewrite " + rel)
            if apply:
                p.write_text(new)
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, help="robot-lab checkout")
    ap.add_argument("--apply", action="store_true", help="commit robot-lab's state and merge it (default: list)")
    ap.add_argument("--allow-conflicts", action="store_true", help="merge even when files conflict")
    ap.add_argument("--rewrite-only", action="store_true", help="only rewrite paths in this repository's files")
    a = ap.parse_args()
    if a.rewrite_only:
        n = rewrite_here(a.apply)
    elif a.src:
        n = sync(a.src.expanduser().resolve(), a.apply, a.allow_conflicts)
    else:
        ap.error("--from <robot-lab> or --rewrite-only")
    print(f"{n} file(s) {'changed' if a.apply else 'would change'}")
    sys.exit(0)


if __name__ == "__main__":
    main()
