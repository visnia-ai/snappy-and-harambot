"""Rebuild and reload a robot's model when its sources change, and tell the browsers.

A change to one of the robot's build sources (Robot.source_dirs + Robot.is_source, e.g. mico/*.py and the CAD
export) runs Robot.build_command in a fresh interpreter, so it runs the code as it is on disk now, and that
rewrites the model files. A change to what the server reads (Robot.model_dir, the CAD parts), whether from that
build or from running a builder or exporter by hand, recompiles the model and pushes the new version over
/ws/r/<robot>/model; the web app then reloads it. One ModelWatch per robot, started when the robot is first opened.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path

from watchfiles import awatch

log = logging.getLogger("uvicorn.error")
QUIET_MS = 1500


class ModelWatch:
    def __init__(self, robot, info):
        """`robot` is the adapter (studio.robot.Robot), `info` its studio.model_info.ModelInfo."""
        self.robot, self.info = robot, info
        self.root = robot.root
        self.assets = robot.model_dir or robot.scene_xml.parent
        self.parts = tuple(p for p in (robot.parts_json, robot.parts_bin, *getattr(robot, "model_inputs", ())) if p)
        self.version = self._fingerprint()
        self.error: str | None = None
        self._subscribers: set[asyncio.Queue] = set()
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------------------------------------ files
    def _rel(self, p: Path) -> str:
        """A path for messages and fingerprints: relative to the robot's root when it is under it (a robot's model may
        live elsewhere, e.g. in its design folder's out/)."""
        return str(p.relative_to(self.root)) if p.is_relative_to(self.root) else str(p)

    def _is_source(self, p: Path) -> bool:
        if self.robot.build_command is None or p.name.startswith(".") or p.is_relative_to(self.assets):
            return False  # (editors' hidden temp files)
        return self.robot.is_source(p)

    def _is_output(self, p: Path) -> bool:
        if p.name.startswith(("_", ".")):  # e.g. _keyframes_tmp.xml while a builder runs
            return False
        return p.is_relative_to(self.assets) or p in self.parts

    def _fingerprint(self) -> str:
        """Hash of every file the server reads the model from: the version the browsers compare."""
        h = hashlib.sha1()
        files = []
        if self.assets.exists():  # a design whose model is not built yet has no folder
            files = sorted(f for f in self.assets.rglob("*") if f.is_file() and self._is_output(f))
        files += [f for f in self.parts if f.exists()]
        for f in files:
            h.update(self._rel(f).encode())
            h.update(f.read_bytes())
        return h.hexdigest()[:12]

    def _stale(self) -> bool:
        """Whether a source is newer than the built model (it changed while the studio was not running)."""
        robot = self.robot
        if robot.build_command is None:
            return False
        built = robot.built_file or robot.scene_xml
        if not built.exists():
            return True
        t = built.stat().st_mtime
        sources = [f for d in robot.source_dirs if d.exists()
                   for f in d.rglob("*") if f.is_file() and self._is_source(f)]
        return any(f.stat().st_mtime > t for f in sources)

    # ------------------------------------------------------------------------------------------ browsers
    def state(self) -> dict:
        return {"type": "model", "version": self.version, "error": self.error}

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait(self.state())
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def start(self) -> None:
        """Watch from now on (on the running event loop); a second call does nothing."""
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self.run())

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()

    async def run(self) -> None:
        robot = self.robot
        if await asyncio.to_thread(self._stale):
            await self._update(build="sources changed since the last build")
        dirs = {d for d in (*robot.source_dirs, self.assets, *(p.parent for p in self.parts)) if d.exists()}
        dirs = [d for d in dirs if not any(d != o and d.is_relative_to(o) for o in dirs)]  # outermost only
        if not dirs:
            return
        watched = lambda _c, p: self._is_source(Path(p)) or self._is_output(Path(p))  # noqa: E731
        # Wait until the files have been quiet for QUIET_MS: a CAD export writes for a while, and building
        # from half of it fails.
        async for changes in awatch(*dirs, watch_filter=watched, step=QUIET_MS, debounce=120_000):
            sources = sorted(self._rel(Path(p)) for _, p in changes if self._is_source(Path(p)))
            await self._update(build=", ".join(sources) if sources else None)

    async def _update(self, build: str | None) -> None:
        before = self.state()
        if build and self.robot.build_command is not None:
            log.info("%s: model sources changed (%s): rebuilding", self.robot.name, build)
            proc = await asyncio.create_subprocess_exec(
                *self.robot.build_command, cwd=self.root,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            out, _ = await proc.communicate()
            if proc.returncode:
                self.error = "model build failed:\n" + out.decode(errors="replace").strip()[-4000:]
                log.warning(self.error)
            else:
                self.error = None
        if not (build and self.error):
            await self._reload()
        if self.state() != before:
            for q in self._subscribers:
                q.put_nowait(self.state())

    async def _reload(self) -> None:
        version = await asyncio.to_thread(self._fingerprint)
        if version == self.version:
            return
        self.info.reload()
        try:  # compile now: the browsers' requests are then instant, and a broken model is reported here
            await asyncio.to_thread(lambda: (self.info.model_json(), self.info.mesh_blob(), self.info.parts_json()))
        except Exception as e:
            self.error = f"model failed to load: {e}"
            log.warning(self.error)
            return
        self.error = None
        self.version = version
        log.info("%s: model reloaded (version %s)", self.robot.name, version)
