"""Load trained policies (through the robot's run format, cached) for the live session. One PolicyStore per robot."""

from __future__ import annotations

import threading
from collections import OrderedDict


class PolicyStore:
    """What a live session may ask about runs and policies (studio.live.LiveSession and robot subclasses):
    load(run, file) -> policy (.act(obs)), task(run), best(run), runs()."""

    def __init__(self, runs):
        """`runs` is the robot's studio.runs.RunStore."""
        self._runs = runs
        self.robot = runs.robot
        self._cache: OrderedDict[tuple, object] = OrderedDict()
        self._lock = threading.Lock()

    def load(self, run: str, file: str):
        """A policy (.act(obs) -> action) for a checkpoint of a run, loaded by the robot's run format and cached by
        file and modification time."""
        store = self._runs
        ck = next((c for c in store.checkpoints(run) if c["file"] == file), None)
        if ck is None:
            raise FileNotFoundError(f"no checkpoint {file!r} in run {run!r}")
        if not ck["compatible"]:
            raise ValueError(f"{run}/{file} was trained with {ck.get('obs_dim')} observations, the current env has "
                             f"{self.robot.obs_dim()}: it was trained on an older version of the env")
        d = store.run_dir(run)
        key = (run, file, *(f.stat().st_mtime for f in store.format.policy_files(d, ck)))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        pol = store.format.load_policy(d, ck)
        with self._lock:
            self._cache[key] = pol
            while len(self._cache) > 8:
                self._cache.popitem(last=False)
        return pol

    def task(self, run: str) -> str:
        return self._runs.run_task(run)

    def best(self, run: str) -> dict | None:
        return self._runs.best_checkpoint(run)

    def runs(self) -> list[dict]:
        return self._runs.list_runs()

    def live_session(self):
        return self.robot.live_session(self)
