"""The live training stream Robot Studio draws: every streamed world's pose, as the trainer steps it.

runs/<run>/stream.json holds {n_envs, nq, row_size}; runs/<run>/stream.bin is a float64 array (n_envs, row_size),
memory-mapped and rewritten in place every control step. A row is qpos (nq), the command (3: forward and sideways
m/s, turn rad/s), the episode's time (s) and the wall-clock time of the world's last fall (s since the epoch). This
is the layout Mico's trainers write (studio/studio/robot.py), so one Training view serves every robot.

On the GPU backend the rows come from the device: each step's are copied into pinned host memory without waiting,
and written one step later, once that copy has landed, so the stream never makes the host wait on the current step.

The last CLIP_S seconds of rows are also kept in a ring and written every CLIP_EVERY_S as runs/<run>/stream_clip.bin
(float32, steps x n_envs x row_size, oldest first) with stream_clip.json ({n_envs, nq, row_size, steps, dt,
written_at}), each replaced whole: a run on another machine, whose stream.bin is only copied every few seconds, still
has every step of a recent stretch for Robot Studio to replay in real time (2026-10-21: its live recording never got
past 0% for GPU runs).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np


CLIP_S = 10.0          # s of every streamed world's rows kept for a replay
CLIP_EVERY_S = 20.0    # s of wall clock between two writes of it


def row_size(nq: int) -> int:
    return nq + 5


class Stream:
    def __init__(self, run_dir: Path, n_envs: int, nq: int, dt: float | None = None):
        self.n, self.nq = n_envs, nq
        self.dir, self.dt = run_dir, dt
        self.ring = np.zeros((max(1, int(round(CLIP_S / dt))) if dt else 0, n_envs, row_size(nq)), np.float32)
        self.filled, self.head, self.clip_at = 0, 0, time.time()
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "stream.bin"
        np.memmap(path, dtype=np.float64, mode="w+", shape=(n_envs, row_size(nq))).flush()
        (run_dir / "stream.json").write_text(json.dumps({"n_envs": n_envs, "nq": nq, "row_size": row_size(nq)}))
        self.rows = np.memmap(path, dtype=np.float64, mode="r+", shape=(n_envs, row_size(nq)))
        self.last_fall = np.zeros(n_envs)
        self._pinned = None

    def write(self, qpos, command, episode_time, fell) -> None:
        """The first n_envs worlds of a batch; `fell` marks worlds that fell on this step."""
        if not isinstance(qpos, np.ndarray) and hasattr(qpos, "device"):
            self._write_torch(qpos, command, episode_time, fell)
            return
        n, nq = self.n, self.nq
        self.last_fall[np.asarray(fell[:n], bool)] = time.time()
        self.rows[:, :nq] = qpos[:n]
        self.rows[:, nq:nq + 3] = command[:n]
        self.rows[:, nq + 3] = episode_time[:n]
        self.rows[:, nq + 4] = self.last_fall
        self._keep()

    def _apply(self, rows: np.ndarray) -> None:
        nq = self.nq
        self.last_fall[rows[:, nq + 4] > 0.5] = time.time()
        self.rows[:, :nq + 4] = rows[:, :nq + 4]
        self.rows[:, nq + 4] = self.last_fall
        self._keep()

    def _keep(self) -> None:
        """This step's rows into the ring; every CLIP_EVERY_S, the ring to stream_clip.bin (replaced whole)."""
        if not len(self.ring):
            return
        self.ring[self.head] = self.rows
        self.head = (self.head + 1) % len(self.ring)
        self.filled = min(self.filled + 1, len(self.ring))
        if self.filled == len(self.ring) and time.time() - self.clip_at >= CLIP_EVERY_S:
            self.clip_at = time.time()
            self.write_clip()

    def write_clip(self) -> None:
        clip = np.concatenate([self.ring[self.head:], self.ring[:self.head]])[-self.filled:]
        tmp = self.dir / "stream_clip.bin.tmp"
        clip.tofile(tmp)
        os.replace(tmp, self.dir / "stream_clip.bin")
        meta = {"n_envs": self.n, "nq": self.nq, "row_size": row_size(self.nq), "steps": int(len(clip)),
                "dt": self.dt, "written_at": time.time()}
        (self.dir / "stream_clip.json.tmp").write_text(json.dumps(meta))
        os.replace(self.dir / "stream_clip.json.tmp", self.dir / "stream_clip.json")

    def _write_torch(self, qpos, command, episode_time, fell) -> None:
        import torch

        n = self.n
        rows = torch.cat([qpos[:n].double(), command[:n].double(), episode_time[:n, None].double(),
                          fell[:n, None].double()], 1)
        if rows.device.type != "cuda":
            self._apply(rows.numpy())
            return
        if self._pinned is None:
            self._pinned = [torch.empty(rows.shape, dtype=torch.float64, pin_memory=True) for _ in range(2)]
            self._events = [torch.cuda.Event(), torch.cuda.Event()]
            self._pending = [False, False]
            self._k = 0
        k, prev = self._k, 1 - self._k
        self._pinned[k].copy_(rows, non_blocking=True)
        self._events[k].record()
        self._pending[k] = True
        if self._pending[prev]:
            self._events[prev].synchronize()            # the previous step's copy: done by now, or nearly
            self._apply(self._pinned[prev].numpy())
            self._pending[prev] = False
        self._k = prev
