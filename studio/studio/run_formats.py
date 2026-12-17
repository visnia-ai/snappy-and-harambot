"""How a robot's runs are stored: SB3's layout (the default), and helpers other formats share. No robot is loaded
here, so formats can be used and tested on their own (studio.runs picks the current robot's)."""

from __future__ import annotations

import json
import pickle
import re
import threading
from pathlib import Path

CKPT_RE = re.compile(r"^ckpt_(\d+)_steps\.zip$")
TB_DIR_RE = re.compile(r"^(.+)_(\d+)$")


class Sb3Runs:
    """Runs as SB3 trainers write them (studio/robot.py): ckpt_<steps>_steps.zip + vecnormalize_<steps>.pkl, the
    final model.zip + vecnormalize.pkl, TensorBoard events in runs/<name>_<n>/. A robot whose runs look different
    gives its adapter another `run_format` with these methods."""

    def __init__(self, robot):
        self.robot = robot
        self._obs_dim_cache: dict[tuple, int | None] = {}
        self._metrics_cache: dict[str, tuple[tuple, dict]] = {}
        self._metrics_lock = threading.Lock()

    def obs_dim(self, norm_path: Path) -> int | None:
        """Observation size a policy was trained with (from its VecNormalize stats)."""
        key = (str(norm_path), norm_path.stat().st_mtime)
        if key not in self._obs_dim_cache:
            try:
                with open(norm_path, "rb") as f:
                    self._obs_dim_cache[key] = int(pickle.load(f).observation_space.shape[0])
            except Exception:
                self._obs_dim_cache[key] = None
        return self._obs_dim_cache[key]

    def hidden(self, runs: Path) -> set[str]:
        """Folders of the runs directory that are not runs (TensorBoard event folders)."""
        out = set()
        for p in runs.iterdir():
            m = TB_DIR_RE.match(p.name)
            if m and any(p.glob("events.out.tfevents.*")):
                out.add(p.name)
        return out

    def task(self, d: Path) -> str:
        return self.robot.run_task(d)

    def checkpoints(self, d: Path) -> list[dict]:
        """Policies of a run with their observation-normalisation stats, oldest first; the final model last."""
        out = []
        for f in d.glob("ckpt_*_steps.zip"):
            m = CKPT_RE.match(f.name)
            if m is None:
                continue
            steps = int(m.group(1))
            norm = d / f"vecnormalize_{steps}.pkl"
            if norm.exists():
                out.append({"file": f.name, "norm": norm.name, "steps": steps, "label": f"{steps / 1e6:g}M"})
        out.sort(key=lambda c: c["steps"])
        if (d / "model.zip").exists() and (d / "vecnormalize.pkl").exists():
            out.append({"file": "model.zip", "norm": "vecnormalize.pkl", "steps": None, "label": "final"})
        want = self.robot.obs_dim()
        for c in out:
            c["obs_dim"] = self.obs_dim(d / c["norm"])
            c["compatible"] = want is None or c["obs_dim"] == want
        return out

    def has_final(self, d: Path) -> bool:
        return (d / "model.zip").exists()

    def tb_dirs(self, d: Path) -> list[Path]:
        """SB3 writes TensorBoard events to runs/<name>_<n>/ (a new n per fresh start)."""
        found = []
        for p in d.parent.glob(f"{d.name}_*"):
            m = TB_DIR_RE.match(p.name)
            if p.is_dir() and m and m.group(1) == d.name and any(p.glob("events.out.tfevents.*")):
                found.append((int(m.group(2)), p))
        return [p for _, p in sorted(found)]

    def has_metrics(self, d: Path) -> bool:
        return bool(self.tb_dirs(d))

    def metrics(self, d: Path, max_points: int = 1500) -> dict:
        """All TensorBoard scalars of a run as {tag: [[step...], [value...]]}, merged over its event dirs."""
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        dirs = self.tb_dirs(d)
        stamp = tuple((str(f), f.stat().st_size) for t in dirs for f in sorted(t.glob("events.out.tfevents.*")))
        with self._metrics_lock:
            cached = self._metrics_cache.get(d.name)
            if cached and cached[0] == stamp:
                return cached[1]
        merged: dict[str, dict[int, float]] = {}
        for t in dirs:
            ea = EventAccumulator(str(t), size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ea.Tags()["scalars"]:
                series = merged.setdefault(tag, {})
                for ev in ea.Scalars(tag):
                    series[ev.step] = ev.value
        out = decimate(merged, max_points)
        with self._metrics_lock:
            self._metrics_cache[d.name] = (stamp, out)
        return out

    def report(self, d: Path) -> dict | None:
        """The run's vetting report, if one was written (robogym's format; e.g. robots/mico/mico-mujoco/scripts/vet.py)."""
        try:
            return json.loads((d / "report.json").read_text())
        except (OSError, ValueError):
            return None

    def load_policy(self, d: Path, ck: dict):
        """A policy with .act(obs) -> action for one env."""
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        model = PPO.load(d / ck["file"], device="cpu")
        norm = VecNormalize.load(str(d / ck["norm"]), DummyVecEnv([self.robot.spaces_env]))  # only the spaces matter
        norm.training = False
        return Sb3Policy(model, norm)

    def policy_files(self, d: Path, ck: dict) -> list[Path]:
        """Files a loaded policy depends on (a change reloads it)."""
        return [d / ck["file"], d / ck["norm"]]


class Sb3Policy:
    def __init__(self, model, norm):
        self.model, self.norm = model, norm

    def act(self, obs):
        a, _ = self.model.predict(self.norm.normalize_obs(obs), deterministic=True)
        return a


def decimate(series: dict[str, dict[int, float]], max_points: int = 1500) -> dict:
    """{tag: {step: value}} -> {tag: [[step...], [value...]]}, at most about max_points per tag."""
    out = {}
    for tag, values in series.items():
        steps = sorted(values)
        if not steps:
            continue
        stride = max(1, len(steps) // max_points)
        keep = steps[::stride]
        if keep[-1] != steps[-1]:
            keep.append(steps[-1])
        out[tag] = [keep, [values[s] for s in keep]]
    return out
