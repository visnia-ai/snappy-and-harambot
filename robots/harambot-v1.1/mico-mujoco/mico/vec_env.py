"""SubprocVecEnv that steps several environments in each worker process.

SB3's SubprocVecEnv runs one env per process, so the training process does a pipe round trip per env per
step. MicoWalkEnv steps in ~0.2 ms, cheaper than that round trip, so with one env per worker the training
process is the bottleneck and the workers sit mostly idle. Grouping envs cuts the round trips to one per
worker per step. Same semantics as SubprocVecEnv (auto-reset, terminal_observation, seeds, options).
"""

from __future__ import annotations

import multiprocessing as mp
import signal
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv, VecEnvIndices
from stable_baselines3.common.vec_env.patch_gym import _patch_env


def _worker(remote, parent_remote, env_fns: CloudpickleWrapper) -> None:  # noqa: C901
    from stable_baselines3.common.env_util import is_wrapped

    # Ctrl-C is handled by the training process, which then closes the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent_remote.close()
    envs = [_patch_env(fn()) for fn in env_fns.var]
    reset_infos: list[dict] = [{} for _ in envs]
    while True:
        try:
            cmd, data = remote.recv()
        except EOFError:
            break
        if cmd == "step":
            out = []
            for i, (env, action) in enumerate(zip(envs, data, strict=True)):
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["terminal_observation"] = obs
                    obs, reset_infos[i] = env.reset()
                out.append((obs, reward, done, info, reset_infos[i]))
            remote.send(out)
        elif cmd == "reset":
            out = []
            for i, (env, (seed, options)) in enumerate(zip(envs, data, strict=True)):
                obs, reset_infos[i] = env.reset(seed=seed, **({"options": options} if options else {}))
                out.append((obs, reset_infos[i]))
            remote.send(out)
        elif cmd == "close":
            for env in envs:
                env.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send((envs[0].observation_space, envs[0].action_space))
        else:  # per-env calls: data = (local indices, payload)
            idx, payload = data
            targets = [envs[i] for i in idx]
            if cmd == "render":
                remote.send([env.render() for env in targets])
            elif cmd == "env_method":
                name, args, kwargs = payload
                remote.send([env.get_wrapper_attr(name)(*args, **kwargs) for env in targets])
            elif cmd == "get_attr":
                remote.send([env.get_wrapper_attr(payload) for env in targets])
            elif cmd == "has_attr":
                res = []
                for env in targets:
                    try:
                        env.get_wrapper_attr(payload)
                        res.append(True)
                    except AttributeError:
                        res.append(False)
                remote.send(res)
            elif cmd == "set_attr":
                for env in targets:
                    setattr(env, payload[0], payload[1])
                remote.send(None)
            elif cmd == "is_wrapped":
                remote.send([is_wrapped(env, payload) for env in targets])
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the worker")


class BatchedSubprocVecEnv(VecEnv):
    """`len(env_fns)` envs spread as evenly as possible over `n_workers` processes."""

    def __init__(self, env_fns: list[Callable[[], gym.Env]], n_workers: int, start_method: str | None = None):
        self.waiting = False
        self.closed = False
        n_envs = len(env_fns)
        n_workers = max(1, min(n_workers, n_envs))
        bounds = np.linspace(0, n_envs, n_workers + 1).round().astype(int)
        self.slices = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
        self._where = [(w, i - s.start) for w, s in enumerate(self.slices) for i in range(s.start, s.stop)]

        if start_method is None:
            start_method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(start_method)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(n_workers)], strict=True)
        self.processes = []
        for work_remote, remote, s in zip(work_remotes, self.remotes, self.slices, strict=True):
            # daemon: if the training process dies, the workers go with it
            process = ctx.Process(target=_worker, args=(work_remote, remote, CloudpickleWrapper(env_fns[s])), daemon=True)
            process.start()
            self.processes.append(process)
            work_remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        super().__init__(n_envs, observation_space, action_space)

    @property
    def n_workers(self) -> int:
        return len(self.remotes)

    def step_async(self, actions: np.ndarray) -> None:
        for remote, s in zip(self.remotes, self.slices, strict=True):
            remote.send(("step", actions[s]))
        self.waiting = True

    def step_wait(self):
        results = [r for remote in self.remotes for r in remote.recv()]
        self.waiting = False
        obs, rews, dones, infos, reset_infos = zip(*results, strict=True)
        self.reset_infos = list(reset_infos)
        return np.stack(obs), np.stack(rews), np.stack(dones), list(infos)

    def reset(self):
        for remote, s in zip(self.remotes, self.slices, strict=True):
            remote.send(("reset", list(zip(self._seeds[s], self._options[s], strict=True))))
        results = [r for remote in self.remotes for r in remote.recv()]
        obs, reset_infos = zip(*results, strict=True)
        self.reset_infos = list(reset_infos)
        self._reset_seeds()
        self._reset_options()
        return np.stack(obs)

    def close(self) -> None:
        if self.closed:
            return
        try:
            if self.waiting:
                for remote in self.remotes:
                    remote.recv()
            for remote in self.remotes:
                remote.send(("close", None))
        except (BrokenPipeError, EOFError):
            pass  # a worker already died
        for process in self.processes:
            process.join(timeout=10)
        self.closed = True

    def _per_env(self, cmd: str, payload: Any, indices: VecEnvIndices) -> list[Any]:
        """Send a per-env command to the workers holding `indices`, results in the order of `indices`."""
        idx = list(self._get_indices(indices))
        by_worker: dict[int, list[int]] = {}
        for i in idx:
            w, j = self._where[i]
            by_worker.setdefault(w, []).append(j)
        for w, local in by_worker.items():
            self.remotes[w].send((cmd, (local, payload)))
        out = {}
        for w, local in by_worker.items():
            res = self.remotes[w].recv()
            if res is not None:
                out.update({(w, j): r for j, r in zip(local, res, strict=True)})
        return [out.get(self._where[i]) for i in idx]

    def get_images(self) -> Sequence[np.ndarray | None]:
        return self._per_env("render", None, None)

    def has_attr(self, attr_name: str) -> bool:
        return all(self._per_env("has_attr", attr_name, None))

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        return self._per_env("get_attr", attr_name, indices)

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        self._per_env("set_attr", (attr_name, value), indices)

    def env_method(self, method_name: str, *method_args, indices: VecEnvIndices = None, **method_kwargs) -> list[Any]:
        return self._per_env("env_method", (method_name, method_args, method_kwargs), indices)

    def env_is_wrapped(self, wrapper_class: type[gym.Wrapper], indices: VecEnvIndices = None) -> list[bool]:
        return self._per_env("is_wrapped", wrapper_class, indices)
