"""Steps/s of the MJX env on the GPU for a few solver settings (the physics dominates training time).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/bench_mjx.py --n-envs 8192 --impl warp,jax
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from mico.mjx_env import MicoWalkMjx, wrap_for_training  # noqa: E402


def bench(n_envs: int, iterations: int | None, ls: int | None, wrapped: bool, impl: str, steps: int = 50) -> float:
    env = MicoWalkMjx(solver_iterations=iterations, ls_iterations=ls, impl=impl, max_envs=n_envs)
    e = wrap_for_training(env, episode_length=env.max_steps) if wrapped else None
    keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
    reset = jax.jit(e.reset if wrapped else jax.vmap(env.reset))
    step1 = e.step if wrapped else jax.vmap(env.step)

    @jax.jit
    def run(state):
        def body(s, k):
            a = jax.random.uniform(k, (n_envs, env.action_size), minval=-0.3, maxval=0.3)
            return step1(s, a), ()
        return jax.lax.scan(body, state, jax.random.split(jax.random.PRNGKey(1), steps))[0]

    state = reset(keys)
    jax.block_until_ready(run(state))  # compile
    t = time.perf_counter()
    state = jax.block_until_ready(run(state))
    return n_envs * steps / (time.perf_counter() - t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-envs", type=int, default=8192)
    p.add_argument("--solver", default="100/50,10/10,4/8,2/4", help="Newton/line-search iteration caps")
    p.add_argument("--no-reset", action="store_true", help="also measure without auto-reset")
    p.add_argument("--impl", default="warp,jax", help="physics backends to compare")
    args = p.parse_args()
    print(jax.devices(), flush=True)
    for impl in args.impl.split(","):
        for spec in args.solver.split(","):
            it, ls = (int(x) for x in spec.split("/"))
            for wrapped in ((False, True) if args.no_reset else (True,)):
                label = f"{impl}, {args.n_envs} envs, solver {it}/{ls}, {'with' if wrapped else 'without'} auto-reset"
                print(f"{label:<56}: {bench(args.n_envs, it, ls, wrapped, impl):>10,.0f} env steps/s", flush=True)
