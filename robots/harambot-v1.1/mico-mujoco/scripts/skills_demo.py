"""Chain the three skills on one simulated robot with the skill controller (mico/skills.py) and check each step.

    uv run python scripts/skills_demo.py --walk runs/<walk run> --getup runs/<getup run> --posture runs/<posture run>

Scenario: stand, walk, turn, take a small push without falling, sit down, stay seated, stand up, walk again,
get knocked over by a big push and get up. Run over several seeds with domain randomisation and sensor noise; prints what
happened in each and writes a GIF of the first one (--gif).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mico.skills import SkillController, load_policy, make_sim  # noqa: E402


def run_scenario(policies, seed: int, randomize: bool, frames: list | None = None, renderer=None) -> dict:
    env = make_sim(seed=seed, randomize=randomize)
    ctl = SkillController(env, policies, randomize=randomize)
    rng = np.random.default_rng(seed)
    checks: dict[str, bool | None] = {}
    camera = None
    if renderer is not None:
        import mujoco

        camera = mujoco.MjvCamera()
        camera.type, camera.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, env.torso_id
        camera.distance, camera.elevation, camera.azimuth = 0.9, -15.0, 135.0

    def run(seconds: float, until=None) -> bool:
        """Step for up to `seconds`; returns True as soon as until() holds (or at the end if until is None)."""
        for _ in range(int(seconds / env.dt)):
            ctl.step()
            if frames is not None and len(ctl.log) and int(round(ctl.time / env.dt)) % 2 == 0:
                renderer.update_scene(env.data, camera)
                frames.append((renderer.render(), ctl.state))
            if until is not None and until():
                return True
        return until is None

    def stays_up(seconds: float) -> bool:
        return not run(seconds, until=lambda: ctl.state == "getup")

    run(2.0)
    ctl.set_command([0.15, 0.0, 0.0])
    checks["walk 4 s"] = stays_up(4.0)
    ctl.set_command([0.1, 0.0, 0.4])
    checks["turn 3 s"] = stays_up(3.0)
    angle = rng.uniform(0, 2 * np.pi)
    ctl.push(0.25 * np.array([np.cos(angle), np.sin(angle)]))
    checks["small push (0.25 m/s) absorbed"] = stays_up(2.0)
    ctl.set_command([0.0, 0.0, 0.0])
    run(1.0)
    ctl.sit()
    checks["sits down"] = run(6.0, until=lambda: ctl.state == "sitting")
    checks["stays seated 3 s"] = not run(3.0, until=lambda: ctl.state == "getup") if checks["sits down"] else None
    ctl.stand()
    checks["stands up"] = run(8.0, until=lambda: ctl.state == "stand")
    if checks["stands up"]:
        ctl.set_command([0.15, 0.0, 0.0])
        checks["walks again 3 s"] = stays_up(3.0)
        ctl.set_command([0.0, 0.0, 0.0])
        run(1.0)
    else:
        checks["walks again 3 s"] = None
    ctl.push(1.5 * np.array([np.cos(angle), np.sin(angle)]))
    checks["big push (1.5 m/s) knocks it down"] = run(2.0, until=lambda: ctl.state == "getup")
    if checks["big push (1.5 m/s) knocks it down"]:
        t0 = ctl.time
        checks["gets up"] = run(10.0, until=lambda: ctl.state == "stand")
        checks["get-up time (s)"] = round(ctl.time - t0, 1) if checks["gets up"] else None
    return {"seed": seed, "checks": checks, "log": ctl.log}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--walk", type=Path, required=True)
    p.add_argument("--getup", type=Path, required=True)
    p.add_argument("--posture", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--no-randomize", action="store_true", help="nominal robot, no sensor noise")
    p.add_argument("--gif", type=Path, default=None, help="write a GIF of the first seed here")
    args = p.parse_args()

    policies = {t: load_policy(getattr(args, t)) for t in ("walk", "getup", "posture")}
    for t, pol in policies.items():
        if pol.task != t:
            print(f"warning: {pol.label} was trained on {pol.task!r}, used for {t!r}")

    results = []
    for seed in range(args.seeds):
        frames, renderer = None, None
        if seed == 0 and args.gif:
            import mujoco

            frames = []
            renderer = mujoco.Renderer(make_sim().model, 360, 480)
        res = run_scenario(policies, seed, not args.no_randomize, frames, renderer)
        results.append(res)
        print(f"seed {seed}: " + ", ".join(f"{k}: {v}" for k, v in res["checks"].items()))
        print(f"         states: {res['log']}")
        if frames:
            from PIL import Image, ImageDraw

            images = []
            for img, state in frames:
                im = Image.fromarray(img)
                ImageDraw.Draw(im).text((10, 10), state, fill=(255, 255, 255))
                images.append(im)
            args.gif.parent.mkdir(parents=True, exist_ok=True)
            images[0].save(args.gif, save_all=True, append_images=images[1:], duration=40, loop=0)
            print(f"         wrote {args.gif}")

    print("\nsuccess rate over", len(results), "seeds:")
    for k in results[0]["checks"]:
        vals = [r["checks"].get(k) for r in results]
        if all(isinstance(v, bool) or v is None for v in vals):
            ok = sum(v is True for v in vals)
            print(f"  {k:<36} {ok}/{len(vals)}")
        else:
            nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            print(f"  {k:<36} mean {np.mean(nums):.1f}" if nums else f"  {k:<36} -")


if __name__ == "__main__":
    main()
