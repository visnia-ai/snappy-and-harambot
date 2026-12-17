"""Our own rollouts of a trained tracking policy of crab-hd1910-hang (2026-10-21): a jump (jump-ref) or a climb
(climb-ref-*), from a standing start, in robogym's CPU sim, judged as the scripted searches judge (heuristic_sim.Probe:
MuJoCo's contacts with the ground and the lowest collision-hull point, not only the feet).

Two sets of worlds: nominal (the nominal model and nominal servos in every world) and randomised (robogym's training
randomisation: model copies with other masses, friction, gains and damping, and per-world servo supply, gain, friction
and delay). Reported per set: for a jump, the share of worlds that got everything off the floor (and >= 5 mm clear
for >= 0.05 s), the clearance and air time, and the share that ended standing (upright, at 0.8 of the standing
height or more, still, nothing but feet and claw pads down); for a climb, the share that ended standing on the top
with all four feet and both claw pads up there. World 0 of the nominal set is filmed.

    .venv/bin/python robots/crab-hd1910-hang/analysis/policy_eval.py RUN_DIR jump|climb [worlds] [seconds]
        -> RUN_DIR/eval_heuristic.json, out/pictures/policy_<run name>.mp4
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heuristic_sim import MANIFEST, OUT, REPO, Probe, film  # noqa: E402


def make_env(task, worlds, randomise, seed=100):
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.robot import load_robot
    from robogym.tasks import Env
    r = load_robot(str(MANIFEST), n_variants=4 if randomise else 1)
    env = Env(r, task, worlds, seed=seed, nthread=6, evaluate=not randomise, auto_reset=False)
    if not randomise and env.robot.bam is not None:
        sim, bam = env.sim, env.robot.bam
        sim.bam_vin[:], sim.bam_kp[:], sim.bam_fscale[:] = bam.vin, bam.kp_fw, 1.0
        sim.bam_lag[:] = bam.delay_steps(env.robot.sim_dt)
    if randomise:
        env.disturb = {}                     # randomised physics, but no shoves: the same start for every world
    return r, env


def start_state(env, task):
    """Standing, settled, where the task's reference starts (its base x, y and heading), or at the origin facing +x."""
    r = env.robot
    q = np.tile(r.settled_qpos, (env.B, 1))
    b = r.base_qpos
    if env.ref_qpos is not None:
        ref0 = np.asarray(env.ref_qpos[0])
        q[:, b:b + 2] = ref0[b:b + 2]
        q[:, b + 2] = ref0[b + 2]
        q[:, b + 3:b + 7] = ref0[b + 3:b + 7]
        q[:, r.qpos_adr] = ref0[r.qpos_adr]
    return q


def run(run_dir, mode, worlds=32, seconds=None, randomise=False, record=False):
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.evaluate import load_policy
    from robogym.tasks import load_task
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    task = load_task(cfg.get("task_path") or cfg["task"]) if isinstance(cfg.get("task"), str) else cfg["task"]
    policy = load_policy(run_dir / "policy.onnx")
    r, env = make_env(task, worlds, randomise)
    probe = Probe(env)
    q = start_state(env, task)
    obs = env.reset_to(q)
    seconds = seconds or (env.ref_duration + 1.0)
    h0 = r.home_height
    feet_bodies = sorted({int(probe.geom_body[g]) for g in probe.feet})
    B = env.B
    air, clear, flew, longest = np.zeros(B), np.zeros(B), np.zeros(B, bool), np.zeros(B)
    run_air = np.zeros(B)
    rows = []
    T = env.robot.extras.get("terrain")
    b = r.base_qpos

    def yaw_of(q):
        w, x, y, z = (q[:, b + k] for k in range(3, 7))
        return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    yaw0 = yaw_of(np.asarray(env.sim.qpos))
    tilt = np.zeros(B)
    for k in range(int(round(seconds / r.dt))):
        obs, _, term, _ = env.step(policy(obs))
        any_c, feet, bodies = probe.touching()
        low, _ = probe.lowest()
        g = any_c | feet | (low <= 0.0)
        if mode == "jump":
            run_air = np.where(~g, run_air + r.dt, 0.0)
            longest = np.maximum(longest, run_air)
            flew |= ~g
            clear = np.where(~g, np.maximum(clear, low), clear)
        gu = np.asarray(env.gravity)
        tilt = np.maximum(tilt, np.degrees(np.arccos(np.clip(-gu[:, 2], -1, 1))))
        if record:
            rows.append(np.asarray(env.sim.qpos)[0, :env.base_robot.model.nq].copy())
    dyaw = (yaw_of(np.asarray(env.sim.qpos)) - yaw0 + 180) % 360 - 180
    gu = np.asarray(env.gravity)
    v = np.linalg.norm(np.asarray(env.sim.qvel)[:, :3], axis=1)
    w = np.linalg.norm(np.asarray(env.sim.qvel)[:, 3:6], axis=1)
    _, _, bodies = probe.touching()
    nf = bodies.copy()
    nf[:, feet_bodies] = False
    if mode == "climb":                                  # the claws (palms, fingers) may rest on the top too
        import mujoco
        m = env.robot.model
        for s_ in ("LF", "RF"):
            for k in ("palm", "finger"):
                nf[:, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s_}_{k}_link")] = False
    z = np.asarray(env.base_z)
    stood = (gu[:, 2] < -0.95) & (z > 0.8 * h0) & (v < 0.05) & (w < 0.3) & ~nf.any(1)
    out = {"worlds": B, "seconds": round(seconds, 2), "stood": round(float(stood.mean()), 3),
           "max_tilt_deg_median": round(float(np.median(tilt)), 1), "heading_change_deg_median": round(float(np.median(np.abs(dyaw))), 1)}
    if mode == "jump":
        real = flew & (clear >= 0.005) & (longest >= 0.05)
        out.update(airborne=round(float(flew.mean()), 3), jump_5mm_50ms=round(float(real.mean()), 3),
                   jumped_and_stood=round(float((real & stood).mean()), 3),
                   clearance_mm_median=round(float(np.median(clear[flew])) * 1000, 1) if flew.any() else 0.0,
                   longest_air_s_median=round(float(np.median(longest[flew])), 3) if flew.any() else 0.0)
    else:
        from robogym.xp import NumpyXP
        fp = np.asarray(env.foot_pos)                         # (B, feet, 3)
        top = T.height_at(NumpyXP(), fp.reshape(-1, 3)[:, :2]).reshape(fp.shape[:2]) if T is not None else np.zeros(fp.shape[:2])
        riser = float(task["terrain"]["band"][0]["risers"][0])
        up = (top > 0.8 * riser).all(1)
        out.update(all_feet_on_top=round(float(up.mean()), 3), climbed_and_stood=round(float((up & stood).mean()), 3),
                   base_x_median=round(float(np.median(np.asarray(env.sim.base_pos)[:, 0])), 3))
    env.close()
    return out, rows, r, T


def main(run_dir, mode, worlds=32, seconds=None):
    run_dir = Path(run_dir)
    res = {}
    res["nominal"], rows, r, T = run(run_dir, mode, worlds, seconds, randomise=False, record=True)
    print("nominal", json.dumps(res["nominal"]), flush=True)
    res["randomised"], _, _, _ = run(run_dir, mode, worlds, seconds, randomise=True)
    print("randomised", json.dumps(res["randomised"]), flush=True)
    (run_dir / "eval_heuristic.json").write_text(json.dumps(res, indent=1))
    if mode == "jump":
        cam = {"distance": 0.8, "azimuth": 90.0, "elevation": -5.0, "lookat_z": 0.1}
    else:                                                # the climb's own side view, the step in profile
        from climb_search import CAM as cam
    path = film(r, rows, OUT / "pictures" / f"policy_{run_dir.name}.mp4", cam=cam, terrain=T, slow=4 if mode == "jump" else 1,
                follow=mode != "jump")
    print(path, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]) if len(a) > 2 else 32, float(a[3]) if len(a) > 3 else None)
