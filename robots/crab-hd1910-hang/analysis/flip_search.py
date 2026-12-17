"""Can crab-hd1910-hang turn itself over: a barrel roll (about its forward axis, to its right) against a backflip (about
its left-right axis, nose up and over the tail)? A heuristic test, no learning (2026-10-21, the user: the barrel-roll
policies only ever tipped onto a side and back).

A staged, scripted controller in robogym's own physics (the CPU sim, BAM's HD-1910 servo model, the collision meshes it
trains on, no randomisation): the turn is cut into quarters, ending on the side (or the tail), the back, the other
side (or the head) and standing again. Each quarter has its own target pose for all 22 joints, two keyframes
(the second from a switch time on), held until the body's angle through the turn reaches the quarter's end; then the
next quarter's pose takes over, momentum and all. A cross-entropy search tunes each quarter's poses, from the exact
state the best of the quarter before left the crab in, for the furthest angle reached (and how soon). The last
quarter ends with the robot's standing pose, and counts only if it stands upright.

Limits make it a cleaner or calmer turn: the body may leave the turn's plane by at most max_off degrees (the other
axis's tilt; no tumbling), and spin at most max_spin rad/s. A quarter counts as done only within them, and the search
is paid less the further a try strays past them.

A quarter that the search cannot finish is where the turn sticks for this kind of controller: the furthest angle, the
pose that got there, and how high the centre of mass had to go say why. Finishing proves the turn is possible in the
sim (with the servo model's torque and speed); it does not make it a controlled or smooth one.

    .venv/bin/python robots/crab-hd1910-hang/analysis/flip_search.py ["barrel roll" | backflip] [iterations] [max_off]
        [max_spin] [hurry] -> out/flip_search_<turn>[_off<deg>][_spin<rad/s>][_hurry<w>].json (each quarter's best poses
        and what they reached; hurry: the score per second a quarter ends early, 10 by default)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "out"
POP, ELITE = 64, 8
QUARTER_S = 2.5               # each quarter's time limit
STAND_S = 2.0                 # the last quarter: the standing pose held this long once the turn is done
FILTER = 0.3                  # the action filter (as robogym's tasks)


def turn_angle(turn, g):
    """The body's angle through the turn from unit gravity in the base frame: 0 standing, rising as it turns."""
    if turn == "barrel roll":                         # rolling to its right: the up axis tips towards -y
        return np.arctan2(-g[:, 1], -g[:, 2])
    return np.arctan2(-g[:, 0], -g[:, 2])             # backflip: nose up, gravity towards the tail (-x)


def tag(turn, max_off=180.0, max_spin=1e3, hurry=10.0):
    return (turn.replace(" ", "_") + (f"_off{max_off:g}" if max_off < 180 else "") + (f"_spin{max_spin:g}" if max_spin < 1e3 else "")
            + (f"_hurry{hurry:g}" if hurry != 10.0 else ""))


def main(turn="barrel roll", iterations=20, max_off=180.0, max_spin=1e3, hurry=10.0, robust=1, seed=0):
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.robot import load_robot
    from robogym.tasks import Env, load_task
    r = load_robot(str(REPO / "gym" / "robots" / "crab-hd1910-hang.toml"), n_variants=1)
    task = dict(load_task("walk-v4"), name="flip-search", episode_s=1000.0,
                termination={"max_tilt_deg": 180.0, "min_height": 0.0},
                action={"scale": 1.0, "clip": 8.0, "filter": FILTER}, disturb={})
    env = Env(r, task, POP, seed=seed, evaluate=True, auto_reset=False)
    if r.bam is not None:                            # every world's servos nominal (BatchSim draws their supply, gain,
        sim, bam = env.sim, r.bam                    # friction and delay per world even for an evaluation: a search over
        sim.bam_vin[:] = bam.vin                     # worlds that differ picks the luckiest; analysis/heuristic_sim.py)
        sim.bam_kp[:] = bam.kp_fw
        sim.bam_fscale[:] = 1.0
        sim.bam_lag[:] = bam.delay_steps(env.robot.sim_dt)
    X = env.xp
    lo, hi = r.limits[:, 0], r.limits[:, 1]
    home = np.asarray(env.home_np, float)
    dt = r.dt
    rng = np.random.default_rng(seed)
    n = r.n
    env.reset()
    for _ in range(int(0.5 / dt)):                     # settle standing
        env.step(np.zeros((POP, n)))
    start = {"qpos": np.asarray(env.sim.qpos).copy(), "qvel": np.asarray(env.sim.qvel).copy(),
             "action": np.asarray(env.action).copy(), "angle": np.zeros(POP)}
    h0 = float(np.asarray(env.base_z).mean())

    def restore(st):
        env._start(X.bools(POP, True), X.asarray(st["qpos"]), X.asarray(st["qvel"]), X.zeros(POP))
        env.action[:] = X.asarray(st["action"])
        env._read()

    def run(params, st, end_deg, last):
        """Each world from state st with its own quarter (params: POP x (2n+1) in [0,1]); returns the furthest
        angle (deg), when the end was reached (s, or nan), the state there, and whether it stood (last quarter).
        robust > 1: each run of `robust` worlds (one candidate's copies) starts with its joints jittered by up to
        0.01 rad but the first, so a plan is scored on states near the one it will meet."""
        restore(st)
        if robust > 1:
            q = np.asarray(env.sim.qpos).copy()
            jit = (np.arange(POP) % robust != 0)[:, None] * rng.uniform(-0.01, 0.01, (POP, n))
            q[:, r.qpos_adr] += jit
            env._start(X.bools(POP, True), X.asarray(q), X.asarray(st["qvel"]), X.zeros(POP))
            env.action[:] = X.asarray(st["action"])
            env._read()
        k1 = lo + params[:, :n] * (hi - lo)
        k2 = lo + params[:, n:2 * n] * (hi - lo)
        switch = params[:, 2 * n] * QUARTER_S
        ang = st["angle"].copy()
        prev = turn_angle(turn, np.asarray(env.gravity))
        best = ang.copy()
        reached = np.full(POP, np.nan)
        snap = {"qpos": st["qpos"].copy(), "qvel": st["qvel"].copy(), "action": st["action"].copy(), "angle": ang.copy()}
        peak_z = np.zeros(POP)
        off_i = 0 if turn == "barrel roll" else 1
        off = np.zeros(POP)
        spin = np.zeros(POP)
        steps = int((QUARTER_S + (STAND_S if last else 0)) / dt)
        for k in range(steps):
            t = k * dt
            done = ~np.isnan(reached)
            q = np.where((t >= switch)[:, None], k2, k1)
            if last:
                q = np.where(done[:, None], home, q)           # turned: stand
            env.step(np.clip(q - home, -8, 8))
            a = turn_angle(turn, np.asarray(env.gravity))
            ang = ang + np.degrees((a - prev + np.pi) % (2 * np.pi) - np.pi)
            prev = a
            best = np.maximum(best, ang)
            peak_z = np.maximum(peak_z, np.asarray(env.base_z))
            g = np.asarray(env.gravity)
            off = np.maximum(off, np.degrees(np.arcsin(np.minimum(1.0, np.abs(g[:, off_i])))))
            spin = np.maximum(spin, np.linalg.norm(np.asarray(env.sim.qvel)[:, 3:6], axis=1))
            hit = ~done & (ang >= end_deg) & (off <= max_off) & (spin <= max_spin)
            if hit.any():
                reached[hit] = t
                for key, v in (("qpos", env.sim.qpos), ("qvel", env.sim.qvel), ("action", env.action)):
                    snap[key][hit] = np.asarray(v)[hit]
                snap["angle"][hit] = ang[hit]
            if not last and done.all():
                break
        g = np.asarray(env.gravity)
        stood = (g[:, 2] < -0.95) & (np.asarray(env.base_z) > 0.6 * h0) if last else np.zeros(POP, bool)
        return best, reached, snap, stood, peak_z, off, spin

    quarters = []
    st = start
    total = time.time()
    for qi, end_deg in enumerate((90.0, 180.0, 270.0, 360.0)):
        last = end_deg == 360.0
        mean = np.concatenate([(home - lo) / (hi - lo)] * 2 + [[0.4]])
        std = np.full(2 * n + 1, 0.35)
        top = None
        t0 = time.time()
        cands = POP // robust                                    # (robust copies of each candidate)
        for it in range(iterations):
            pc = np.clip(mean + std * rng.standard_normal((cands, 2 * n + 1)), 0, 1)
            if top is not None:
                pc[0] = top[0]                                   # keep the best so far
            params = np.repeat(pc, robust, axis=0)
            best, reached, snap, stood, peak_z, off, spin = run(params, st, end_deg, last)
            score = np.minimum(best, end_deg + 30) + np.where(np.isnan(reached), 0, 30 + hurry * (QUARTER_S - np.nan_to_num(reached)))
            score = score - 3 * np.maximum(0, off - max_off) - 30 * np.maximum(0, spin - max_spin)
            if last:
                score = score + 100 * stood
            score_c = score.reshape(cands, robust).mean(1)       # a candidate scores the mean of its copies
            order = np.argsort(-score_c)
            if top is None or score_c[order[0]] >= top[1]:
                c = order[0]
                i = c * robust                                   # its unjittered copy: the state the next quarter takes
                top = (pc[c].copy(), float(score_c[c]), float(best[i]), float(reached[i]), bool(stood[i]),
                       {k: v[i:i + 1].repeat(POP, 0) for k, v in snap.items()}, float(peak_z[i]), float(off[i]), float(spin[i]))
                top_all = int(np.sum(~np.isnan(reached[i:i + robust])))
            elite = pc[order[:max(2, min(ELITE, cands // 4))]]
            mean, std = elite.mean(0), np.maximum(elite.std(0), 0.03)
            print(f"{turn}, quarter {qi + 1} (to {end_deg:.0f} deg), iteration {it + 1}: best {top[2]:.0f} deg"
                  f"{'' if math.isnan(top[3]) else f', reached at {top[3]:.2f} s'}{', stood' if top[4] else ''}"
                  f" ({time.time() - t0:.0f} s)", flush=True)
            if not math.isnan(top[3]) and (not last or top[4]) and it >= 4:
                break
        p = top[0]
        quarters.append({"to_deg": end_deg, "furthest_deg": round(top[2], 1), "copies_reached": f"{top_all}/{robust}",
                         "reached_s": None if math.isnan(top[3]) else round(top[3], 2), "stood": top[4],
                         "peak_base_height_mm": round(top[6] * 1000, 1), "max_off_deg": round(top[7], 1),
                         "peak_spin_rad_s": round(top[8], 2),
                         "keyframe_1": dict(zip(r.joints, (lo + p[:n] * (hi - lo)).round(3).tolist())),
                         "keyframe_2": dict(zip(r.joints, (lo + p[n:2 * n] * (hi - lo)).round(3).tolist())),
                         "switch_s": round(float(p[2 * n] * QUARTER_S), 2)})
        if math.isnan(top[3]):
            print(f"{turn}: stuck in quarter {qi + 1}, at {top[2]:.0f} deg at the furthest", flush=True)
            break
        st = top[5]
    out = {"turn": turn, "iterations": iterations, "population": POP, "quarter_s": QUARTER_S, "max_off_deg": max_off, "hurry": hurry,
           "max_spin_rad_s": max_spin,
           "done": bool(quarters and quarters[-1]["to_deg"] == 360.0 and quarters[-1]["stood"]),
           "furthest_deg": max(q["furthest_deg"] for q in quarters), "seconds": round(time.time() - total),
           "quarters": quarters}
    (OUT / f"flip_search_{tag(turn, max_off, max_spin, hurry)}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "quarters"}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "barrel roll", int(a[1]) if len(a) > 1 else 20, float(a[2]) if len(a) > 2 else 180.0,
         float(a[3]) if len(a) > 3 else 1e3, float(a[4]) if len(a) > 4 else 10.0, int(a[5]) if len(a) > 5 else 1)
