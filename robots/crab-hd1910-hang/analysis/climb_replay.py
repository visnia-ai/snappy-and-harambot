"""Replay the scripted climb of climb_search.py for crab-hd1910-hang (one world, the nominal robot), judge it by the
truth (the terrain under each foot and claw pad, not the robot's belief), film it from the side with the step in
profile, and save it as a robogym reference motion recorded where it happens (for a task with [reference] in_place:
qpos at the control rate, 0.5 s standing first, stamped with the model's hash). --randomised instead runs the same
controller on robogym's randomised training copies of the robot (masses, friction, gains, damping; per-world servo
supply, gain, friction and delay) and reports how many climb.

    .venv/bin/python robots/crab-hd1910-hang/analysis/climb_replay.py [riser_mm] [--params JSON] [--reference NAME]
        -> out/climb_replay_<riser>.json, out/pictures/climb_<riser>.mp4 and _sheet.png; --reference: out/NAME_reference.npz
        and the bundle's copy
    .venv/bin/python robots/crab-hd1910-hang/analysis/climb_replay.py [riser_mm] --randomised [worlds]
    --staged: each stage with its own settings as climb_search.py search found them (out/climb_search_<riser>.json),
    switched where the search switched them: when the stage is done by the truth (where the feet are, where the base
    is), which the robot itself does not sense (a scripted demonstration, not a controller for the robot)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from climb_search import CAM, PHASES, Climber  # noqa: E402
from heuristic_sim import OUT, film, save_reference  # noqa: E402

SECONDS = 90.0


def run_staged(C, found, record=True):
    """The climb with each stage's own settings, as climb_search.py search found them (out/climb_search_<riser>.json):
    a stage's settings from its start until it is done (judged as the search judged it, by the truth), then the next
    stage's; each world its own (B worlds of C, all with the same settings)."""
    from climb_search import KEYS, STAGES, stage_state
    from heuristic_sim import exact_restore
    stages = found["stages"]
    base = dict(found["base_params"])
    exact_restore(C.env, C.start)
    C.reset_ctrl({k: np.full(C.B, v) for k, v in base.items()})
    C.t_all = 0.0
    rows = []
    cur = np.zeros(C.B, int)

    def apply():
        for k in KEYS:
            vals = np.array([stages[min(i, len(stages) - 1)].get("params", base).get(k, base[k]) for i in cur])
            C.p[k] = vals.astype(float)
    apply()
    for k in range(int(SECONDS / C.dt)):
        q = C.control()
        C.env.step(np.clip(q - C.home, -8, 8))
        C.t_all += C.dt
        if record:
            rows.append(np.asarray(C.env.sim.qpos)[0, :C.r.model.nq].copy())
        g, x = stage_state(C)
        upright = np.asarray(C.env.gravity)[:, 2] < -0.9
        moved = False
        for w in range(C.B):               # (one stage a control step, as the search ran each for at least one)
            if cur[w] < len(STAGES) and STAGES[cur[w]][1](C, g, x)[w] and upright[w]:
                cur[w] += 1
                moved = True
        if moved:
            apply()
        if (cur >= len(STAGES)).all() or (C.phase == 3).all():
            break
    C.stage_reached = cur
    return rows


def main(riser_mm=60, params=None, reference=None, randomised=0, staged=None):
    riser = riser_mm / 1000.0
    path = OUT / f"climb_replay_{riser_mm}.json"
    if randomised:
        C = Climber(riser, pop=randomised, randomise=True)
        if staged:
            run_staged(C, staged, record=False)
        else:
            C.run(SECONDS, params=params)
        ok, up = C.outcome()
        res = json.loads(path.read_text()) if path.exists() else {}
        res["randomised"] = {"worlds": randomised, "climbed_and_standing": int(ok.sum()), "all_feet_on_top": int(up.sum()),
                             "believed_done": int((C.phase == PHASES.index("done")).sum())}
        print(json.dumps(res["randomised"]), flush=True)
        path.write_text(json.dumps(res, indent=1))
        return
    # (staged: as many identical worlds as the search ran, world 0 recorded: the climb is chaotic enough that a batch of
    # one, whose vectorised arithmetic rounds differently in the last bit, ends elsewhere; 2026-10-22)
    C = Climber(riser, pop=int(staged["population"]) if staged else 1)
    if staged:
        rows = run_staged(C, staged)
    else:
        rows = C.run(SECONDS, params=params, record=True)
    ok, up = C.outcome()
    rep = C.report(0)
    res = {"riser_mm": riser_mm, "params": params or {}, "climbed_and_standing": bool(ok[0]), "all_feet_on_top": bool(up[0]),
           "seconds": round(len(rows) * C.dt, 2), **{k: v for k, v in rep.items() if k != "log"}, "log": rep["log"]}
    print(json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
    path.write_text(json.dumps(res, indent=1))
    if reference:
        if not ok[0]:
            print("not saved as a reference: the climb did not end standing on the top", flush=True)
        else:
            st = C.start
            standing = st["state"][C.env.sim._q0:C.env.sim._v0]
            _, paths = save_reference(C.r, rows, reference, standing=standing, lead_s=0.5)
            print(paths, flush=True)
    print(film(C.robot, rows, OUT / "pictures" / f"climb_{riser_mm}.mp4", terrain=C.T, cam=CAM, slow=1), flush=True)
    idx = list(range(0, len(rows), max(1, len(rows) // 12)))[:12] + [len(rows) - 1]
    print(film(C.robot, rows, OUT / "pictures" / f"climb_{riser_mm}_sheet.png", terrain=C.T, cam=CAM, size=(480, 300),
               sheet=[(i, f"t {i * C.dt:.1f} s") for i in idx[-12:]]), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    opts = {}
    for flag in ("--params", "--reference", "--randomised", "--staged"):
        if flag in a:
            i = a.index(flag)
            opts[flag] = a[i + 1] if i + 1 < len(a) else None
            a = a[:i] + a[i + 2:]
    staged = json.loads((OUT / f"climb_search_{int(a[0]) if a else 60}.json").read_text()) if "--staged" in opts else None
    main(int(a[0]) if a else 60, json.loads(opts["--params"]) if opts.get("--params") else None, opts.get("--reference"),
         int(opts["--randomised"]) if opts.get("--randomised") else 0, staged)
