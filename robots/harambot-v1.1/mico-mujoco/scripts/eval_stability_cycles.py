"""Exercise repeated roll, reverse roll, sit and rise transitions without pose resets."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from eval_stability import ROOT, DELAYS, policy, pristine
from mico.env import ACT_JOINTS, ROLL_TASKS
from mico.skills import SkillController
from mico.stability import ContactMonitor, motor_demand, oscillation, settled, within_budget
from mico.terrain import BLOCK_GROUP, LABELS


def cycle(job):
    paths, terrain, delay, seed, cycles = job
    actors = {k: policy(paths[k]) for k in ("walk", "posture", "getup", "somersault", "reverse_somersault")}
    env = copy.deepcopy(pristine(False, terrain, False, False))
    env.reset(seed=seed)
    if terrain == "obstacles":
        env.block_ids = set(np.flatnonzero(env.model.geom_group == BLOCK_GROUP))
    env.delay_substeps = round(delay*.001/env.model.opt.timestep)
    phases = [("stand", 2)] + [("somersault", 9), ("reverse_somersault", 10), ("sit", 7), ("stand", 8)] * cycles
    env.sample = 0
    size = sum(round(seconds/env.dt) for _, seconds in phases) * env.n_substeps
    env.torque, env.velocity, env.before, env.request = np.empty((4, size, len(ACT_JOINTS)))
    controller = SkillController(env, actors)
    monitor = ContactMonitor(env.dt)
    sections = []
    error = None
    for phase, seconds in phases:
        getattr(controller, phase)()
        expected = "sitting" if phase == "sit" else "stand"
        turn = 0.
        tail, angles, targets = [], [], []
        for _ in range(round(seconds/env.dt)):
            state = controller.state
            controller.step()
            _, body, _, head = env._contacts()
            error = monitor.update(state, controller.state, body, head)
            if not error and env.collision_s is not None:
                error = "block collision"
            if error:
                break
            if state in ROLL_TASKS:
                turn = float(env.rotation*(-1 if state == "reverse_somersault" else 1))
            v = env.data.qvel
            angles.append(env.data.qpos[env.act_qpos].copy())
            targets.append(env.targets.copy())
            tail.append([np.abs(v[env.act_qvel]).mean(), np.linalg.norm(v[3:6]), np.linalg.norm(v[:2])])
        if not error and (controller.state != expected or (phase in ROLL_TASKS and turn < env.cfg.somersault_turn)):
            error = "incomplete"
        section = dict(phase=phase, turn=turn, quiet=bool(not error and settled(*np.array(tail).T)), error=error)
        if angles:
            section.update(motion=oscillation(angles, ACT_JOINTS, env.dt),
                           command=oscillation(targets, ACT_JOINTS, env.dt, threshold_deg=2.))
        sections.append(section)
        if error:
            break
    demand = motor_demand(env.request[:env.sample], env.before[:env.sample], env.model.opt.timestep, env.cfg.supply_voltage)
    env.close()
    current_ok = within_budget(demand["peak_a"])
    return dict(terrain=terrain, delay_ms=delay, seed=seed, cycles=cycles, completed=not error,
                current_ok=current_ok, passed=not error and current_ok and all(row["quiet"] for row in sections),
                error=error, sections=sections, demand=demand)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"runs/studio_policies.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=83134)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("Use at least one cycle")
    runs = {k: str((args.manifest.parent/v).resolve()) for k,v in json.loads(args.manifest.read_text()).items()}
    jobs = [(runs, terrain, ms, args.offset+ms, args.cycles) for terrain in LABELS for ms in DELAYS]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("x") as out:
        for result in pool.map(cycle, jobs):
            print(json.dumps(result), file=out, flush=True)
            print(result["terrain"], result["delay_ms"], result["error"] or "completed")
