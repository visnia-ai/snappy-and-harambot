"""Command line.

    robogym init path/to/model.xml --name my-robot   # draft a manifest from a model file
    robogym check crab-mini                          # does it load, stand, and how hard is standing?
    robogym train --robot crab-mini --task walk      # train; any robot with any task
    robogym eval runs/crab-mini-walk --video         # vetting report, optionally filmed
    robogym still runs/crab-mini-walk                # how still it stands when told to stand
    robogym serve                                    # dashboard: start runs, watch curves and clips
    robogym remote status                            # your remote GPUs, through ~/.config/robotics/remote.toml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def cmd_init(a) -> None:
    from .robot import draft_manifest

    print(draft_manifest(a.mjcf, a.name))


def cmd_bundle(a) -> None:
    from .robot import bundle, load_robot

    path = bundle(a.robot, a.out or Path("bundles") / Path(a.robot).stem)
    robot = load_robot(str(path), n_variants=1)
    print(f"{path}: {robot.name}, design {robot.model_hash}, {robot.n} servos, {robot.mass:.3f} kg")


def cmd_adopt(a) -> None:
    """A run of another task from a trained run's network, unchanged (no training): widened if the task appends inputs
    (zero weights from them, ppo.widen_inputs), exported for the task (policy.onnx, policy.json), and evaluated as `eval`
    does (report.json, iteration 0). grasp-seek's carrying is grasp-carry's policy so."""
    import torch

    from .evaluate import evaluate_task, load_policy
    from .ppo import ActorCritic, export, widen_inputs
    from .robot import ROOT, load_robot
    from .tasks import Env, load_task

    src = Path(a.source)
    cfg = json.loads((src / "config.json").read_text())
    robot = load_robot(str(ROOT / cfg["robot"]) if "/" in cfg["robot"] and not Path(cfg["robot"]).is_absolute()
                       else cfg["robot"])
    task = load_task(a.task)
    env = Env(robot, task, 1, evaluate=True)
    state = torch.load(src / "model.pt", weights_only=True, map_location="cpu")
    if int(state["norm.mean"].shape[0]) != env.obs_dim:
        state = widen_inputs(state, env.obs_dim, src / "model.pt", robot, task)
    model = ActorCritic(env.obs_dim, env.act_dim, tuple(cfg.get("hidden", (256, 256, 128))))
    model.load_state_dict(state)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run / "model.pt")
    export(model, robot, task, run, env.obs_dim, env)
    env.close()
    (run / "config.json").write_text(json.dumps(dict(cfg, task=task["name"], run=str(run), iterations=0, resume=None,
                                                     adopted_from=str(src), model_hash=robot.model_hash), indent=2))
    report = evaluate_task(robot, task, load_policy(run / "policy.onnx"))
    report.update(iteration=0, policy=f"{run.name} (robogym: {src.name}'s network, untrained here)", trainer="robogym")
    (run / "report.json").write_text(json.dumps(report, indent=1))
    print(f"{run}: {src.name}'s policy for {task['name']}, {env.obs_dim} inputs; report saved to {run / 'report.json'}")
    if report.get("kind") == "grasp":
        print_grasp_report(report)


def cmd_check(a) -> None:
    from .robot import load_robot
    from .tasks import Env, load_task

    r = load_robot(a.robot)
    print(f"{r.name}: {r.n} servos, {r.mass:.3f} kg, stands {r.home_height * 1000:.0f} mm high, "
          f"{1 / r.dt:.0f} Hz control, design {r.model_hash}")
    load = np.abs(r.stand_torque)
    rated = np.where(np.isnan(r.rated_nm), r.stall_nm, r.rated_nm)
    worst = int((load / rated).argmax())
    print(f"standing: worst servo {r.joints[worst]} holds {load[worst]:.3f} N m, "
          f"{load[worst] / rated[worst]:.0%} of rated and {load[worst] / r.stall_nm[worst]:.0%} of stall")
    at_limit = [j for j, q, (lo, hi) in zip(r.joints, r.home, r.limits, strict=True)
                if min(q - lo, hi - q) < 0.05 * (hi - lo)]
    if at_limit:
        print(f"standing pose sits within 5% of a joint limit on: {', '.join(at_limit)}")
    B = a.worlds or (4096 if a.backend == "gpu" else 256)
    env = Env(r, load_task(a.task), B, backend=a.backend, device=a.device)
    X = env.xp
    zeros = X.zeros((B, r.n))
    env.reset()

    def timed(fn, steps: int = 40) -> float:
        fn()                                            # warm up (compilation, caches)
        X.host(env.sim.qpos[:1])                        # wait for the device
        t0 = time.perf_counter()
        for _ in range(steps):
            fn()
        X.host(env.sim.qpos[:1])
        return B * steps / (time.perf_counter() - t0)

    whole = timed(lambda: env.step(zeros))
    physics = timed(lambda: env.sim.step(env.sim.target))
    where = f"on {a.backend}" + (f" ({X.device})" if a.backend == "gpu" else " (this machine)")
    print(f"simulation, {B} worlds {where}: {whole:,.0f} control steps/s with the task's observations and rewards, "
          f"{physics:,.0f} for the physics alone")
    env.close()


def cmd_train(a) -> None:
    from .ppo import TrainConfig, train

    run = a.run or f"runs/{Path(a.robot).stem}-{Path(a.task).stem}"
    train(TrainConfig(robot=a.robot, task=a.task, run=run, n_worlds=a.worlds, iterations=a.iterations,
                      seed=a.seed, resume=a.resume, init_std=a.init_std, final_std=a.final_std,
                      entropy=a.entropy, backend=a.backend, clips=not a.no_clips, eval_every=a.eval_every,
                      device=a.device, mem_fraction=a.mem_fraction, stream_worlds=a.stream_worlds,
                      reward_scale=a.reward_scale))


def cmd_follow(a) -> None:
    """Mirror a run that is training on another machine, and film its evaluations here."""
    import subprocess

    from .evaluate import load_policy, render_grid, render_video
    from .robot import ROOT, load_robot
    from .tasks import load_task

    name = a.remote.rstrip("/").rsplit("/", 1)[-1]
    local = ROOT / "runs" / name
    local.mkdir(parents=True, exist_ok=True)
    print(f"following {a.remote} into {local} every {a.every} s (ctrl-c to stop)")
    import threading

    def sync() -> None:
        # A dropped connection must cost one round, not hang the mirror: give up and try again.
        try:
            subprocess.run(["rsync", "-a", "--timeout=30", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=15 "
                            "-o ServerAliveInterval=10 -o ServerAliveCountMax=3", "--exclude", "clips",
                            a.remote.rstrip("/") + "/", str(local) + "/"], check=False, timeout=120)
        except subprocess.TimeoutExpired:
            print("could not reach the other machine this round")

    def keep_syncing() -> None:          # filming can take minutes: the curves must not wait for it
        while True:
            time.sleep(a.every)
            sync()

    sync()
    threading.Thread(target=keep_syncing, daemon=True).start()
    robot = task = None
    while True:
        report, cfg = local / "report.json", local / "config.json"
        if report.exists() and cfg.exists() and (local / "policy.onnx").exists():
            try:
                it = json.loads(report.read_text()).get("iteration", 0)
            except (OSError, json.JSONDecodeError):            # mid-copy: next time
                it = 0
            clip = local / "clips" / f"it{it:04d}.mp4"
            if it and not clip.exists():
                c = json.loads(cfg.read_text())
                if robot is None:
                    robot, task = load_robot(str(ROOT / c["robot"]) if "/" in c["robot"] else c["robot"]), load_task(c["task"])
                policy = load_policy(local / "policy.onnx")
                try:
                    history = json.loads((local / "history.json").read_text())
                except (OSError, json.JSONDecodeError):    # copied mid-write by an older trainer: next time
                    time.sleep(2)
                    continue
                render_video(robot, task, policy, clip, "brief")
                render_grid(robot, task, policy, local / "clips" / f"grid{it:04d}.mp4",
                            noise_std=np.full(robot.n, history[-1]["std"]), seconds=6.0)
                print(f"filmed iteration {it}")
        log = local / "log.txt"
        if log.exists() and "done in" in log.read_text()[-300:]:
            print("the run has finished")
            return
        time.sleep(a.every)


def cmd_clips(a) -> None:
    """Film a run's current policy again, replacing the clips of its last evaluation."""
    from .evaluate import load_policy, render_grid, render_video
    from .robot import ROOT, load_robot
    from .tasks import load_task

    run = Path(a.run)
    cfg, history = json.loads((run / "config.json").read_text()), json.loads((run / "history.json").read_text())
    it = json.loads((run / "report.json").read_text())["iteration"]
    robot = load_robot(str(ROOT / cfg["robot"]) if "/" in cfg["robot"] else cfg["robot"])
    task, policy = load_task(cfg["task"]), load_policy(run / "policy.onnx")
    print(render_video(robot, task, policy, run / "clips" / f"it{it:04d}.mp4", "brief"))
    print(render_grid(robot, task, policy, run / "clips" / f"grid{it:04d}.mp4",
                      noise_std=np.full(robot.n, history[-1]["std"]), seconds=6.0))


def print_skill_report(report: dict) -> None:
    print(f"{report['robot']} on {report['task']}: {report['worlds']} worlds, {report['seconds']:.0f} s each, success = "
          f"the state held {report['hold_s']:.1f} s; falls counted as {report['falls_counted_as']}")
    print(f"{'case':<16}{'worlds':>7}{'success':>9}{'time (s)':>10}{'at end':>8}{'falls':>7}{'power':>9}"
          f"{'best h':>8}{'end h':>7}{'end up':>8}")
    for c in report["cases"]:
        t = "-" if c["time_to_success_s"] is None else f"{c['time_to_success_s']:.1f}"
        print(f"{c['label']:<16}{c['worlds']:>7}{c['success_rate']:>9.0%}{t:>10}{c['at_end']:>8.0%}{c['falls']:>7}"
              f"{c['mech_power_w']:>7.2f} W{c['best_height_h']:>8.2f}{c['end_height_h']:>7.2f}{c['end_up']:>8.2f}")
    print(f"\n{'servo':<16}{'rms/ref':>10}{'peak/stall':>11}{'time>ref':>10}")
    for j in sorted(report["joints"], key=lambda j: -j["rms_over_rated"])[:8]:
        print(f"{j['name']:<16}{j['rms_over_rated']:>9.0%}{j['peak_over_stall']:>11.0%}{j['time_over_rated']:>10.0%}")


def print_servos(report: dict) -> None:
    print(f"\n{'servo':<16}{'rms/rated':>10}{'peak/stall':>11}{'time>rated':>11}{'peak speed/no-load':>20}")
    for j in sorted(report["joints"], key=lambda j: -j["rms_over_rated"])[:8]:
        print(f"{j['name']:<16}{j['rms_over_rated']:>9.0%}{j['peak_over_stall']:>11.0%}{j['time_over_rated']:>11.0%}"
              f"{j['peak_speed_over_noload'] or 0:>19.0%}")


def print_behaviour_report(report: dict) -> None:
    """Terrain, reach and style reports (robogym/evaluate.py: evaluate_terrain, evaluate_reach, evaluate_style)."""
    kind = report["kind"]
    print(f"{report['robot']} on {report['task']} ({kind}), {report['seconds']:.0f} s a world")
    if kind == "terrain":
        print(f"{'band: command':<26}{'tracking':>9}{'falls':>7}{'distance':>10}{'climbed':>9}{'top':>7}{'reached':>9}")
        for c in report["commands"]:
            reached = "-" if c["reached_top"] is None else f"{c['reached_top']:.0%}"
            print(f"{c['label']:<26}{c['tracking']:>9.0%}{c['falls']:>7}{c['distance_m']:>8.2f} m{c['climbed_m'] * 100:>6.1f}cm"
                  f"{c['band_top_m'] * 100:>5.1f}cm{reached:>9}")
    elif kind == "reach":
        print(f"{'side':<8}{'end d':>8}{'median':>8}{'closest':>9}{'<2 cm':>7}{'pinched':>9}{'grasped':>9}{'time':>7}"
              f"{'lift':>8}{'falls':>7}   ({report['grasp_rule']})")
        for c in report["cases"]:
            t = "-" if c["time_to_grasp_s"] is None else f"{c['time_to_grasp_s']:.1f}"
            print(f"{c['label']:<8}{c['end_distance_m'] * 100:>6.1f}cm{c['end_distance_median_m'] * 100:>6.1f}cm"
                  f"{c['closest_m'] * 100:>7.1f}cm{c['within_2cm']:>7.0%}{c['pinched']:>9.0%}{c['grasped']:>9.0%}{t:>7}"
                  f"{c['best_lift_m'] * 100:>6.1f}cm{c['falls']:>7}")
    elif kind == "style":
        print(f"{'move':<8}{'rms err':>9}{'moving':>8}{'swing':>7}{'in step':>9}{'style':>7}{'drift':>8}{'heading':>9}"
              f"{'tilt':>7}{'falls':>7}")
        for c in report["cases"]:
            print(f"{c['label']:<8}{c['rms_error_rad']:>9.3f}{c['rms_error_moving_rad']:>8.3f}{c['swing_share']:>7.0%}"
                  f"{c['in_step']:>9.2f}{c['style_reward']:>7.2f}{c['drift_m'] * 100:>6.1f}cm{c['heading_change_rad']:>9.3f}"
                  f"{c['tilt_rms_deg']:>6.1f}°{c['falls']:>7}")
    print_servos(report)


def print_grasp_report(report: dict) -> None:
    told = f"grip at {report['offer_s']:.1f} s" if report.get("offer_s") is not None else \
        f"no grip command (it took the item in {report['took_it']:.0%} of worlds)"
    print(f"{report['robot']} on {report['task']}: offer at 0 s, {told}, walking recorded from "
          f"{report['walk_from_s']:.1f} s ({report['worlds']} worlds, {report['seconds']:.0f} s each); {report['grip_rule']}")
    print(f"{'command':<16}{'placed':>8}{'gripped':>9}{'held':>7}{'drops':>7}{'hold mm':>9}{'finger':>8}{'tracking':>10}"
          f"{'falls':>7}")
    for c, w in zip(report["cases"], report["commands"]):
        print(f"{c['label']:<16}{c['placed']:>8.0%}{c['gripped']:>9.0%}{c['held_at_end']:>7.0%}{c['drops']:>7}"
              f"{c['hold_distance_mm'] if c['hold_distance_mm'] is not None else float('nan'):>9.1f}"
              f"{c['finger_rms_over_rated'] if c['finger_rms_over_rated'] is not None else float('nan'):>8.2f}"
              f"{w['tracking']:>9.0%}{c['falls']:>7}")
    if report.get("positions"):
        print("where it was held (x ahead, y left, z up; - and + the box's ends): " + ", ".join(
            f"{p['position']} took {p['took_it']}/{p['worlds']} held {p['held_at_end']}" for p in report["positions"]))
    print(f"hand-over: worst servo {report['handover_worst_joint']} at {report['handover_worst_rms_over_rated']:.0%} "
          f"of its rating (RMS)")
    print_servos(report)


def cmd_eval(a) -> None:
    from .evaluate import evaluate, evaluate_skill, evaluate_task, is_skill_task, load_policy, render_video
    from .robot import ROOT, load_robot
    from .tasks import load_task

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    robot = load_robot(str(ROOT / cfg["robot"]) if "/" in cfg["robot"] and not Path(cfg["robot"]).is_absolute()
                       else cfg["robot"])
    task = load_task(a.task or cfg["task"])
    if robot.model_hash != cfg.get("model_hash"):
        print(f"note: the design has changed since this policy was trained "
              f"({cfg.get('model_hash')} -> {robot.model_hash}); these results are for the new design")
    policy = load_policy(run / "policy.onnx")
    out = Path(a.out) if a.out else run / "report.json"
    try:                                # the iteration the policy was exported at (clips and dashboards key on it)
        trained_it = json.loads((run / "report.json").read_text()).get("iteration")
    except (OSError, json.JSONDecodeError):
        trained_it = None

    def write(report: dict) -> None:
        if trained_it is not None:
            report.setdefault("iteration", trained_it)
        out.write_text(json.dumps(report, indent=1))
    if is_skill_task(task):
        report = evaluate_skill(robot, task, policy, seconds=a.seconds)
        report.update(policy=f"{run.name} (robogym)", trainer="robogym")
        write(report)
        print_skill_report(report)
        print(f"report saved to {out}")
        return
    if task.get("item"):
        report = evaluate_task(robot, task, policy, seconds=a.seconds)
        report.update(policy=f"{run.name} (robogym)", trainer="robogym")
        write(report)
        print_grasp_report(report)
        print(f"report saved to {out}")
        return
    if task.get("target"):                              # following a spot that leads (evaluate_follow)
        report = evaluate_task(robot, task, policy, seconds=a.seconds)
        report.update(policy=f"{run.name} (robogym)", trainer="robogym")
        write(report)
        print(f"{robot.name} on {task['name']}: {report['falls']} falls in {report['worlds']} runs of "
              f"{report['seconds']:.0f} s; followed {report['followed']:.0%} (no fall, the spot in view 95 % of the "
              f"time, ending within {report['end_within_h']:g} heights); mean gap {report['gap_h']} heights, in view "
              f"{report['in_view']:.0%}")
        for c in report["cases"]:
            print(f"  {c['label']:<22} followed {c['followed']:>4.0%}  gap {c['gap_h']} h (max {c['max_gap_h']})  "
                  f"in view {c['in_view']:>4.0%}  off ahead {c['bearing_deg']} deg  path {c['path_share']:.0%}  "
                  f"falls {c['falls']}")
        print(f"worst servo {report['worst_joint']} at {report['worst_rms_over_rated']:.0%} of its rating (RMS); "
              f"report saved to {out}")
        return
    if task.get("object") or (task.get("terrain") and task.get("evaluate_terrain") is not None) or \
            (task.get("style") and task.get("evaluate_style") is not None):
        report = evaluate_task(robot, task, policy, seconds=a.seconds)
        report.update(policy=f"{run.name} (robogym)", trainer="robogym")
        write(report)
        print_behaviour_report(report)
        print(f"report saved to {out}")
        return
    report = evaluate(robot, task, policy, seconds=a.seconds or 10.0)
    write(report)
    h = robot.home_height
    print(f"{robot.name} on {task['name']}: {report['falls']} falls in "
          f"{len(report['commands']) * report['worlds_per_command']} runs of {report['seconds']:.0f} s")
    print(f"{'command':<16}{'asked':>12}{'got':>12}{'tracking':>10}{'falls':>7}{'power':>9}{'CoT':>7}")
    for c in report["commands"]:
        axis = int(np.abs(c["command"]).argmax())
        unit, k = ("rad/s", 1) if axis == 2 else ("cm/s", 100)
        print(f"{c['label']:<16}{c['commanded'][axis] * k:>8.1f} {unit:<4}{c['achieved'][axis] * k:>8.1f} {unit:<4}"
              f"{c['tracking']:>9.0%}{c['falls']:>7}{c['mech_power_w']:>7.2f} W{c['cost_of_transport'] or 0:>7.1f}")
    print(f"\n{'servo':<16}{'rms/rated':>10}{'peak/stall':>11}{'time>rated':>11}{'peak speed/no-load':>20}")
    for j in sorted(report["joints"], key=lambda j: -j["rms_over_rated"])[:8]:
        print(f"{j['name']:<16}{j['rms_over_rated']:>9.0%}{j['peak_over_stall']:>11.0%}{j['time_over_rated']:>11.0%}"
              f"{j['peak_speed_over_noload'] or 0:>19.0%}")
    print("\nfeet (share of time on the ground, slip while down): "
          + ", ".join(f"{f['name']} {f['duty']:.0%} {f['slip_mps'] * 100:.1f} cm/s" for f in report["feet"]))
    print(f"standing height {h * 100:.1f} cm; report saved to {out}")
    if a.video:
        print("video:", render_video(robot, task, policy, run / "walk.mp4"))


def cmd_still(a) -> None:
    """How still a run's policy stands at a zero command, and after stopping, beside a walk (evaluate.stillness)."""
    from .evaluate import load_policy, stillness
    from .robot import ROOT, load_robot
    from .tasks import load_task

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    own = str(ROOT / cfg["robot"]) if "/" in cfg["robot"] and not Path(cfg["robot"]).is_absolute() else cfg["robot"]
    robot = load_robot(a.robot or own)
    task = load_task(a.task or cfg["task"])
    if robot.model_hash != cfg.get("model_hash"):
        print(f"note: the design has changed since this policy was trained "
              f"({cfg.get('model_hash')} -> {robot.model_hash})")
    report = stillness(robot, task, load_policy(run / "policy.onnx"), seconds=a.seconds, worlds=a.worlds)
    report["policy"] = run.name
    out = Path(a.out) if a.out else run / "stillness.json"
    out.write_text(json.dumps(report, indent=1))
    first, stop = report["cases"][0], report["cases"][1]
    print(f"{robot.name} ({robot.model_hash}), {run.name} on {task['name']}: {a.worlds} worlds a case, measured "
          f"over {first['window_s']:.1f} s from 1.5 s after the command (stop: after {stop['after_walking_s']:.0f} s "
          "walking)")
    print(f"{'case':<7}{'drift':>8}{'heading':>9}{'speed':>9}{'turn':>8}{'joints':>8}{'action':>8}{'slip':>8}"
          f"{'steps':>7}{'power':>8}{'falls':>6}")
    print(f"{'':<7}{'cm':>8}{'rad':>9}{'cm/s':>9}{'rad/s':>8}{'rad/s':>8}{'rate':>8}{'cm/s':>8}{'/s':>7}{'W':>8}")
    for c in report["cases"]:
        print(f"{c['label']:<7}{c['drift_m'] * 100:>8.2f}{c['heading_drift_rad']:>9.3f}"
              f"{c['base_speed_rms_mps'] * 100:>9.2f}{c['base_turn_rms_rad_s']:>8.3f}"
              f"{c['joint_speed_rms_rad_s']:>8.3f}{c['action_rate_rms']:>8.4f}"
              f"{c['foot_slip_mps'] * 100:>8.2f}{c['touchdowns_per_s']:>7.2f}{c['mech_power_w']:>8.3f}{c['falls']:>6}")
    print(f"saved to {out}")


def cmd_skills(a) -> None:
    """Mico's skills scenario with three policies on one robot (robogym/skills.py)."""
    from .robot import ROOT, load_robot
    from .skills import OnnxSkill, run_scenario

    robot = load_robot(a.robot, n_variants=1)
    policies = {t: OnnxSkill(Path(getattr(a, t)), robot) for t in ("walk", "getup", "posture")}
    for t, p in policies.items():
        print(f"{t}: {p.label} (trained on {p.task})")
    results = []
    for seed in range(a.seeds):
        res = run_scenario(robot, policies, seed)
        results.append(res)
        print(f"seed {seed}: " + ", ".join(f"{k}: {v}" for k, v in res["checks"].items()))
        print(f"         states: {res['log']}")
    print(f"\nover {len(results)} seeds:")
    for k in results[0]["checks"]:
        vals = [r["checks"].get(k) for r in results]
        if all(isinstance(v, bool) or v is None for v in vals):
            print(f"  {k:<28} {sum(v is True for v in vals)}/{len(vals)}")
        else:
            nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            print(f"  {k:<28} " + (f"mean {np.mean(nums):.1f}" if nums else "-"))
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


def cmd_serve(a) -> None:
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")


def main() -> None:
    ap = argparse.ArgumentParser(prog="robogym", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    p = sub.add_parser("init", help="draft a robot manifest from a MuJoCo model file")
    p.add_argument("mjcf")
    p.add_argument("--name", required=True)
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("clips", help="film a run's latest policy again (after changing the camera or colours)")
    p.add_argument("run")
    p.set_defaults(fn=cmd_clips)

    p = sub.add_parser("bundle", help="freeze a robot's current design into a self-contained folder")
    p.add_argument("robot")
    p.add_argument("--out", help="folder to write (default: bundles/<robot>)")
    p.set_defaults(fn=cmd_bundle)

    p = sub.add_parser("check", help="load a robot, stand it up and report the basics")
    p.add_argument("robot")
    p.add_argument("--task", default="walk")
    p.add_argument("--backend", default="cpu", choices=["cpu", "gpu"], help="time the CPU or the GPU simulation")
    p.add_argument("--worlds", type=int, default=None, help="default: 256 on the CPU, 4096 on the GPU")
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("adopt", help="a run of another task from a trained run's network, unchanged (no training)")
    p.add_argument("source", help="the trained run's folder")
    p.add_argument("--task", required=True)
    p.add_argument("--run", required=True, help="the new run's folder")
    p.set_defaults(fn=cmd_adopt)

    p = sub.add_parser("train", help="train a policy for a robot on a task")
    p.add_argument("--robot", required=True, help="name in robots/ or path to a manifest")
    p.add_argument("--task", default="walk", help="name in tasks/ or path to a task file")
    p.add_argument("--run", help="output directory (default runs/<robot>-<task>)")
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--init-std", type=float, default=0.7)
    p.add_argument("--final-std", type=float, default=0.25, help="exploration noise falls to this")
    p.add_argument("--entropy", type=float, default=0.003)
    p.add_argument("--resume", help="model.pt to continue from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default="cpu", choices=["cpu", "gpu"],
                   help="gpu steps the physics with MuJoCo Warp (install the gpu extra)")
    p.add_argument("--no-clips", action="store_true", help="do not film evaluations on this machine")
    p.add_argument("--eval-every", type=int, default=25, help="iterations between evaluations")
    p.add_argument("--device", default=None, help="the GPU backend's device (default cuda:0)")
    p.add_argument("--mem-fraction", type=float, default=None,
                   help="GPU: the share of the device's memory this run may take (default: the remote profile's)")
    p.add_argument("--stream-worlds", type=int, default=64, help="worlds streamed to Robot Studio's live view (0: none)")
    p.add_argument("--reward-scale", type=float, default=1.0,
                   help="multiply rewards by this before computing returns (Brax's reward_scaling; Mico's GPU trainer: 0.015)")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("skills", help="walk, get up, sit and stand up with three policies on one robot")
    p.add_argument("--robot", required=True)
    p.add_argument("--walk", required=True, help="run folder with policy.onnx + policy.json")
    p.add_argument("--getup", required=True)
    p.add_argument("--posture", required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", help="write the results as JSON here")
    p.set_defaults(fn=cmd_skills)

    p = sub.add_parser("follow", help="mirror a run training on another machine and film it here")
    p.add_argument("remote", help="rsync source of the run directory, e.g. host:/path/to/runs/my-run")
    p.add_argument("--every", type=float, default=20.0)
    p.set_defaults(fn=cmd_follow)

    p = sub.add_parser("eval", help="vetting report for a trained run")
    p.add_argument("run")
    p.add_argument("--task", help="evaluate on a different task than it was trained on")
    p.add_argument("--seconds", type=float, default=None, help="default: 10 s per command, or the task's [evaluate]")
    p.add_argument("--out", help="where to write the report (default <run>/report.json)")
    p.add_argument("--video", action="store_true")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("still", help="how still a run's policy stands at a zero command (and after stopping)")
    p.add_argument("run")
    p.add_argument("--robot", help="evaluate on another manifest or bundle than the run's own")
    p.add_argument("--task", help="evaluate on a different task than it was trained on")
    p.add_argument("--seconds", type=float, default=20.0, help="measured after the zero command (less 1.5 s settling)")
    p.add_argument("--worlds", type=int, default=8, help="worlds per case, each at another point of the gait clock")
    p.add_argument("--out", help="where to write the result (default <run>/stillness.json)")
    p.set_defaults(fn=cmd_still)

    from .remote import add_parser as add_remote_parser

    add_remote_parser(sub)

    p = sub.add_parser("serve", help="training dashboard in the browser")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    p.set_defaults(fn=cmd_serve)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
