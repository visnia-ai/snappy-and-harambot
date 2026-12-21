"""Copy a robogym run's policy to the Pi with what the runtime needs beside it:
    .venv/bin/python robots/crab-hd1910-hang/runtime/put_policy.py gym/runs/<run> [--host denis@snappy.local]
policy.onnx and policy.json, plus bounds.json and, for a task that tracks a scripted motion (the salute),
reference.npz, the motion itself (policy.json names it but doesn't carry it). bounds.json: the run's task's [action.bounds] (targets the task never lets past,
such as walk-stride3's fingers locked at 0), which policy.json does not record. The runtime refuses a policy
without it.
Robot Studio must show the policies the robot has (the user, 2026-12-15): a run that is not one of its skills, or whose
policy git does not track, is named at the end with what to change."""
import argparse
import json
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gym"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--host", default="denis@snappy.local")
    ap.add_argument("--name", help="folder name on the Pi (default: the run's)")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    from robogym.tasks import load_task
    task = load_task(json.loads((run / "config.json").read_text())["task"])
    bounds = {k: list(map(float, v)) for k, v in task.get("action", {}).get("bounds", {}).items()}
    name = a.name or run.name
    with tempfile.TemporaryDirectory() as d:
        files = [run / "policy.onnx", run / "policy.json", Path(d) / "bounds.json"]
        (Path(d) / "bounds.json").write_text(json.dumps(bounds, indent=1) + "\n")
        if task.get("reference"):
            files.append(export_reference(task, Path(d) / "reference.npz"))
        subprocess.run(["ssh", a.host, f"mkdir -p ~/policies/{name}"], check=True)
        subprocess.run(["scp", "-q", *map(str, files), f"{a.host}:policies/{name}/"], check=True)
    print(f"{name}: {', '.join(f.name for f in files)} on {a.host}:~/policies/{name}")
    for line in studio_gaps(run):
        print("ROBOT STUDIO: " + line)


def studio_gaps(run):
    """What keeps Robot Studio from showing this run as the robot's policy."""
    skills = tomllib.loads((REPO / "robots/crab-hd1910-hang/robot.toml").read_text())["studio"].get("skills", {})
    gaps = []
    task = Path(json.loads((run / "config.json").read_text())["task"]).stem
    if task not in skills.values():                          # a skill names the task; git holds the run it plays
        gaps.append(f"{task} is not one of its skills: name it in robot.toml, [studio] skills ({', '.join(skills)})")
    if subprocess.run(["git", "ls-files", "--error-unmatch", str(run / "policy.onnx")], cwd=REPO,
                      capture_output=True).returncode:
        gaps.append(f"{run.name}/policy.onnx is not in git: let it in through gym/.gitignore, then run "
                    "gym/tests/test_studio_and_remote.py")
    return gaps


def export_reference(task, path, *, robot=None):
    """The scripted motion a reference task tracks (the salute, a flip), as the runtime plays it: its joints at each
    control step, made for the current design by the robot's own reference (gym/robogym/starts.py load_reference),
    with act_on_reference (the actions move the joints round it, lead_s ahead) or not (round home)."""
    import numpy as np
    from robogym.robot import load_robot
    from robogym.starts import load_reference
    if robot is None:
        robot = load_robot(str(REPO / "gym/robots/crab-hd1910-hang.toml"), n_variants=1)
    cfg = task["reference"]
    ref = load_reference(robot, cfg["name"])
    np.savez(path, joints=ref[:, robot.qpos_adr].astype(np.float64), dt=robot.dt, name=cfg["name"],
             act_on_reference=bool(cfg.get("act_on_reference", False)), lead_s=float(cfg.get("lead_s", 0.0)),
             episode_s=float(task.get("episode_s", 0.0)), model_hash=robot.model_hash,
             joint_names=np.asarray(robot.joints))
    return path


if __name__ == "__main__":
    main()
