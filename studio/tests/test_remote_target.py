"""Studio's GPU target for robogym robots (robogym/studio_adapter.py) against a fake server: a local folder stands in
for the profile's root, its "ssh" runs in that folder and a stand-in trainer replaces robogym train. Nothing contacts
a real server and no GPU job is started; the dry run is checked to touch nothing."""

from __future__ import annotations

import getpass
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("robogym")
from robogym import remote as rg_remote  # noqa: E402
from robogym.studio_adapter import RemoteRun, RobogymRobot, remote_profiles, server_status  # noqa: E402

import robogym.studio_adapter as adapter  # noqa: E402
from studio.robot import Robot, TrainTarget  # noqa: E402
from studio.runs import RunStore  # noqa: E402

PROFILES = """default = "gpu-box"
[profiles.gpu-box]
host = "gpu-box.invalid"
root = "/srv/me-robotics"
gpus = [4, 5]
[profiles.gym-only]
host = "gpu-box.invalid"
root = "/srv/me-gym"
gpus = [3]
env = "prebuilt"
layout = "gym"
[profiles.broken]
host = "x"
root = "/x"
gpus = []
"""

# Stands in for `robogym train` on the server: writes a run folder the way robogym does, a step every 0.1 s, and on
# SIGINT saves (model.pt) and stops, as robogym's Ctrl-C does.
FAKE_TRAINER = r'''
import json, signal, sys, time
from pathlib import Path
run = Path(sys.argv[sys.argv.index("--run") + 1])
robot = sys.argv[sys.argv.index("--robot") + 1]
run.mkdir(parents=True, exist_ok=True)
(run / "config.json").write_text(json.dumps({"robot": robot, "task": "walk", "n_worlds": 8}))
stop = {"asked": False}
signal.signal(signal.SIGINT, lambda *_: stop.update(asked=True))
history = []
for it in range(1, int(sys.argv[sys.argv.index("--iterations") + 1]) + 1):
    history.append({"it": it, "steps": it * 192, "ret": float(it)})
    (run / "history.json").write_text(json.dumps(history))
    print(f"iteration {it}", flush=True)
    time.sleep(0.1)
    if stop["asked"]:
        (run / "model.pt").write_text("saved")
        print("stop asked: saved", flush=True)
        break
(run / "log.txt").write_text("done in 1 s\n")
'''


class FakeRemote(rg_remote.Remote):
    """robogym.remote.Remote with the server replaced by a local folder."""

    def __init__(self, profile, server: Path, trainer: Path):
        super().__init__(profile)
        self.server, self.trainer = server, trainer
        self.synced = 0

    def _here(self, s: str) -> str:
        return s.replace(f"{self.p.host}:{self.p.root}", str(self.server)).replace(self.p.root, str(self.server))

    def ssh_bytes(self, cmd, check=True, capture=True, timeout=120):
        r = subprocess.run(["bash", "-c", f"cd {self.server} && {self._here(cmd)}"], capture_output=True,
                           timeout=timeout)
        if check and r.returncode:
            raise RuntimeError(r.stderr.decode())
        return r.stdout

    def rsync(self, *args, timeout=1800):
        subprocess.run(["rsync", "-a", *[self._here(a) for a in args]], check=True, timeout=timeout)

    def sync(self):
        self.synced += 1

    def whoami(self):
        return getpass.getuser()

    def alive(self, pid):
        """On the server the trainer is reaped when it ends; here it is this test's child: reap it first."""
        if getattr(self, "proc", None) is not None and self.proc.pid == int(pid):
            return self.proc.poll() is None
        return super().alive(pid)

    def gpus(self):
        return [{"index": 4, "name": "GPU", "used": 1000, "total": 81000, "util": 3},
                {"index": 5, "name": "GPU", "used": 9000, "total": 81000, "util": 40}]

    def launch(self, name, cwd, command, run_dir=None, gpu="auto", env=None):
        """As Remote.launch, the command started in root/cwd with its output in run_dir/train.log, but locally and
        with the stand-in trainer for {python} -u -m robogym.cli."""
        g = self.pick_gpu(gpu)
        rd = self.server / run_dir
        rd.mkdir(parents=True, exist_ok=True)
        args = command.split()[3:]                                  # {python} -u -m robogym.cli train ...
        log = open(rd / "train.log", "ab")
        proc = subprocess.Popen([sys.executable, "-u", str(self.trainer), *args], cwd=self.server / cwd, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        rec = {"name": name, "host": self.p.host, "profile": self.p.name, "user": self.whoami(), "gpu": g,
               "pid": proc.pid, "start": "now", "cwd": cwd, "command": command}
        (rd / "remote.json").write_text(json.dumps(rec))
        self.proc = proc
        return rec


@pytest.fixture
def gym(tmp_path, tiny_mjcf):
    """A gym folder with a tiny robot's manifest (its MJCF beside it) and one task."""
    g = tmp_path / "gym"
    (g / "robots").mkdir(parents=True)
    (g / "tasks").mkdir()
    (g / "tasks" / "walk.toml").write_text('description = "walk"\n')
    (g / "robots" / "tiny.xml").write_text(tiny_mjcf)
    (g / "robots" / "tiny.toml").write_text('name = "tiny"\nmjcf = "tiny.xml"\nbase_body = "base_link"\n'
                                            'feet = ["foot"]\n[home]\nleg_joint = 0.3\n')
    return g


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    f = tmp_path / "remote.toml"
    f.write_text(PROFILES)
    monkeypatch.setattr(rg_remote, "CONFIG", f)
    monkeypatch.delenv("ROBOTICS_REMOTE", raising=False)
    return f


def test_profiles_become_gpu_targets(profiles, tmp_path):
    assert [p.name for p in remote_profiles()] == ["gpu-box", "gym-only"]      # the broken one is left out
    repo_gym = Path(rg_remote.__file__).resolve().parent.parent
    toml = tmp_path / "robot.toml"
    toml.write_text(f'id = "crab-mini"\n[gym]\nmanifest = "{repo_gym / "robots" / "crab-mini.toml"}"\n'
                    '[studio]\nadapter = "robogym"\n')
    robot = RobogymRobot(toml)                                                   # no model is loaded for this
    t = robot.target("gpu:gpu-box")
    assert t.remote and t.dry_run_flag == "--dry-run" and t.status and t.where == "gpu-box.invalid GPU 4/5"
    cmd = robot.train_command(t, "walk-s0", "walk-v3", 2 * 4096 * 24, 4096, 1, resume=True)
    assert cmd[:3] == ["-m", "robogym.studio_adapter", "remote-train"]
    assert cmd[cmd.index("--iterations") + 1] == "2" and cmd[-1] == "--resume" and "--profile" in cmd
    follow = robot.follow_command(t, "walk-s0")
    assert follow[2] == "remote-follow" and follow[follow.index("--name") + 1] == "walk-s0"
    # a follower of this robot's run is adopted after a studio restart; another robot's is not
    ps = ["/x/.venv/bin/python3", "-u", *cmd]
    assert robot.parse_training_command(ps) == ("walk-s0", ps[ps.index("remote-train"):], "gpu:gpu-box")
    other = [a.replace("crab-mini.toml", "crab-xl.toml") for a in ps]
    assert robot.parse_training_command(other) is None
    assert robot.follow_command(robot.target("cpu"), "x") is None


def test_dry_run_prints_the_plan_and_touches_nothing(profiles, gym):
    out = subprocess.run([sys.executable, "-m", "robogym.studio_adapter", "remote-train", "--profile", "gpu-box",
                          "--manifest", str(gym / "robots" / "tiny.toml"), "--name", "tiny-s0", "--task", "walk",
                          "--worlds", "4096", "--iterations", "10", "--dry-run"],
                         capture_output=True, text=True, timeout=120,
                         env={**os.environ, "ROBOTICS_REMOTE_CONFIG": str(profiles)})
    assert out.returncode == 0, out.stderr
    assert "dry run, nothing was done" in out.stdout
    trains = "--robot bundles/tiny/tiny-s0/tiny.toml --task walk --run runs/tiny-s0 --worlds 4096 --iterations 10"
    assert trains in out.stdout
    assert "gpu-box.invalid:/srv/me-robotics/gym/runs/tiny-s0/" in out.stdout and "--backend gpu" in out.stdout
    assert not (gym / "bundles").exists()                                         # not even bundled


def test_start_follow_and_stop_against_a_fake_server(profiles, gym, tmp_path, capfd):
    server = tmp_path / "server"
    (server / "gym").mkdir(parents=True)
    trainer = tmp_path / "fake_trainer.py"
    trainer.write_text(FAKE_TRAINER)
    profile = rg_remote.load_profile("gpu-box", config=profiles)
    rem = FakeRemote(profile, server, trainer)
    run = RemoteRun(profile, "tiny-s0", remote=rem, gym=gym, say=print)
    rec = run.start(gym / "robots" / "tiny.toml", "walk", 8, 40, 0)
    assert rem.synced == 1 and rec["gpu"] == 4                                    # the least used of the profile's
    assert (gym / "bundles" / "tiny" / "tiny-s0" / "tiny.toml").exists()          # frozen here, copied there
    assert (server / "gym" / "bundles" / "tiny" / "tiny-s0" / "tiny.toml").exists()
    assert json.loads((gym / "runs" / "tiny-s0" / "remote.json").read_text())["pid"] == rec["pid"]
    status = server_status(rem, profile, "tiny")
    assert [g["index"] for g in status["gpus"]] == [4, 5]
    assert [(r["name"], r["alive"], r["mine"], r["here"]) for r in status["runs"]] == [("tiny-s0", True, True, False)]
    time.sleep(0.5)
    run.pending = "interrupt"                                                      # Studio's Stop & save (Ctrl-C)
    run.follow(every=0.2)
    local = gym / "runs" / "tiny-s0"
    assert (local / "model.pt").read_text() == "saved"                            # it saved before stopping
    assert (local / "config.json").exists() and json.loads((local / "history.json").read_text())
    assert not (local / "train.log").exists()                                     # its log came through stdout
    printed = capfd.readouterr().out
    assert "iteration 1" in printed and "stop asked: saved" in printed and "asked tiny-s0 to save and stop" in printed
    assert "the remote run has ended" in printed


def test_mirrored_run_is_listed_under_its_robot(gym, tmp_path, monkeypatch):
    """A run trained on a bundle Studio cut for it (gym/bundles/<manifest>/<run>/) belongs to the robot."""
    monkeypatch.setattr(adapter, "GYM", gym)
    toml = tmp_path / "robot.toml"
    toml.write_text(f'id = "tiny"\n[gym]\nmanifest = "{gym / "robots" / "tiny.toml"}"\n[studio]\nadapter = "robogym"\n')
    robot = RobogymRobot(toml)
    for name, trained_on in (("mine", "bundles/tiny/mine/tiny.toml"), ("direct", "robots/tiny.toml"),
                             ("other", "bundles/crab-xl/x/crab-xl.toml")):
        (gym / "runs" / name).mkdir(parents=True)
        (gym / "runs" / name / "config.json").write_text(json.dumps({"robot": trained_on, "task": "walk"}))
    assert robot.run_format.hidden(gym / "runs") == {"other"}


def test_kill_and_ownership(profiles, gym, tmp_path, capfd):
    server = tmp_path / "server"
    (server / "gym").mkdir(parents=True)
    trainer = tmp_path / "fake_trainer.py"
    trainer.write_text(FAKE_TRAINER)
    profile = rg_remote.load_profile("gpu-box", config=profiles)
    rem = FakeRemote(profile, server, trainer)
    run = RemoteRun(profile, "tiny-kill", remote=rem, gym=gym, say=print)
    rec = run.start(gym / "robots" / "tiny.toml", "walk", 8, 1000, 0)
    rd = server / "gym" / "runs" / "tiny-kill"
    other = json.loads((rd / "remote.json").read_text())
    (rd / "remote.json").write_text(json.dumps({**other, "user": "someone-else"}))
    assert "not you: not touched" in run.interrupt()                              # never another person's run
    (rd / "remote.json").write_text(json.dumps(other))
    run.pending = "kill"                                                           # Studio's Kill (SIGTERM)
    run.follow(every=0.2)
    rem.proc.wait(timeout=10)
    assert rem.proc.returncode == -signal.SIGKILL and not (gym / "runs" / "tiny-kill" / "model.pt").exists()
    assert rec["pid"] == rem.proc.pid


def test_studio_trainer_dry_run(tmp_path):
    """Trainer.start(dry_run=True) adds the target's flag, and logs what the script printed."""
    script = tmp_path / "plan.py"
    script.write_text("import sys\nprint('plan:', ' '.join(sys.argv[1:]))\n")

    class R(Robot):
        root = tmp_path
        tasks = []
        targets = [TrainTarget("gpu", "GPU", script, remote=True, dry_run_flag="--dry-run", where="box GPU 1")]

    class NoDryRun(R):
        targets = [TrainTarget("gpu", "GPU", script, remote=True)]

    trainer = RunStore(R()).trainer
    trainer.start("r1", "gpu", "walk", 1e6, 8, False, 0, dry_run=True)
    trainer.proc.wait(timeout=30)
    s = trainer.status()
    assert s["dry_run"] and not s["running"] and s["remote"] == "box GPU 1"
    assert "plan: --name r1" in s["log"] and s["log"].rstrip().endswith("--dry-run")
    with pytest.raises(RuntimeError, match="no dry run"):
        RunStore(NoDryRun()).trainer.start("r2", "gpu", "walk", 1e6, 8, False, 0, dry_run=True)
