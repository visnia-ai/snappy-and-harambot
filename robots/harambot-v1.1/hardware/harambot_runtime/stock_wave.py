"""Play the exported stock wave over a fixed, supported default pose."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np

ARM = ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow")
LAG_FRAMES = 6  # the 120 ms tracking envelope used in the supported hardware wave
POSE_TOLERANCE = math.radians(3.)
HEAD_TOLERANCE = math.radians(2.)
ENTRY_TOLERANCE = math.radians(15.)


@dataclass(frozen=True)
class StockWave:
    indices: np.ndarray
    targets: np.ndarray
    period: float


def load(root, config, pose):
    path = root / "wave.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    names = [j["name"] for j in config["joints"]]
    indices = np.array([names.index(name) for name in ARM])
    targets = np.asarray(data["targets"], dtype=float)
    limits = [config["joints"][i] for i in indices]
    if (data["model"] != config["body_model_hash"] or tuple(data["joints"]) != ARM
            or data["period"] != config["dt"] or data["period"] != .02
            or targets.shape != (151, len(ARM)) or not np.isfinite(targets).all()
            or not np.allclose(targets[[0, -1]], pose[indices], atol=1e-10, rtol=0)
            or np.any(targets < [j["lo"] for j in limits]) or np.any(targets > [j["hi"] for j in limits])):
        raise ValueError("The stock wave export does not match the installed default pose.")
    return StockWave(indices, targets, data["period"])


def prepare(root, config, pose, full_servos):
    import servo_bench as bench
    from pose_setup_pi import locked_servos, read

    wave = load(root, config, pose)
    if wave is None:
        return None, None
    ids = [config["joints"][i]["id"] for i in wave.indices]
    arm_cfg = dict(config, servo=dict(config["servo"], active_ids=ids))
    arm = locked_servos(arm_cfg, full_servos.bus.fd)
    arm.quiet = full_servos.quiet
    limits = np.array([np.frombuffer(read(arm, sid, bench.REG_MIN_ANGLE, 4), dtype="<u2") for sid in arm.ids])
    ticks = np.rint(arm.center + arm.sign * wave.targets * arm.tpr)
    if np.any(ticks < limits[:, 0]) or np.any(ticks > np.minimum(limits[:, 1], 4095)):
        raise ValueError("The stock wave exceeds a calibrated servo's electrical position limits.")
    return wave, arm


def fixed_pose_matches(actual, pose, fixed):
    error = np.abs(actual - pose)
    return bool(np.all(error[fixed] <= POSE_TOLERANCE) and np.all(error[-3:] <= HEAD_TOLERANCE))


def arm_follows_wave(wave, actual, frame):
    expected = wave.targets[max(0, frame - LAG_FRAMES):frame + 1]
    arm = actual[wave.indices]
    return bool(np.all(arm >= expected.min(axis=0) - POSE_TOLERANCE)
                and np.all(arm <= expected.max(axis=0) + POSE_TOLERANCE))


class KeyboardWave:
    """Align to the supported default pose and play one checked frame per control cycle."""

    def __init__(self, wave, pose, start, now, min_up):
        self.wave, self.pose, self.start = wave, pose, start
        self.started, self.previous, self.min_up = now, now, min_up
        self.frame = None
        self.outside_since = self.settle_until = None
        self.fixed = np.ones(len(pose), dtype=bool)
        self.fixed[wave.indices] = False

    @staticmethod
    def ready(actual, start, pose, gyro, gravity):
        return (np.max(np.abs(actual - pose)) <= ENTRY_TOLERANCE
                and np.max(np.abs(start - pose)) <= ENTRY_TOLERANCE
                and -gravity[2] >= math.cos(math.radians(8.)) and np.linalg.norm(gyro) < .5)

    def step(self, now, actual, gravity, previous_target):
        if now - self.previous > .075:
            raise TimeoutError("The wave lost timely servo feedback.")
        self.previous = now
        up = -float(gravity[2])
        if not self.min_up <= up <= 1.01:
            raise RuntimeError("The torso tilted out of the supported wave pose.")

        if self.frame is None:
            elapsed = now - self.started
            if np.max(np.abs(actual - previous_target)) > ENTRY_TOLERANCE:
                raise RuntimeError("Harambot moved away from the wave's starting pose.")
            if elapsed < 1.:
                blend = .5 - .5 * math.cos(math.pi * elapsed)
                return self.start + blend * (self.pose - self.start)
            if not (fixed_pose_matches(actual, self.pose, self.fixed)
                    and np.all(np.abs(actual - self.pose) <= POSE_TOLERANCE)):
                if elapsed > 1.6:
                    raise RuntimeError("The default pose did not settle for the wave.")
                return self.pose
            self.frame = 0

        if not fixed_pose_matches(actual, self.pose, self.fixed):
            raise RuntimeError("The body or head moved outside the fixed wave pose.")
        if arm_follows_wave(self.wave, actual, max(0, self.frame - 1)):
            self.outside_since = None
        elif self.outside_since is None:
            self.outside_since = now
        elif now - self.outside_since > .06:
            raise RuntimeError("The right arm left the checked wave path.")

        if self.frame < len(self.wave.targets):
            target = self.pose.copy()
            target[self.wave.indices] = self.wave.targets[self.frame]
            self.frame += 1
            if self.frame == len(self.wave.targets):
                self.settle_until = now + .6
            return target
        if now >= self.settle_until:
            if np.any(np.abs(actual - self.pose) > POSE_TOLERANCE):
                raise RuntimeError("The arm did not settle back to the default pose.")
            return None
        return self.pose


def play(wave, arm, pose, feedback, guard, *, max_tilt):
    target = pose.copy()
    fixed = np.ones(len(pose), dtype=bool)
    fixed[wave.indices] = False
    deadline = time.monotonic()
    previous = outside_since = None
    missed = 0

    def read_fixed(now):
        actual = feedback(now, max_tilt=max_tilt)
        if not fixed_pose_matches(actual, pose, fixed):
            raise RuntimeError("The body or head moved outside the fixed wave pose.")
        return actual

    guard()
    read_fixed(time.monotonic())
    for frame, angles in enumerate(wave.targets):
        time.sleep(max(0., deadline - time.monotonic()))
        guard()
        now = time.monotonic()
        if previous is not None and now - previous > .075:
            raise TimeoutError("The wave lost timely servo feedback.")
        previous = now
        target[wave.indices] = angles
        arm.write(target)
        actual = read_fixed(now)
        outside = not arm_follows_wave(wave, actual, frame)
        outside_since = (now if outside_since is None else outside_since) if outside else None
        if outside_since is not None and now - outside_since > .06:
            raise RuntimeError("The right arm left the checked wave path.")
        missed = missed + 1 if time.monotonic() - now > wave.period else 0
        if missed >= 5:
            raise TimeoutError("The wave repeatedly missed its control deadline.")
        deadline = now + wave.period

    settle = time.monotonic() + .6
    while True:
        guard()
        now = time.monotonic()
        actual = read_fixed(now)
        if now >= settle:
            if np.any(np.abs(actual - pose) > POSE_TOLERANCE):
                raise RuntimeError("The arm did not settle back to the default pose.")
            return
        time.sleep(max(0., now + .04 - time.monotonic()))
