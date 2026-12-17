"""Why a policy shakes on the robot when a script doesn't (2026-12-11, the user after the first bench test: the swing
"performed the movements as expected but was shaking too much"; scripted moves don't).

Replays a recorded policy segment of runtime/logs/run_*.npz through the policy's network, frame by frame, from the
recorded readings (the runtime's own observation: gyro, gravity, q - home, speed from successive positions, the
last action, the clock), and checks the replay gives the recorded targets. Then asks what the shake hangs on, by
replaying with one input changed: the joint speeds zeroed or low-passed, the gyro zeroed, the positions low-passed.
(Open loop: the recorded readings stay as they were, so this shows which input the network turns into fast
actions, not what the robot would then do.)

    .venv/bin/python robots/crab-hd1910-hang/analysis/policy_shake.py gym/runs/<run> [--date 20261210] [--min-s 5]
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "runtime"))


def segments(date, mode=4):
    """Every unbroken stretch of a mode (4: policy) in a day's logs: (frames, the frame before it)."""
    fs = sorted(glob.glob(str(HERE.parent / "runtime" / "logs" / f"run_{date}_*.npz")))
    a = np.concatenate([np.load(f, allow_pickle=True)["frames"] for f in fs])
    m = a[:, 1].astype(int)
    out, i = [], 0
    while i < len(a):
        j = i
        while j < len(a) and m[j] == m[i]:
            j += 1
        if m[i] == mode:
            out.append((a[i:j], a[i - 1]))
        i = j
    return out


def fast_share(x, hz=50.0, above=5.0):
    """Share of a signal's moving power above a frequency, and its RMS acceleration (rad/s^2), per column."""
    x = x - x.mean(0)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / hz)
    return p[f >= above].sum(0) / (p[1:].sum(0) + 1e-12), np.sqrt((np.diff(x, 2, axis=0) ** 2).mean(0)) * hz * hz


class Net:
    def __init__(self, run):
        import onnxruntime as ort
        from style import Style
        m = json.loads((Path(run) / "policy.json").read_text())
        self.m, self.home = m, np.asarray(m["home"], float)
        self.blocks = [b for b, _ in m["observation"]]
        self.s = ort.InferenceSession(str(Path(run) / "policy.onnx"), providers=["CPUExecutionProvider"])
        self.style = Style(m["style"], list(m["joints"]), self.home, float(m.get("home_height_m", 0.09))) \
            if m.get("style") else None
        self.scale, self.filt, self.clip = float(m["action_scale"]), float(m["action_filter"]), float(m["network_output_clip"])
        self.hz, self.clock = float(m["control_hz"]), float(m.get("clock_hz", 0.0))

    def replay(self, q, qd, gyro, grav, closed_action=True, speed_gain=1.0, filt=None):
        """Targets and raw network outputs for a recorded stretch (command zero, move 0)."""
        n = q.shape[1]
        act, phase, tg, raw = np.zeros(n), 0.0, [], []
        f = self.filt if filt is None else filt
        for k in range(len(q)):
            parts = {"gyro": gyro[k], "gravity": grav[k], "joint_pos_minus_home": q[k] - self.home,
                     "joint_vel": qd[k] * speed_gain, "last_action": act, "command_fwd_side_turn_normalised": np.zeros(3),
                     "gait_clock_sin_cos": np.array([math.sin(phase), math.cos(phase)]), "move_index": np.zeros(1),
                     "goal_index": np.zeros(1), "reference_progress": np.zeros(1)}
            o = np.concatenate([parts[b] for b in self.blocks]).astype(np.float32)[None]
            r = np.clip(self.s.run(None, {"obs": o})[0][0], -self.clip, self.clip)
            act = act + f * (r - act)
            base = self.home if self.style is None else self.style.reference(phase, np.zeros(3))
            tg.append(base + self.scale * act)
            raw.append(r)
            phase = (phase + 2 * math.pi * self.clock / self.hz) % (2 * math.pi)
        return np.asarray(tg), np.asarray(raw)


def lowpass(x, alpha):
    y = x.copy()
    for k in range(1, len(x)):
        y[k] = y[k - 1] + alpha * (x[k] - y[k - 1])
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--date", default="20261210")
    ap.add_argument("--min-s", type=float, default=5.0)
    a = ap.parse_args()
    net = Net(a.run)
    joints = [j[:-6] for j in net.m["joints"]]
    legs = np.array([not j.startswith(("LF", "RF")) for j in joints])
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    for seg, before in segments(a.date):
        if len(seg) < a.min_s * 50:
            continue
        q, tgt, gyro, grav = seg[:, 3:25], seg[:, 25:47], seg[:, 47:50], seg[:, 50:53]
        t = seg[:, 0]
        qp = np.vstack([before[3:25], q])
        dt = np.diff(np.concatenate([[before[0]], t]))
        qd = np.diff(qp, axis=0) / np.maximum(dt, 1e-3)[:, None]
        rep, _ = net.replay(q, qd, gyro, grav)
        match = np.sqrt(((rep - tgt) ** 2).mean())
        print(f"\nsegment of {len(seg) / 50:.1f} s: replay differs from the recorded targets by {match:.4f} rad RMS "
              f"(recorded targets move {np.sqrt(((tgt - tgt.mean(0)) ** 2).mean()):.3f})")
        if match > 0.03:
            print("   not this policy (or another move): skipped")
            continue
        share, acc = fast_share(tgt)
        qs, qa = fast_share(q)
        print(f"   recorded targets: legs' power above 5 Hz {share[legs].mean():.0%}, RMS acceleration "
              f"{acc[legs].mean():.0f} rad/s^2 (legs), {acc[~legs].mean():.0f} (arms)")
        print(f"   measured joints:  legs' power above 5 Hz {qs[legs].mean():.0%}, acceleration {qa[legs].mean():.0f}")
        print(f"   speed input: RMS {np.sqrt((qd ** 2).mean()):.2f} rad/s; legs {np.sqrt((qd[:, legs] ** 2).mean()):.2f}")
        cases = {"as recorded": (q, qd, gyro, 1.0),
                 "joint speeds zeroed": (q, qd, gyro, 0.0),
                 "joint speeds low-passed (0.3)": (q, lowpass(qd, 0.3), gyro, 1.0),
                 "gyro zeroed": (q, qd, gyro * 0, 1.0),
                 "gyro and speeds zeroed": (q, qd, gyro * 0, 0.0),
                 "positions low-passed (0.3), speeds from them": None}
        for name, c in cases.items():
            if c is None:
                ql = lowpass(q, 0.3)
                c = (ql, np.vstack([qd[:1], np.diff(ql, axis=0) * 50]), gyro, 1.0)
            r, raw = net.replay(c[0], c[1], c[2], grav, speed_gain=c[3])
            s, ac = fast_share(r)
            print(f"   {name:46s} legs' target acceleration {ac[legs].mean():6.1f} rad/s^2, above 5 Hz {s[legs].mean():4.0%}"
                  f" | raw output step RMS {np.sqrt((np.diff(raw, axis=0) ** 2).mean()):.3f}")


if __name__ == "__main__":
    main()
