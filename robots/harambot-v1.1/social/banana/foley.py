"""Light, original timing effects for the animatic. Time is in edit frames."""

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out_social/banana"
SR = 48000


def contacts(take):
    """Where the CAD sole / palm crosses 1.6 mm above the mat in the retimed takes."""
    src = ROOT / "mico-mujoco/cad"
    buf = (src / "parts.bin").read_bytes()
    for part in json.loads((src / "parts.json").read_text())["parts"]:
        if not part["name"].startswith(("Sole ", "Palm pad ")):
            continue
        b = list(take["bodies"]).index(part["body"])
        v = np.frombuffer(buf, "f", 3 * part["nvert"], part["offset"]).reshape(-1, 3)
        v = (v * 0.001 - take["rest"][b]) @ take["basis"][b]
        height = (take["rot"][:, b, 2, :] @ v.T).min(axis=1) + take["xyz"][:, b, 2]
        for n in np.where((height[1:] < 0.0016) & (height[:-1] >= 0.0016))[0] + 1:
            if n < 85 or 189 <= n <= 270:
                yield int(n), "forearm" in part["body"], 0.13 if "left" in part["body"] else -0.13


def mix():
    take = dict(np.load(OUT / "motion.npz"))
    fps = int(take["fps"])
    rng = np.random.default_rng(744)
    samples = SR * len(take["qpos"]) // fps
    sound = np.zeros((samples, 2))

    def put(frame, wave, gain, pan=0):
        i = round(frame * SR / fps)
        j = min(samples, i + len(wave))
        sound[i:j] += wave[: j - i, None] * gain * np.sqrt([1 - pan, 1 + pan])

    def noise(t, low, high):
        filt = butter(2, (low, high), fs=SR, btype="bandpass", output="sos")
        x = sosfilt(filt, rng.standard_normal(len(t)))
        return x / x.std()

    def oscillator(freq):
        return np.sin(2 * np.pi * np.cumsum(freq) / SR)

    def air(n, length, low, high, gain, pan=0):
        t = np.arange(round(length * SR)) / SR
        put(n, noise(t, low, high) * np.sin(np.pi * t / length) ** 2, gain, pan)

    def puff(n, start, end, length, gain, pan=0):
        t = np.arange(round(length * SR)) / SR
        note = oscillator(end + (start - end) * np.exp(-5 * t / length))
        put(n, note * np.exp(-4 * t / length) * np.minimum(1, t / 0.002), gain, pan)

    # A quiet workshop, then little gear sweeps driven by joint speed, with no servo layer over the cuts.
    t = np.arange(samples) / SR
    put(0, noise(t, 100, 780) + 0.21 * noise(t, 1900, 4200), 0.0028)
    q = take["qpos"][:, 7:]
    speed = np.linalg.norm(np.gradient(q, axis=0), axis=1)
    speed[174:178] = 0
    envelope = np.interp(t * fps, np.arange(len(q)), np.minimum(1, speed / 0.32))
    envelope *= np.interp(
        t * fps,
        [0, 76, 80, 96, 98, 173, 179, 267, 270, 276, 280, 316, 322, 330, 341],
        [0.6, 0.6, 1, 1, 0, 0, 0.72, 0.72, 0.5, 0.5, 0.1, 0.1, 0.46, 0.32, 0],
    )
    hz = 280 + 335 * envelope + 6 * np.sin(2 * np.pi * 52 * t) + 15 * np.sin(2 * np.pi * 6 * t)
    put(
        0,
        envelope * (0.015 * oscillator(hz) + 0.009 * oscillator(2.07 * hz) + 0.012 * noise(t, 750, 2230)),
        1,
    )

    for n, hand, side in sorted(contacts(take)):
        pan = side + (0.28 * np.clip((n - 224) / 40, -1, 1) if n > 176 else -0.05)
        # Diagonal pairs in the knuckle walk land within a frame of one another.
        amp = rng.uniform(0.86, 1.08) * (1 if n < 85 else 0.88 if hand else 0.44)
        pitch = rng.uniform(0.9, 1.08)
        puff(n, (315 if hand else 255) * pitch, 114 * pitch, 0.122, 0.128 * amp, pan)
        puff(n + 0.08, 845 * pitch, 433 * pitch, 0.044, 0.058 * amp, pan)
        air(n - 0.12, 0.022, 560, 2700, 0.052 * amp, pan)
        air(n + 0.28, 0.04, 1300, 5200, 0.011 * amp, pan)

    # A stop, a turn and two progressively shorter pairs of glances.
    air(78, 0.51, 450, 1800, 0.024)
    puff(94.6, 680, 317, 0.068, 0.072)
    for f, level in [(90, 1.0), (147, 1.2)]:
        air(f - 3.1, 0.168, 134, 1150, 0.043 * level)
        puff(f, 164, 68, 0.245, 0.21 * level)
        air(f - 0.08, 0.032, 430, 2100, 0.044 * level)
    for f, hz in [(120, 1175.0), (164, 1568.0)]:
        air(f - 2, 0.092, 1350, 6200, 0.021, 0.12)
        for partial, amp in [(1, 0.083), (2.01, 0.026), (3.1, 0.009)]:
            puff(f, hz * partial * 1.012, hz * partial, 0.51 if f == 120 else 0.305, amp, 0.12)

    # Feet leave the mat, knuckles land, then a short scuff as he brakes.
    air(175, 0.31, 170, 1340, 0.063, -0.2)
    air(185, 0.29, 230, 1020, 0.051, -0.23)
    puff(191, 169, 66, 0.255, 0.24, -0.20)
    air(265, 0.21, 530, 3400, 0.031, 0.2)
    puff(270, 380, 112, 0.124, 0.091, 0.2)

    # Peel, three distinct chews, then a gulp. Each has a soft body and a short irregular snap.
    air(275, 0.132, 650, 5400, 0.056)
    puff(278, 970, 330, 0.155, 0.19)
    puff(278, 350, 125, 0.153, 0.14)
    for i, frame in enumerate((288, 297, 306)):
        pitch = (1, 0.94, 0.83)[i]
        air(frame - 2.6, 0.096, 350, 1950, 0.035)
        puff(frame - 0.18, 410 * pitch, 103 * pitch, 0.15, 0.23)
        puff(frame + 0.42, 870 * pitch, 247 * pitch, 0.098, 0.086)
        air(frame - 0.32, 0.045, 290, 2170, 0.064)
        for _ in range(13):
            air(
                frame + rng.uniform(-0.13, 1.9),
                rng.uniform(0.004, 0.016),
                780,
                6500,
                rng.uniform(0.012, 0.036),
            )
        puff(frame + 1.6, 324 * pitch, 142 * pitch, 0.097, 0.083)
    puff(322, 428, 124, 0.20, 0.153, -0.15)
    puff(325, 231, 96, 0.214, 0.12, -0.15)
    air(322, 0.16, 220, 1230, 0.039, -0.15)

    dry = sound.copy()
    for delay, amp in [(0.019, 0.13), (0.035, 0.088), (0.054, 0.061), (0.085, 0.04), (0.119, 0.021)]:
        at = int(SR * delay)
        sound[at:] += amp * dry[:-at, ::-1]
    sound *= np.interp(t, [0, 0.02, t[-1] - 0.16, t[-1]], [0, 1, 1, 0])[:, None]
    sound = np.tanh(sound * 2.35)
    sound *= 0.79 / np.max(np.abs(sound))
    wavfile.write(OUT / "Foley.wav", SR, np.round(sound * 32767).astype("<i2"))


if __name__ == "__main__":
    mix()
