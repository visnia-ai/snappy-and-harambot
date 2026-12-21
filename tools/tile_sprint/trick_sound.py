"""Foley and score for the 18 second banana cut. All sounds generated at 48 kHz."""

import numpy as np
import sound as s
from scipy.signal import butter, sosfilt
from sound import (
    FPS,
    SR,
    chime,
    env,
    hz,
    master,
    motor,
    noise,
    phase,
    play,
    sine,
    strike,
    sweep,
    time,
)

OUT = s.OUT / "banana"
TIMELINE = dict(np.load(OUT / "race.npz"))


def extend(source, off, on):
    # Crossfade the original race beds around the new action. Event foley runs on the new clocks.
    frames = len(TIMELINE["frame"])
    extra = frames - len(s.race["frame"])
    result = np.zeros((frames * SR // FPS, 2))
    t = np.arange(len(source)) * FPS / SR
    result[: len(t)] += source * np.interp(t, [off, off + 6], [1.0, 0.0])[:, None]
    result[-len(t) :] += (
        source * np.interp(t + extra, [on, on + 5], [0.0, 1.0])[:, None]
    )
    return result


def sparkle(f, reply=False):
    # Same glass pair as cut 05B of the banana short, including the shorter answer.
    rng = np.random.default_rng(3530)

    def note(pitch, delay, d, gain, pan):
        t = time(d)
        overtones = [
            (1, 0.81, 0.21),
            (1.004, 0.19, 0.16),
            (2.009, 0.12, 0.064),
            (2.68, 0.22, 0.076),
            (4.03, 0.092, 0.043),
            (5.37, 0.043, 0.028),
        ]
        ring = sum(
            a * sine(pitch * r * t) * np.exp(-t / (tau * d)) for r, a, tau in overtones
        )
        grain = sosfilt(
            butter(2, [900, 4900], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=len(t)),
        )
        wave = (
            (ring + grain * np.exp(-t / 0.008) * 0.148)
            * np.minimum(1, t / 0.0016)
            * np.clip((d - t) / 0.018, 0, 1)
        )
        for dt, level, p in [
            (0, 1, pan),
            (0.028, 0.115, -pan),
            (0.051, 0.069, pan),
            (0.084, 0.033, 0),
        ]:
            play(f + (delay + dt) * FPS, wave, gain * 1.72 * level, p)

    if reply:
        note(880, 0, 0.202, 0.235, -0.10)
        note(1318.51, 0.059, 0.21, 0.215, 0.12)
    else:
        note(739.99, 0, 0.33, 0.204, -0.12)
        note(1108.73, 0.086, 0.454, 0.19, 0.16)


def pluck(f, key, d, volume, pan=0):
    t = time(d)
    p = hz(key) * t
    y = (
        sine(p + 0.067 * sine(2 * p) * np.exp(-22 * t))
        + 0.31 * sine(2.001 * p)
        + 0.14 * sine(3.008 * p)
    )
    play(f, y * np.exp(-4.2 * t / d) * env(t, 0.003, 0.032), volume, pan, s.music)


def reveal():
    # Duck the drums for the wrist reset. A little mechanical click, then the prize.
    sweep(222, 0.283, 830, 142, 0.161, -0.6)
    motor(
        225,
        237,
        [(225, 146), (231, 385), (237, 173)],
        [(225, 0.053), (233, 0.117), (237, 0.019)],
        -0.36,
    )
    for f in (231, 240):
        t = time(0.085)
        play(
            f,
            (0.48 * noise(t, 1390, 6130) + sine(620 * t))
            * env(t, 0.001, 0.031)
            * np.exp(-56 * t),
            0.161,
            0.33,
        )
    t = time(0.146)
    p = phase(260 + 575 * (1 - np.exp(-21 * t)))
    play(234.5, sine(p) * env(t, 0.003, 0.12) * np.exp(-9 * t), 0.234, 0.29)
    strike(235, 0.285, 0.15)
    sparkle(235)
    for start, key in [(236, 47), (241, 54), (246, 58), (249, 63), (253, 66)]:
        pluck(start, key, 0.254, 0.123, -0.25)
    # Ratchet low on the backswing then send the throw across the stereo field.
    sweep(253, 0.298, 439, 117, 0.121, 0.4)
    for f in [257, 258.4, 259.6]:
        t = time(0.073)
        play(
            f,
            (noise(t, 1200, 3800) + sine(678 * t))
            * env(t, 0.001, 0.023)
            * np.exp(-96 * t),
            0.071,
            -0.4,
        )
    sweep(260, 0.345, 131, 1298, 0.186, -0.38)
    strike(265, 0.335, -0.32)
    t = time(23.3 / FPS)
    x = t / t[-1]
    whistle = phase(
        (512 + 748 * np.sin(np.pi * x) ** 0.86 - 286 * x) * (1 + 0.018 * sine(11 * t))
    )
    air = noise(t, 630, 3950) * 0.20 + noise(t, 160, 590) * 0.37
    bend = sine(whistle) + 0.129 * sine(whistle * 2.002)
    y = (bend * (0.67 + 0.12 * sine(5 * t)) + air) * env(t, 0.055, 0.188)
    play(265.5, y, 0.136, -0.6 + 1.1 * x)


def bounce():
    # Three successively softer, shorter impacts, locked to the actual floor contact.
    for f, pitch, vol in [(289, 1, 0.356), (297, 1.32, 0.204), (302, 1.69, 0.105)]:
        t = time(0.192 / pitch)
        u = t * pitch
        p = phase((109 + 365 * np.exp(-35 * u)) * pitch)
        y = (sine(p) + 0.42 * sine(1.47 * p) + 0.17 * noise(t, 760, 3860)) * np.exp(
            -22 * u
        )
        y += 0.57 * noise(t, 118, 540) * np.exp(-50 * u)
        play(f, y * env(t, 0.001, 0.04), vol, -0.24)
    strike(289, 0.326)
    # A quiet, warm major ninth hangs in the air as the robot forgets the race.
    sparkle(305, True)
    for i, k in enumerate([52, 59, 63, 68, 71, 75, 78, 83]):
        pluck(304 + 1.59 * i, k, 0.62, 0.126 - 0.007 * i, -0.41 + 0.09 * i)
        t = time(0.89)
        p = hz(k) * t
        y = (sine(p) + sine(p * 0.996)) * 0.5
        play(304 + i * 0.63, y * env(t, 0.115, 0.48), 0.042, -0.3 + 0.08 * i, s.music)
    for f, k in [(309, 87), (315, 95), (318, 99)]:
        chime(f, k, 0.393, 0.097, -0.32)
    for f, v in [(306, 0.225), (310, 0.14), (318, 0.191), (322, 0.113)]:
        strike(f, v)


def overtake():
    motor(
        322,
        354,
        [(322, 86), (337, 273), (342, 181), (350, 303), (354, 198)],
        [(322, 0.028), (332, 0.14), (344, 0.158), (354, 0.026)],
        -0.22,
    )
    sweep(324, 0.31, 783, 171, 0.117, -0.43)
    t = time(0.691)
    x = t / t[-1]
    p = phase(335 - 119 * np.tanh(8 * (x - 0.54)))
    rush = (noise(t, 180, 1180) * 0.76 + sine(p) + 0.4 * sine(p * 2.013)) * env(
        t, 0.33, 0.36
    )
    play(331, rush, 0.129, -0.65 + 1.3 * x)
    for f, key in [(326, 35), (332, 42), (338, 47), (344, 51), (347, 54)]:
        pluck(f, key, 0.26, 0.162, 0.2)
    # Brake the music completely on the close-up, then a short, bright double take.
    sweep(349, 0.189, 921, 127, 0.126, 0.4)
    for f, key, vol in [(361, 75, 0.19), (362.75, 82, 0.197)]:
        t = time(0.287)
        p = phase(hz(key) * (1 - 0.32 * np.exp(-46 * t) + 0.006 * sine(11 * t)))
        y = (
            sine(p) + 0.36 * sine(2 * p) + 0.24 * sine(3 * p) + 0.15 * sine(4 * p)
        ) * env(t, 0.001, 0.197)
        play(f, y * vol, 1)
    strike(362, 0.406)
    chime(364, 94, 0.322, 0.111)
    sweep(371, 0.193, 377, 119, 0.107, 0.33)
    # Answer with the head turn, two quick steps and a rev as the race bed returns.
    sweep(375, 0.28, 113, 961, 0.159, -0.53)
    motor(
        374,
        403,
        [(374, 65), (385, 292), (393, 209), (403, 246)],
        [(374, 0.036), (384, 0.16), (397, 0.055), (403, 0.022)],
        0.4,
    )
    strike(380, 0.32, 0.23)


def main():
    s.score(original=False)
    s.fx = extend(s.fx, 222, 381)
    s.music = extend(s.music, 222, 381)
    s.footsteps(TIMELINE)
    reveal()
    bounce()
    overtake()
    master(s.fx, OUT / "Race-SFX.wav")
    master(s.fx + s.music, OUT / "Mix.wav")


if __name__ == "__main__":
    main()
