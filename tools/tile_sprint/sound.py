"""Original kart-style score and effects. All event times use the same shutter clock as the video."""

from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import butter, sosfilt

OUT = Path(__file__).resolve().parents[2] / "out/tile-sprint"
race = dict(np.load(OUT / "race.npz"))
SR = 48000
FPS = int(race["fps"])
COUNT = int(len(race["frame"]) * SR / FPS)
rng = np.random.default_rng(1265)
fx = np.zeros((COUNT, 2))
music = np.zeros_like(fx)
tau = 2 * np.pi


def time(d):
    return np.arange(round(d * SR)) / SR


def hz(key):
    return 440 * 2 ** ((key - 69) / 12)


def sine(phase):
    return np.sin(tau * phase)


def phase(f):
    return np.cumsum(f) / SR


def env(t, attack=0.004, release=0.06):
    return (
        np.minimum(t / attack, 1) ** 0.7 * np.clip((t[-1] - t) / release, 0, 1) ** 1.35
    )


def noise(t, low, high):
    v = sosfilt(
        butter(3, (low, high), fs=SR, btype="bandpass", output="sos"),
        rng.standard_normal(len(t)),
    )
    return v / v.std()


def play(frame, wave, gain, pan=0, bus=None):
    if bus is None:
        bus = fx
    start = round(frame * SR / FPS)
    stop = min(len(bus), start + len(wave))
    if stop <= start:
        return
    loc = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    sig = wave * gain
    bus[start:stop, 0] += (sig * np.cos(loc))[: stop - start]
    bus[start:stop, 1] += (sig * np.sin(loc))[: stop - start]


def chime(frame, key, d, gain, pan=0, bus=None):
    t = time(d)
    p = t * hz(key)
    bell = (
        sine(p + 0.026 * sine(p * 2.002) * np.exp(-10 * t))
        + 0.34 * sine(p * 2.001) * np.exp(-11 * t)
        + 0.18 * sine(p * 3.98) * np.exp(-30 * t)
    )
    play(frame, env(t, 0.001, d * 0.4) * np.exp(-3.55 * t / d) * bell, gain, pan, bus)
    play(
        frame + 2.7,
        env(t, 0.005, d * 0.5) * np.exp(-4 * t / d) * sine(p * 0.998),
        gain * 0.2,
        -pan,
        bus,
    )


def sweep(frame, d, lo, hi, gain, pan, punch=0):
    t = time(d)
    x = t / d
    p = phase(lo * (hi / lo) ** x)
    y = 0.51 * sine(p + 0.08 * sine(p * 2)) + 0.28 * sine(2 * p) + 0.14 * sine(3 * p)
    y += noise(t, 220, 3500) * (0.28 + 0.26 * x)
    play(frame, y * env(t, d * 0.35, d * 0.56), gain, pan * (1 - 2 * x) + punch)


def strike(frame, gain, pan=0, bus=None):
    t = time(0.285)
    p = phase(47 + 144 * np.exp(-56 * t) + 32 * np.exp(-13 * t))
    y = np.tanh(1.37 * sine(p)) * np.exp(-13 * t) + 0.19 * noise(t, 920, 4860) * np.exp(
        -145 * t
    )
    play(frame, env(t, 0.0009, 0.069) * y, gain, pan, bus)


def motor(frame, end, curve, vol, pan):
    t = time((end - frame) / FPS)
    x = frame + t * FPS
    f = np.interp(x, *zip(*curve)) * (1 + 0.013 * sine(t * 18.4) + 0.003 * sine(t * 55))
    p = phase(f)
    whir = sum(
        sine(p * k + 0.011 * sine(t * 17)) * a
        for k, a in [(1, 0.64), (2, 0.51), (3, 0.22), (4, 0.13), (6, 0.082)]
    )
    whir += 0.18 * sine(p * 1.013) + 0.13 * sine(p * 3.01) + 0.17 * noise(t, 270, 1150)
    wave = whir * (0.82 + 0.18 * sine(p / 3)) * env(t, 0.055, 0.17)
    play(frame, wave * np.interp(x, *zip(*vol)), 1, pan)


def traffic():
    # A pulsed amber light, three lamp clicks, and a rising two-note electric start.
    for i, f in enumerate((0.5, 24.5, 48.5)):
        t = time(0.42)
        p = phase(hz(71) * (1 + 0.12 * np.exp(-250 * t) - 0.003 * t))
        tone = (
            sine(p)
            + 0.44 * sine(2 * p)
            + 0.22 * sine(3 * p)
            + 0.12 * sine(4 * p)
            + 0.27 * sine(p * 0.5)
        )
        plate = env(t, 0.003, 0.22) * (0.76 + 0.24 * np.exp(-30 * t))
        play(f, tone * plate, 0.255)
        play(f + 2.4, tone * plate, 0.038, 0.54 * (-1) ** i)
        strike(f, 0.30)
        t = time(0.08)
        play(f, noise(t, 1650, 7250) * env(t, 0.001, 0.02) * np.exp(-74 * t), 0.103)
    motor(
        1,
        24,
        [(1, 79), (10, 154), (16, 171), (24, 86)],
        [(1, 0.06), (14, 0.135), (24, 0.05)],
        -0.41,
    )
    motor(
        23,
        51,
        [(23, 115), (33, 203), (34, 176), (40, 228), (50, 130)],
        [(23, 0.038), (39, 0.134), (51, 0.049)],
        -0.31,
    )
    motor(
        45,
        76,
        [(45, 73), (55, 167), (60, 110), (72, 243), (76, 169)],
        [(45, 0.074), (67, 0.16), (75, 0.037)],
        0.35,
    )
    # Blink and head servo.
    sweep(30, 0.117, 1240, 381, 0.087, -0.29)
    sweep(51, 0.343, 400, 1020, 0.08, 0.54)
    sweep(64, 0.35, 102, 1287, 0.132, -0.46)
    for k, key in enumerate((78, 83, 87)):
        t = time(0.77 - k * 0.095)
        p = phase(hz(key) * (1 - 0.075 * np.exp(-96 * t)))
        wave = (
            (sine(p) + 0.36 * sine(2.003 * p) + 0.16 * sine(3 * p))
            * env(t, 0.004, 0.47)
            * (1 - 0.18 * t)
        )
        play(72 + k * 1.2, wave, [0.21, 0.185, 0.092][k], [0, -0.17, 0.23][k])
    chime(73, 95, 0.65, 0.082, 0.14)
    strike(72, 0.64)
    sweep(71, 0.67, 444, 60, 0.253, 0.74)


def footsteps(timeline=race, monkey_contacts=None, insert=0):
    extra = len(timeline["frame"]) - len(race["frame"])
    for name in ["Snappy", "Harambot"]:
        snappy = name == "Snappy"
        d = np.load(OUT / f"{name}.npz")
        contacts = (
            d["contacts"] if snappy or monkey_contacts is None else monkey_contacts
        )
        times = np.where(np.diff(contacts.astype(int), axis=0) > 0)[0] + 1
        last = -50
        for tick in times:
            if tick <= d["start"] or tick - last < 9:
                continue
            last = tick
            ticks = (
                timeline["tick"]
                if snappy
                else timeline.get("monkey_tick", timeline["tick"])
            )
            f = np.interp(tick, ticks, timeline["frame"])
            if f >= 348 + extra or 324 + extra <= f <= 335 + extra:
                continue
            strength = rng.uniform(0.076, 0.104)
            if (112 <= f < 139 or 201 <= f < 245) and not snappy:
                strength *= 0.28
            if (182 <= f < 201) and snappy:
                strength *= 0.22
            if extra and 225 <= f < 380 + insert:
                beat = f - insert
                if (
                    monkey_contacts is not None
                    and not snappy
                    and (249 <= beat < 290 or 363 <= beat < 380)
                ):
                    strength *= 0.83
                else:
                    strength *= 1.24 if snappy and 326 <= beat <= 354 else 0.22
            rate = (0.55 if 305 + extra <= f < 345 + extra else 1) * rng.uniform(
                0.93, 1.08
            )
            if 305 + extra <= f < 324 + extra:
                strength *= 1.33
            t = time(0.112 / rate)
            u = t * rate
            p = u * (286 if snappy else 174) + 0.14 * sine(54 * u) * np.exp(-120 * u)
            tick = (sine(p) + 0.51 * sine(1.67 * p) + 0.23 * sine(p * 3.87)) * np.exp(
                -49 * u
            )
            tick += (
                noise(t, 1000 if snappy else 550, 4680 if snappy else 2600)
                * np.exp(-104 * u)
                * 0.85
            )
            pan = -0.36 if snappy else 0.37
            play(f, tick * env(t, 0.0006, 0.03), strength, pan)
            if snappy:
                play(
                    f + 0.57,
                    env(t, 0.0007, 0.03) * sine(p * 2.01) * np.exp(-94 * u),
                    strength * 0.57,
                    pan,
                )


def engines(boosts=True):
    # A bright geared motor and a low one with independent wind-ups and gear changes.
    motor(
        72,
        311,
        [
            (72, 92),
            (96, 221),
            (101, 164),
            (130, 205),
            (142, 133),
            (202, 152),
            (210, 261 if boosts else 161),
            (224, 327 if boosts else 172),
            (228, 236),
            (259, 277),
            (274, 235),
            (294, 314),
            (301, 337),
            (311, 72),
        ],
        [
            (72, 0.062),
            (91, 0.09),
            (116, 0.12),
            (138, 0.061),
            (177, 0.037),
            (201, 0.075),
            (215, 0.126),
            (246, 0.065),
            (295, 0.092),
            (309, 0.026),
        ],
        -0.40,
    )
    motor(
        72,
        309,
        [
            (72, 63),
            (111, 137),
            (139, 142),
            (151, 185 if boosts else 151),
            (160, 309 if boosts else 159),
            (168, 220 if boosts else 164),
            (190, 261 if boosts else 175),
            (195, 167),
            (233, 129),
            (259, 172),
            (282, 195),
            (301, 238),
            (308, 61),
        ],
        [
            (72, 0.106),
            (105, 0.085),
            (112, 0.036),
            (140, 0.081),
            (155, 0.114),
            (188, 0.132),
            (201, 0.052),
            (245, 0.06),
            (293, 0.10),
            (309, 0.016),
        ],
        0.38,
    )
    for f, side in [(112, -1), (139, 1), (182, 1), (201, -1), (245, -1), (283, 1)]:
        sweep(f - 4, 0.27, 580, 105, 0.102, side * 0.81)


def boost(f, pan, keys):
    sweep(f - 7, 0.32, 252, 1746, 0.12, -pan, pan * 0.43)
    strike(f, 0.54, pan * 0.36)
    for k, key in enumerate(keys):
        chime(
            f + 0.4 + k * (2.45 if pan > 0 else 1.65),
            key,
            0.42,
            0.263 - 0.014 * k,
            pan * (1 - 0.23 * k),
        )
    t = time(0.76)
    x = t / 0.76
    if pan > 0:
        p = phase(122 + 462 * (1 - np.exp(-5 * x)) - 291 * x**2)
    else:
        p = phase(92 + 259 * (1 - np.exp(-7 * x)) - 174 * x**2 + 14 * sine(14 * t))
    jet = (
        noise(t, 320, 1860) * 0.62
        + noise(t, 80, 440) * 0.37
        + sine(p)
        + 0.48 * sine(2.01 * p)
    )
    play(f, jet * env(t, 0.035, 0.61), 0.121, pan * (1 - 1.6 * x))
    play(f + 1, noise(t, 2800, 7700) * env(t, 0.071, 0.45), 0.028, pan * 0.3)


def rhythm():
    # Light ska upstrokes and racing drums. 150 BPM, one beat every twelve frames.
    chords = [
        (35, (59, 63, 66, 73)),
        (35, (59, 63, 68, 73)),
        (32, (59, 63, 68, 70)),
        (28, (56, 59, 63, 66)),
        (30, (58, 61, 64, 68)),
    ]
    for beat in range(19):
        f = 72 + 12 * beat
        root, chord = chords[beat // 4]
        if beat % 4 in [0, 2] or beat >= 16:
            strike(f, 0.262, bus=music)
        if beat % 2 == 1 or beat == 18:
            t = time(0.192)
            snare = (
                noise(t, 700, 7800) * 0.76
                + noise(t, 290, 1480) * 0.38
                + 0.93 * sine(t * 205) * np.exp(-18 * t)
            ) * np.exp(-19 * t)
            play(f, snare * env(t, 0.001, 0.052), 0.161, -0.08, music)
        for k in range(2):
            t = time(0.116 - k * 0.025)
            play(
                f + 6 * k,
                noise(t, 6080, 14500) * env(t, 0.001, 0.045) * np.exp(-30 * t),
                0.022 + 0.018 * k,
                0.32 * (-1) ** beat,
                music,
            )
        for k, note in enumerate([root, root + [12, 7, 12, 10][beat % 4]]):
            t = time(0.179 if k == 0 else 0.127)
            p = hz(note) * t
            y = np.tanh(
                1.53 * sine(p) + 0.53 * sine(2 * p) + 0.27 * sine(3 * p)
            ) + 0.13 * sine(4 * p)
            play(
                f + k * 6,
                y * env(t, 0.004, 0.06) * np.exp(-2.2 * t),
                0.135 - 0.024 * k,
                0,
                music,
            )
        for k, key in enumerate(chord):
            t = time(0.147)
            p = hz(key) * t * (1 + 0.0015 * (k - 2))
            y = (
                sine(p + 0.072 * sine(p * 2) * np.exp(-10 * t))
                + 0.28 * sine(p * 2)
                + 0.18 * sine(p * 3.005)
            )
            play(
                f + 6 + k * 0.063,
                y * env(t, 0.006, 0.076) * np.exp(-6 * t),
                0.043,
                0.39 * (-1) ** k,
                music,
            )
    for i, f in enumerate((284, 288, 291, 294, 297)):
        t = time(0.144)
        p = phase(240 - i * 26 + 90 * np.exp(-38 * t))
        play(
            f,
            env(t, 0.001, 0.043)
            * (sine(p) + 0.29 * noise(t, 185, 3050))
            * np.exp(-17 * t),
            0.174,
            -0.36 + 0.18 * i,
            music,
        )


def shutter():
    sweep(299, 0.52, 851, 46, 0.175, 0.42)
    for f, v in [(304, 0.48), (308, 0.266), (318, 0.44), (321.5, 0.222)]:
        strike(f, v)
    # Leaf shutter and spring as the timers freeze.
    for f, pitch in [(327, 1), (328.65, 0.69), (330, 0.83)]:
        t = time(0.079)
        v = (
            noise(t, 1610 * pitch, 7430 * pitch)
            + 0.66 * noise(t, 370, 960)
            + sine(840 * t * pitch)
        )
        play(
            f, env(t, 0.00062, 0.03) * np.exp(-74 * t) * v, 0.24 if f == 327 else 0.127
        )
    chime(328, 90, 0.63, 0.127)
    sweep(337, 0.37, 174, 887, 0.116, 0.68)
    for i in range(2):
        t = time(0.73)
        conf = (noise(t, 1100, 6200) * 0.68 + noise(t, 230, 880)) * np.exp(-8 * t)
        play(348 + i * 1.1, env(t, 0.002, 0.22) * conf, 0.135, (-1) ** i * 0.62)


def victory():
    # Small synth-brass ensemble. Pick-up, punch, answer and held major sixth.
    for f, key, notes, d, g in [
        (331, 66, [54, 61], 0.106, 0.084),
        (334, 71, [59, 63], 0.13, 0.098),
        (338, 73, [61, 66], 0.145, 0.112),
        (342, 78, [64, 70], 0.173, 0.125),
        (348, 75, [54, 59, 66], 0.21, 0.149),
        (355, 78, [59, 63, 71], 0.29, 0.138),
        (365, 83, [59, 63, 78], 0.155, 0.124),
        (370, 82, [58, 61, 73], 0.143, 0.126),
        (375, 83, [59, 63, 68, 78], 0.92, 0.133),
    ]:
        for i, k in enumerate([key] + notes):
            t = time(d)
            p = phase(
                hz(k)
                * (
                    1
                    - 0.068 * np.exp(-t * 82)
                    + 0.004 * sine(5.1 * t) * np.minimum(4 * t, 1)
                )
                * (1.0 + 0.0013 * i)
            )
            tone = (
                sine(p)
                + 0.51 * sine(p * 2)
                + 0.269 * sine(3 * p)
                + 0.139 * sine(4 * p)
                + 0.073 * sine(5 * p)
            )
            play(
                f + i * 0.109,
                tone
                * env(t, 0.014, min(d * 0.51, 0.32))
                * (0.71 + 0.29 * np.exp(-18 * t)),
                g * (1 if i == 0 else 0.59),
                0 if i == 0 else (-1) ** i * 0.33,
            )
        if f >= 348:
            strike(f, 0.325)
    for i, key in enumerate((83, 87, 90, 95)):
        chime(378 + 2.4 * i, key, 0.54, 0.093, 0.65 - 0.38 * i)
    for f in [348, 375]:
        t = time(0.96)
        play(
            f,
            noise(t, 4050, 13300) * env(t, 0.003, 0.34) * np.exp(-3.8 * t),
            0.052,
            0.23,
            music,
        )


def master(bus, name):
    # Small room reflections, fast stereo-linked limiter and a 130 ms tail fade.
    sig = bus.copy()
    for seconds, g in [
        (0.031, 0.088),
        (0.047, 0.063),
        (0.067, 0.041),
        (0.092, 0.029),
        (0.126, 0.025),
        (0.188, 0.018),
    ]:
        lag = round(seconds * SR)
        sig[lag:] += bus[:-lag, ::-1] * g
    sig = sosfilt(butter(2, 36, "highpass", fs=SR, output="sos"), sig, axis=0)
    sig[-6240:] *= np.linspace(1, 0, 6240)[:, None]
    peak = maximum_filter1d(np.max(np.abs(sig), 1), size=1740)
    control = np.clip(0.71 / (peak + 1e-6), 0, 1)
    control = np.interp(
        np.arange(len(sig)) / 24,
        np.arange(len(peak[::24])),
        gaussian_filter1d(control[::24], 9),
    )
    sig = np.tanh(sig * control[:, None] * 1.55) * 0.905
    wavfile.write(OUT / name, SR, np.rint(sig * 32767).astype("<i2"))


def score(original=True, boosts=True):
    traffic()
    if original:
        footsteps()
    engines(boosts)
    if boosts:
        boost(152, 0.62, (83, 87, 90, 95))
        boost(207, -0.62, (73, 78, 82, 85, 90))
    rhythm()
    shutter()
    victory()


if __name__ == "__main__":
    score()
    master(fx, "Race-SFX.wav")
    master(fx + music, "Mix.wav")
