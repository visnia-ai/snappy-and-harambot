"""Refresh the step contacts and add a paper flip, a pen and a short plucked coda."""

import numpy as np
import pickup
import sound as s
import trick_sound as banana
from fable import EXPORT, EXTRA, LAST, PEN, PLATES, RACE, STRIKE, TURN
from sound import chime, env, hz, master, noise, phase, play, sine, time


def book():
    # A folded page opens, snaps against the spine and settles.
    t = time(0.486)
    x = t / t[-1]
    weight = np.sin(x * np.pi) ** 1.6
    sweep = noise(t, 155, 1280) * 0.62 + noise(t, 2850, 9700) * 0.22
    play(TURN, sweep * weight, 0.115, 0.73 - 1.42 * x)
    for k in range(4):
        t = time(0.19)
        v = (noise(t, 180, 790) + noise(t, 870, 6310) * 0.39) * env(t, 0.007, 0.16)
        play(TURN + 8 + k * 1.41, v, 0.091 / (1 + k * 0.72), -0.31 + k * 0.11)
    # Plucked strings, like a small music box after the brass finish.
    for f, key, volume in [
        (544, 47, 0.141),
        (545, 59, 0.145),
        (549, 66, 0.128),
        (554, 70, 0.115),
        (557, 71, 0.124),
        (562, 75, 0.135),
        (569, 71, 0.096),
        (577, 68, 0.10),
        (613, 47, 0.144),
        (616, 63, 0.167),
        (619, 66, 0.151),
        (622, 71, 0.175),
    ]:
        t = time(0.78)
        p = phase(hz(key) * (1 + 0.025 * np.exp(-56 * t) + 0.002 * sine(4 * t)))
        wave = (
            sine(p + 0.043 * sine(1.998 * p) * np.exp(-8 * t))
            + 0.48 * sine(p * 2) * np.exp(-4 * t)
            + 0.19 * sine(p * 3.008) * np.exp(-12 * t)
        )
        play(
            f + EXTRA,
            (wave + 0.1 * noise(t, 800, 4000) * np.exp(-174 * t))
            * env(t, 0.002, 0.22)
            * np.exp(-4.3 * t),
            volume * 1.14,
            0.25 * (-1) ** f,
            s.music,
        )
    # Match the double strike and the loop of each lowercase letter.
    for i, f in enumerate(
        [
            STRIKE,
            STRIKE + 3.1,
            PEN,
            PEN + 3.4,
            PEN + 5.9,
            PEN + 8.8,
            PEN + 11,
            PEN + 14,
            PEN + 17,
            PEN + 19,
        ]
    ):
        d = 0.131 if i < 2 or i == 9 else (0.093 if i % 2 else 0.075)
        t = time(d)
        x = t / d
        p = phase(
            (1080 + 420 * np.sin(x * np.pi) + 140 * np.sin(x * 11 + i))
            * (0.64 if i < 2 else 1)
        )
        scratch = (
            noise(t, 1800, 7800) * 0.60 + noise(t, 540, 1790) * 0.47 + 0.38 * sine(p)
        )
        play(
            f,
            scratch * env(t, 0.015, 0.057),
            0.081 if i < 2 or i == 9 else 0.053,
            -0.19 + 0.45 * x if i < 2 or i == 9 else -0.22 + i * 0.056,
        )
    chime(PEN + 23, 87, 0.48, 0.158, 0.22)
    chime(PEN + 25.7, 90, 0.63, 0.156, -0.24)
    chime(PEN + 28.4, 95, 0.74, 0.151, 0.06)


def item_sounds():
    # A quiet shimmer locates the pickup before the camera moves close.
    for frame, key in [
        (152, 78),
        (155, 85),
        (162, 90),
        (201, 78),
        (204, 85),
        (208, 90),
    ]:
        chime(frame, key, 0.41, 0.117 if frame > 200 else 0.071, -0.31)
    t = time(0.34)
    impact = noise(t, 1050, 7600) * np.exp(-22 * t) + 0.64 * noise(
        t, 175, 750
    ) * np.exp(-32 * t)
    play(pickup.HIT, impact * env(t, 0.001, 0.12), 0.171, -0.15)
    s.strike(pickup.HIT, 0.41)
    for i, k in enumerate([71, 78, 87, 90, 95, 99]):
        chime(pickup.HIT + 0.72 * i, k, 0.31, 0.169 - 0.011 * i, (-1) ** i * 0.4)
    # A tuned click for each item crossing the gold pointer, including the final detent.
    for i, frame in enumerate(pickup.ticks()):
        t = time(0.099)
        p = phase(
            hz([66, 71, 75, 78, 80, 83, 85, 87, 90, 92, 95][i])
            * (1.0 + 0.12 * np.exp(-78 * t))
        )
        y = sine(p) + 0.33 * sine(2 * p) + 0.48 * noise(t, 1100, 4300) * np.exp(-90 * t)
        play(frame, y * env(t, 0.001, 0.046) * np.exp(-31 * t), 0.211, 0.12 * (-1) ** i)
    # The spin stops, a chord resolves, and the original banana chime answers at the claw.
    for i, key in enumerate((59, 66, 71, 78, 87)):
        chime(pickup.LOCK + 0.41 * i, key, 0.51, 0.17, (i - 2) * 0.13)
    s.strike(pickup.LOCK, 0.326)
    for f, key in [(228, 47), (234, 54), (240, 51), (246, 54), (252, 58), (259, 47)]:
        banana.pluck(f, key, 0.31, 0.137, 0.14)


def main():
    EXPORT.mkdir(exist_ok=True, parents=True)
    s.score(original=False, boosts=False)
    s.fx = banana.extend(s.fx, 222, 381)
    s.music = banana.extend(s.music, 222, 381)
    banana.reveal()
    banana.bounce()
    banana.overtake()
    # Servo pickup as he hears the release, then a soft brake on the turning steps.
    s.sweep(266, 0.238, 329, 724, 0.102, -0.16, 0.47)
    s.motor(
        250,
        289,
        [(250, 178), (265, 207), (276, 233), (288, 84)],
        [(250, 0.044), (266, 0.063), (276, 0.055), (288, 0.02)],
        0.49,
    )
    s.sweep(385, 0.205, 280, 607, 0.069, 0.29, 0.26)

    # Make room for the reel and move all existing action cues together.
    def insert(bus):
        i = 222 * s.SR // s.FPS
        gap = np.zeros((EXTRA * s.SR // s.FPS, 2))
        return np.concatenate([bus[:i], gap, bus[i:]])

    s.fx = insert(s.fx)
    s.music = insert(s.music)
    s.footsteps(RACE, np.load(PLATES / "turn.npz")["contacts"], insert=EXTRA)
    s.fx = s.fx[:, ::-1].copy()
    item_sounds()
    master(s.fx + s.music, EXPORT / "Race.wav")
    silence = (LAST + 1 - len(RACE["frame"])) * s.SR // s.FPS
    s.fx = np.pad(s.fx, ((0, silence), (0, 0)))
    s.music = np.pad(s.music, ((0, silence), (0, 0)))
    book()
    master(s.fx, EXPORT / "Race-SFX.wav")
    master(s.fx + s.music, EXPORT / "Mix.wav")


if __name__ == "__main__":
    main()
