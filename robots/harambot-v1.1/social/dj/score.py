"""Synthesize the 120 BPM house mix and measure each channel for the screen animation."""

import numpy as np
from assets import read_loop
from scipy import signal
from scipy.io import wavfile as wav
from scipy.signal import butter, sosfilt

sr = 48000
L = 483 * 800
beat = 24000
T = np.arange(L) / sr
B = T * 2
seed = np.random.default_rng(42)


def filt(y, hz, order=2, mode="low"):
    return sosfilt(butter(order, hz, btype=mode, fs=sr, output="sos"), y, axis=0)


def hp(y, hz, n=2):
    return filt(y, hz, n, "high")


def peak(y, amp=1):
    return y / max(np.abs(y).max(), 1.0e-7) * amp


def ramp(b, x):
    return np.clip((x - b[0]) / (b[1] - b[0]), 0, 1)


def dry():
    return np.zeros((L, 2))


def put(st, b, y, pan=0):
    s = round(b * beat)
    if y.ndim == 1:
        y = y[:, None]
    length = min(len(y), len(st) - s)
    if length <= 0:
        return
    st[s : s + length] += y[:length] * np.sqrt([1.0 - pan, 1 + pan])


def fx(y, delay, hi, lo, amt=0.36, tau=0.45, tail=0.0):
    z = dry()
    v = filt(hp(y, lo), hi)
    for j in range(1, 7):
        put(z, delay * j, v[:, :: (-1) ** j] * amt * tau ** (j - 1), 0.7 * (-1) ** j)
    if tail:
        N = int(sr * tail * 2)
        a = np.arange(N) / sr
        h = (
            filt(seed.normal(size=(N, 2)), 6600)
            * np.exp(-5 * a / tail)[:, None]
            * ramp([0.008, 0.026], a)[:, None]
        )
        h /= np.sqrt((h[:, 0] ** 2).sum())
        z += signal.fftconvolve(v, h, axes=0)[:L] * 0.26
    return z


def loop(nm):
    return np.tile(signal.resample(read_loop(nm), beat * 8, axis=0), (3, 1))[:L]


def hz(n):
    return 440 * 2 ** ((n - 69) / 12)


pi = np.pi
S = np.zeros((12, L, 2))
kit = loop("Deep Shuffle Beat")
# split kick and percussion from the kit. First kick under the bassline
drykick = kit[: beat // 2]
for j in range(16):
    if j in [7, 8, 15]:
        continue
    t = np.arange(17280) / sr
    low = (
        np.sin(2 * pi * (45.8 * t + 1.50 * (1 - np.exp(-58 * t))) + 0.35)
        * np.exp(-9 * t)
        * ramp([0.36, 0.27], t)
    )
    y = peak(drykick) * ramp([0.25, 0.182], t[: len(drykick)])[:, None]
    put(S[0], j, y * 0.94)
    put(S[0], j, low * 0.21)
for j in [7.0, 7.375, 7.75, 8.0, 8.5, 8.75, 8.875, 15.0, 15.75]:
    if j != 15.75:
        put(
            S[0],
            j,
            peak(drykick[:5600], 0.30 if j in [7.375, 8.5, 8.75, 8.875] else 0.69)
            * ramp([0.11, 0.064], np.arange(5600) / sr)[:, None],
        )
drumEnv = np.interp(B, [0, 6.94, 7.1, 8.95, 9.01, 15.46, 15.66], [0.82, 1, 0.46, 0.54, 1.0, 1, 0.05])
S[1] = peak(hp(kit, 390), 0.32) * (drumEnv * (0.42 + 0.58 * ramp([0.03, 0.16], B % 1)))[:, None]
S[2] = peak(hp(loop("Hat Clap Shuffle Topper"), 390), 0.36) * drumEnv[:, None]
hat = hp(loop("Boogie Right Hi-Hat Topper"), 7400)
S[3] = (
    peak(hat, 0.135)
    * np.interp(B, [0, 3.8, 4, 7, 8, 9, 13, 15, 16], [0.52, 0.62, 0.92, 0.79, 0.06, 0.15, 1, 1, 0.23])[
        :, None
    ]
)
# roll fills
for j, b in enumerate(
    [6.75, 7.0, 7.25, 7.5, 7.625, 7.75, 7.875, 8.0, 8.25, 8.5, 8.625, 8.75, 8.875, 14.75, 15, 15.25, 15.5]
):
    t = np.arange(9300) / sr
    c = np.exp(-t * 27) * np.sin(2 * pi * (t * (178 + 4 * j) + 1.4 * (1 - np.exp(-69 * t))))
    sn = hp(filt(seed.normal(size=len(t)), 5200), 580) * np.exp(-t * 25)
    put(
        S[3],
        b,
        peak(c * 0.68 + sn, (0.13 + 0.22 * min(1, j / 11)) if b < 10 else 0.28),
        0.25 * np.sin(j * 1.6),
    )


# plucked, saturated FM bass
def bass(n, d, octv=0):
    t = np.arange(round(sr * (d * 0.5 + 0.09))) / sr
    ph = 2 * pi * hz(n) * (t + 0.00077 * (1 - np.exp(-t * 86)))
    env = (0.74 + 0.26 * np.exp(-t * 15)) * ramp([0, 0.003], t) * np.exp(-np.maximum(t - d * 0.5, 0) * 45)
    y = (
        np.sin(ph + 0.48 * np.sin(2 * ph) * np.exp(-t * 14))
        + 0.50 * np.sin(2 * ph + 0.53)
        + 0.22 * np.sin(3 * ph) * np.exp(-t * 12)
        + 0.072 * np.sin(7 * ph) * np.exp(-t * 16)
    )
    return filt(np.tanh(y * 1.32) * env, 1450) * 0.59


# Fm9 - Dbmaj9 - Abmaj7 - Eb6, bass syncopations
roots = [29, 25, 32, 27]
for bar, n in enumerate(roots):
    for x, step, d in [
        (0, 0, 0.60),
        (0.73, 0, 0.21),
        (1.5, 12, 0.24),
        (1.8, 0, 0.38),
        (2.49, 0, 0.38),
        (3.25, 7, 0.16),
        (3.51, 12, 0.20),
        (3.78, 10, 0.18),
    ]:
        b = 4 * bar + x
        if 6.9 <= b < 9.0 or b > 15.5:
            continue
        if b == 8:
            continue
        put(S[4], b, bass(n + step, d))
put(S[4], 9, bass(32, 0.42))
# sampled-style chord stabs with stereo drift
chords = [[56, 60, 63, 67], [56, 60, 65, 68], [55, 60, 63, 70], [55, 58, 60, 65]]


def stab(ns, d, note=0.0):
    t = np.arange(round(sr * (d / 2 + 0.24))) / sr
    env = (0.68 + 0.32 * np.exp(-11 * t)) * ramp([0, 0.004], t) * np.exp(-np.maximum(0, t - d / 2) * 19)
    a = np.zeros((len(t), 2))
    for j, n in enumerate(ns):
        for k, det in enumerate([-0.058, 0.029, 0.085]):
            ph = hz(n + det) * (t + 0.00039 * (1 - np.exp(-t * 50))) + seed.uniform()
            v = (ph % 1 - 0.5) + 0.22 * np.cos(2 * pi * ph)
            pan = 0.7 * np.sin(k * 2 + j * 4.3)
            a += v[:, None] * np.sqrt([1 - pan, 1 + pan])
    a = filt(a, 1060) + np.exp(-t * 11)[:, None] * filt(a, 4800) * 0.7
    return peak(hp(np.tanh(a * 0.59) * env[:, None], 225), 0.38)


for j, c in enumerate(chords):
    for k, (x, d, vol) in enumerate(
        [
            (0, 0.64, 0.97),
            (0.76, 0.19, 0.72),
            (1.51, 0.27, 0.87),
            (2, 0.63, 0.94),
            (2.78, 0.11, 0.73),
            (3.48, 0.29, 1),
        ]
    ):
        b = 4 * j + x
        if 6.54 < b < 9 or b > 15.55:
            continue
        put(S[5], b, stab(c, d) * vol, 0.12 * (-1) ** k)
put(S[5], 9, stab(chords[2], 0.4))


# syncopated brass-like mono hook
def lead(n, d, port=0):
    t = np.arange(round(sr * (d / 2 + 0.25))) / sr
    y = []
    for det in [-0.052, 0.049]:
        ph = hz(n + det) * (
            t
            + 0.00051 * (1 - np.exp(-t * 75))
            + port * 0.003 * (1 - np.exp(-t * 24))
            + 0.00036 * np.sin(2 * pi * 5.95 * t) * ramp([0.06, 0.21], t)
        )
        s = (ph % 1 - 0.5) + 0.22 * np.sin(2 * pi * ph - 0.4) + 0.48 * np.sign(np.sin(2 * pi * ph + 0.42))
        u = filt(s, 1745) + filt(s, 5600) * 0.48 * np.exp(-t * 12) + 0.25 * np.sin(pi * ph)
        y.append(u)
    a = np.stack(y, axis=1)
    env = ramp([0, 0.006], t) * np.exp(-2.5 * t) * np.exp(-np.maximum(0, t - d * 0.5) * 22)
    return peak(hp(np.tanh(a * 1.7), 280) * env[:, None], 0.218)


for j, (x, n, d) in enumerate(
    [
        (0.5, 72, 0.25),
        (0.78, 75, 0.22),
        (1.27, 77, 0.53),
        (2.46, 75, 0.19),
        (2.77, 72, 0.21),
        (3.5, 68, 0.44),
        (4.5, 72, 0.26),
        (4.78, 75, 0.2),
        (5.27, 77, 0.51),
        (6.25, 80, 0.23),
        (6.75, 77, 0.1),
        (7.5, 75, 0.1),
        (7.75, 75, 0.12),
        (9.05, 80, 0.31),
        (9.53, 79, 0.24),
        (9.8, 75, 0.18),
        (10.28, 72, 0.56),
        (11.23, 70, 0.2),
        (11.53, 72, 0.28),
        (12.47, 75, 0.18),
        (12.78, 70, 0.19),
        (13.26, 72, 0.41),
        (14, 70, 0.21),
        (14.5, 68, 0.22),
        (14.77, 67, 0.16),
        (15.26, 65, 0.4),
    ]
):
    put(S[6], x, lead(n, d, -0.85 if d > 0.35 else 0) * (0.9 if x < 4 else 1.0), 0.1 * (-1) ** j)
# shiny echoed pluck arpeggio
for j in range(64):
    b = j * 0.25 + 0.02 * (j % 2)
    if j % 4 == 0 or b > 15.57:
        continue
    t = np.arange(15000) / sr
    p = t * 2 * pi * hz(chords[int(b // 4)][(j * 3 + j // 8) % 4] + 12)
    y = np.sin(p + 0.9 * np.sin(2 * p) * np.exp(-t * 18)) * np.exp(-t * 22) * ramp([0, 0.001], t)
    put(S[7], b, y * (0.044 if j < 28 else 0.078), 0.6 * np.cos(2.4 * j))
# sweeps and crowd-like reverbed wash
for j, b in enumerate([0, 4, 9, 12, 15]):
    t = np.arange(72000) / sr
    n = seed.normal(size=(len(t), 2))
    c = hp(filt(n, 9700), 4800) * np.exp(-t[:, None] * 3.6)
    put(S[8], b, peak(c, 0.18 if j == 2 else 0.11))
t = np.arange(2 * sr) / sr
sw = hp(filt(seed.normal(size=(len(t), 2)), 9200), 1600) * np.exp(2.6 * (t[:, None] - 2))
put(S[8], 5, peak(sw, 0.24))
put(S[8], 6.97, peak(sw, 0.23))
t = np.arange(int(1.05 * sr)) / sr
ph = 2 * pi * 191 * t * 1.29**t
v = (
    (np.sin(ph + 0.9 * np.sin(2 * ph)) + 0.62 * np.sin(ph * 1.013) + 0.4 * np.sin(ph * 0.5))
    * ramp([0, 0.87], t)
    * ramp([1, 0.96], t)
)
put(S[8], 6.95, v * 0.080)
# breakdown, filter motion, time effects
pulse = 1.0 - 0.86 * np.exp(-10 * (B % 1))
for k in range(4, 9):
    S[k] *= pulse[:, None]
S[9] = (
    fx(S[6], 0.75, 4550, 400, 0.35, 0.47, 0.77)
    + fx(S[5], 0.5, 6200, 500, 0.07, 0.49, 0.82)
    + fx(S[8], 0.50, 4100, 370, 0.26, 0.38, 1.35)
)
S[10] = fx(S[2], 0.375, 9000, 800, 0.15, 0.25, 0.5) + fx(S[7], 0.75, 6000, 950, 0.65, 0.6, 0.98)
S[9:11] *= pulse[None, :, None] * 0.79
mix = S.sum(axis=0)
mix = hp(mix, 31)
filtered = filt(mix, 1570)
fade = np.interp(
    B, [0, 0.6, 1.2, 6.6, 7.0, 7.7, 8.45, 8.9, 9, 16], [0.38, 0.22, 0, 0, 0.4, 0.6, 0.4, 0.0, 0, 0]
)
mix = filtered * fade[:, None] + mix * (1.0 - fade[:, None])
out = peak(np.tanh(mix * 1.34), 0.746)
out *= np.interp(B, [0, 0.007, 15.57, 15.91, 16.065, 16.1], [0.0, 1, 1, 0.67, 0, 0])[:, None]
S[11] = out
wav.write("club.wav", sr, np.int16(out * 32767.0))
# Pre-fader meter envelope with peak hold
p = (S.reshape(12, 483, 800, 2) ** 2).mean(axis=2) ** 0.5
level = np.clip(
    (20 * np.log10(1.0e-5 + p / np.quantile(p, 0.993, axis=(1, 2), keepdims=True)) + 35) / 40, 0.01, 1
)
for i in range(1, 483):
    level[:, i] = np.maximum(level[:, i], level[:, i - 1] - 0.057)
np.save("levels", level)
np.save("audioslice", np.float32(S[:, ::15].mean(axis=-1)))
