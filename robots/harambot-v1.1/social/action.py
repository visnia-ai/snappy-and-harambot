"""Reframe the real salute, roll, training and monkey walk shots."""

import math
import subprocess as sp
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageChops

import titles as labels
from project import CACHE, WORK
from titles import appear, balloon, place, pop, smooth, vignette

cv2.setNumThreads(3)
# Trim the two holds before the roll. Play the arm lift, release and entire roll at 1x.
src = (
    list(range(68, 83))
    + np.rint(np.linspace(83, 106, 14)).astype(int).tolist()
    + list(range(107, 127))
    + np.rint(np.linspace(127, 144, 17)).astype(int).tolist()
    + list(range(145, 229))
)
assert len(src) == 150 and src[66] == 145 and np.all(np.diff(src[66:]) == 1)


def track(t, nodes, k):
    xp = np.arange(-3 * k, 3 * k + 1)
    return np.average(np.interp(t + xp, *zip(*nodes)), weights=np.exp(-0.5 * (xp / k) ** 2))


def compose(frame, t, x):
    # Frame the salute in the viewfinder, then follow his center through the roll and stand.
    scale = frame.shape[1] / 270
    h = 1080 if x else 1920
    f = src[t]
    z = track(
        f,
        [
            (70, 1),
            (146, 1),
            (154, 1.016),
            (173, 1.071),
            (184, 1.18),
            (194, 1.33),
            (203, 1.40),
            (214, 1.43),
            (229, 1.55),
        ],
        3.8,
    )
    if x:
        z = 1 + (z - 1) * 0.65
    cx = track(
        f,
        [
            (70, 135),
            (150, 135),
            (164, 152),
            (174, 151),
            (181, 147),
            (190, 120),
            (196, 93),
            (202, 87),
            (205, 94),
            (209, 112),
            (215, 124),
            (221, 135),
            (230, 136),
        ],
        2.8,
    )
    if x:
        cy = track(
            f,
            [
                (70, 163),
                (109, 163),
                (125, 181),
                (140, 215),
                (146, 248),
                (151, 261),
                (161, 286),
                (174, 288),
                (179, 246),
                (185, 237),
                (190, 254),
                (196, 246),
                (202, 256),
                (211, 269),
                (221, 274),
                (230, 281),
            ],
            2.7,
        )
    else:
        cy = track(
            f,
            [
                (70, 240),
                (150, 240),
                (164, 280),
                (174, 285),
                (181, 246),
                (190, 254),
                (196, 248),
                (202, 257),
                (212, 267),
                (224, 270),
                (230, 271),
            ],
            3.6,
        )
    w = 270 / z
    hh = w * h / 1080
    cx = np.clip(cx, w / 2, 270 - w / 2)
    cy = np.clip(cy, hh / 2, 480 - hh / 2)
    s = 1080 / (w * scale)
    mat = np.array([[s, 0, 540 - cx * scale * s], [0, s, h * 0.5 - cy * scale * s]], "f")
    a = cv2.warpAffine(frame, mat, (1080, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # Subtle contrast with gentle highlight rolloff. Retain the yellow shell and blue mat.
    lut = np.interp(np.arange(256), [0, 16, 45, 95, 160, 218, 255], [3, 15, 46, 101, 169, 225, 254]).astype(
        "uint8"
    )
    im = Image.fromarray(cv2.LUT(a, lut))
    im = ImageChops.multiply(im, vignette(*im.size))
    if 2 <= t < 56:
        times = [2, 8, 15]
        n = sum(t >= j for j in times)
        msg = ["See", "See you", "See you later!"][n - 1]
        age = t - times[n - 1] + 1
        size = pop((t - 1) / 5) * (1 + 0.047 * np.sin(np.pi * min(1, age / 4)))
        place(
            im,
            balloon(msg, x),
            172 if x else 302,
            size * (1.09 if x else 1.15),
            appear(t, 2, 56),
            0,
            3.8 * np.sin((t - 2) * 0.06),
        )
    return im


def render(source):
    fmt = ["Vertical", "X"]

    def writer(f, j):
        return sp.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-s",
                "1080x1080" if f == "X" else "1080x1920",
                "-pix_fmt",
                "rgb24",
                "-r",
                "30",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "6",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "13",
                WORK / f"{f}-{j}.mp4",
            ],
            stdin=sp.PIPE,
        )

    sel = "+".join(f"eq(n,{i})" for i in src)
    pipe = sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            source,
            "-an",
            "-vf",
            f"select='{sel}',scale=2160:3840:in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=sp.PIPE,
    )
    for j, ts in [("end", range(66)), ("start", range(66, 150))]:
        procs = [writer(f, j) for f in fmt]
        for t in ts:
            data = pipe.stdout.read(2160 * 3840 * 3)
            frame = np.frombuffer(data, np.uint8).reshape(3840, 2160, 3)
            for x, p in enumerate(procs):
                p.stdin.write(compose(frame, t, x).tobytes())
        for p in procs:
            p.stdin.close()
            assert p.wait() == 0
    assert pipe.wait() == 0


def gaussian(a, s):
    return cv2.GaussianBlur(a, (1, 0), s, borderType=cv2.BORDER_REPLICATE)


def read(n):
    return cv2.imread(str(CACHE / f"NaturalWalk/monkey/{n:03}.jpg"))[:, :, ::-1].copy()


def wall(n):
    rgb = cv2.imread(str(CACHE / f"NaturalWalk/monkey/{n:03}.jpg"), cv2.IMREAD_REDUCED_COLOR_8)
    return np.median(rgb[25:70, 11:63, ::-1], axis=(0, 1))


@lru_cache(None)
def colors():
    return gaussian(np.array([wall(n) for n in range(84)], dtype="f"), 2.1)


def training(t, x):
    """Rebuild the four-second workout from the uncaptioned phone frames."""
    frame = cv2.imread(str(CACHE / f"LiveChair/raw/{990 + t:04}.jpg"))
    h = 1080 if x else 1920
    z = 1.0 if x else 1.23 - 0.15 * smooth(t / 50) + 0.04 * smooth((t - 90) / 30)
    if x:
        cy = 259 + 14 * smooth((t - 26) / 25) + 19 * smooth((t - 58) / 31)
    else:
        cy = 265 + 29 * smooth((t - 42) / 35)
    cy = np.clip(cy, h / 6 / z, 640 - h / 6 / z)
    cx = min(180 + 14 * smooth((t - 45) / 40), 360 - 180 / z)
    mat = np.array([[0.75 * z, 0, 540 - 3 * z * cx], [0, 0.75 * z, h * 0.5 - 3 * z * cy]], "f")
    rgb = cv2.warpAffine(frame[:, :, ::-1], mat, (1080, h), flags=cv2.INTER_CUBIC)
    grade = np.array([[1.014, 0.003, 0, -3], [0, 1.009, 0.008, -1], [0, 0.004, 1.016, 2]], "f")
    im = Image.fromarray(cv2.transform(rgb, grade))
    labels.training_caption(im, t, x)
    return ImageChops.multiply(im, vignette(*im.size))


def picture(t, x):
    im = read(t)
    h = 1080 if x else 1920
    # Sample the original crop path at source time, leaving title timing on the edit clock.
    k = (4.727 + (t + 0.5) / 30 - 2.43) * 16.48 - 0.5
    z = 1 if x else 1.24 - 0.22 * smooth((k - 11) / 30) + 0.045 * smooth((k - 60) / 20)
    cx = np.clip(197 - 32 * smooth((k - 18) / 20) + 18 * smooth((k - 55) / 15), 180 / z, 360 - 180 / z)
    cy = (
        (
            319
            + 39 * smooth((k - 45) / 7)
            - 13 * smooth((k - 53) / 7)
            - 57 * smooth((k - 60) / 10)
            - 26 * smooth((k - 71) / 11)
        )
        if x
        else 306 + 32 * smooth((k - 17) / 35) - 68 * smooth((k - 58) / 25)
    )
    cy = np.clip(cy, h / 6 / z, 640 - h / 6 / z)
    # Hold the wall neutral during the original phone's blue auto-white-balance shift.
    rgb = colors()[t]
    neutral = rgb.mean() * 0.72 + 194 * 0.28
    gain = neutral * np.array([1.019, 1.0, 0.98]) / rgb
    lut = np.uint8(np.clip((np.arange(256)[:, None] * gain[None, :] - 2) * 1.018, 0, 255)).reshape(256, 1, 3)
    M = np.array([[z * 0.75, 0, 540 - cx * z * 3], [0, z * 0.75, h * 0.5 - cy * z * 3]], "f")
    a = cv2.warpAffine(im, M, (1080, h), flags=cv2.INTER_CUBIC)
    a = cv2.LUT(a, lut)
    img = ImageChops.multiply(Image.fromarray(a), vignette(1080, h))
    if 15 <= t < 84:
        if x:
            age = t - 15
            u = pop((age + 1) / 6)
            v = smooth((age + 1) / 4) * smooth((84 - t) / 5)
            y = 89
            theta = 3 + 0.65 * math.sin(age * 0.17)
            place(img, labels.sign("Monkey walk", True), y, (0.67 + 0.33 * u) * 0.79, v, -25, theta)
            if age >= 4:
                p = pop((age - 3) / 7)
                place(
                    img,
                    labels.fruit(),
                    y + 70,
                    192 / labels.fruit().width * (0.63 + 0.37 * p),
                    v * smooth((age - 3) / 4),
                    -19,
                    theta + 3 + 13 * (p - 1),
                )
        else:
            labels.badge(img, "Monkey walk", x, t - 15, 84 - t, 316 - 66 * smooth((k - 55) / 25), 0, 4)
    return img
