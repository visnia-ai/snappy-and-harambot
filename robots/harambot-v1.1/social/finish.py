"""Rebuild the 42.8 s cut from local film41 media on macOS.

Run simulation.py, portal.py and finish.py in that order. Use finish.py --roll
path/to/salute.mov to rebuild the opening and closing from the original take.
Otherwise the two trimmed clips in Encore are reused. The assembly, greeting,
nose camera and chair tracking are locked shots in Encore/*-video.mp4.
The workout uses the clean LiveChair/raw frames 0990 through 1109.
Inputs stay under out_social/film41. Set HARAMBOT_FILM to move that cache.
Requires FFmpeg, Pillow, NumPy, OpenCV, MuJoCo, clang++ and the CAD exports.
Use messenger.py on the vertical master to create the smaller file with cover art.
"""

import argparse
import json
import os
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

import action
import music
from project import CACHE, WORK
from titles import appear, aqua, cap, place, pop, smooth, vignette, wordmark


def formation(i, x):
    im = Image.open(WORK / f"frames/row{i:03}.jpg")
    im = im.resize((1080, 1080), Image.Resampling.LANCZOS) if x else im.crop((420, 0, 1500, 1920))
    im = ImageChops.multiply(im, vignette(*im.size))
    h = 155 if x else 286
    shade = np.interp(np.arange(h) / h, [0, 0.47, 1], [222, 196, 0]) * (1 - smooth((i - 98) / 18))
    im.paste((12, 20, 34), (0, 0, 1080, h), Image.fromarray(shade.astype("uint8")[:, None]).resize((1080, h)))
    if i < 99:
        n = 390 + min(i, 17) + max(0, i - 90)
        cap(im, "I learned to walk", n, 378, 416, round(im.height * 191 / 1920), 55 if x else 75)
        cap(im, "in simulation", n, 395, 416, round(im.height * 293 / 1920), 57 if x else 78, 850, aqua)
    return im


def crossing(n, x):
    t = n - 756
    if n <= 736:
        folder = WORK if n < 709 else CACHE / ("SteadyWalk" if n < 730 else "LivePortal")
        im = Image.open(folder / "frames" / (f"row{n - 510:03}.jpg" if n < 678 else f"portal{n}.jpg"))
        if x:
            u = smooth((n - 701) / 16)
            left = round(420 * u)
            yc = round(960 - 271 * u - 32 * smooth((n - 717) / 19))
            im = im.crop((left, yc - 960 + left, 1920 - left, yc + 960 - left)).resize(
                (1080, 1080), Image.Resampling.LANCZOS
            )
        else:
            im = im.crop((420, 0, 1500, 1920))
    else:
        f = 270 + 2 * (n - 709) if n <= 747 else 346 + round(t + 9 + 4 * (1 - np.exp(-(n - 747) / 4)))
        a = cv2.imread(str(CACHE / f"LivePortal/raw/{f:03}.jpg"))[:, :, ::-1]
        h = 1080 if x else 1920
        u = smooth((t + 5) / 15) * (1 - smooth((t - 13) / 12))
        follow = smooth((t + 10) / 34)
        k = max(0, t + 10)
        s = 0.75 * (1.008 + 0.00104 * k * k + 0.00022 * max(0, t - 20) ** 3 + 0.027 * max(0, t - 36) ** 2)
        track = np.loadtxt(CACHE / "LivePortal/nose.txt")
        track = track[track[:, 3] > 58]
        center = (
            np.array([720.0, 876 if x else 1266.0]) * (1 - follow)
            + np.array([np.interp(f, track[:, 0], track[:, j]) for j in [1, 2]]) * follow
        )
        shift = np.clip(
            np.array([540.0, h * (0.5 + 0.057 * u)]) - center * s, [1080 - 1440 * s, h - 2560 * s], 0
        )
        mat = np.array([[s, 0, shift[0]], [0, s, shift[1]]], "f")
        im = cv2.warpAffine(a, mat, (1080, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        im = Image.fromarray(cv2.convertScaleAbs(im, alpha=1.078, beta=1))
    im = ImageChops.multiply(im, vignette(*im.size))
    height = round(im.height * 0.32)
    shade = (
        np.interp(np.arange(height) / height, [0, 0.44, 1], [117, 90, 0])
        * smooth((n - 649) / 29)
        * (1 - smooth((t + 4) / 26))
    )
    im.paste(
        (12, 17, 30),
        (0, 0, 1080, height),
        Image.fromarray(shade.astype("uint8")[:, None]).resize((1080, height)),
    )
    u = smooth((n - 712) / 28)
    if t < 0:
        cap(
            im,
            "Then I got a",
            n,
            681,
            756,
            round((126 if x else 224) - (37 if x else 64) * u),
            62 if x else 84,
        )
        if n >= 697:
            place(
                im,
                wordmark("real" if n < 704 else "real body.", 133, 709),
                round((219 if x else 390) - (42 if x else 89) * u),
                pop((n - 696) / 5) * (0.68 if x else 1),
                appear(n, 697, 773) * smooth(-t / 5),
                0,
                4,
            )
    return im


def encode(fmt, loop, audio):
    x = fmt == "X"
    h = 1080 if x else 1920
    source = CACHE / "Encore" / f"{fmt}-video.mp4"
    dest = WORK / f"Harambot-Monkey-Business-{fmt}.mp4"

    def section(name, start, end, draw=None, preset="fast"):
        file = WORK / f"{fmt}-{name}.mp4"
        if draw is None:
            music.run("-ss", start / 30, "-i", source, "-an", "-frames:v", end - start, "-c:v", "copy", file)
        else:
            with sp.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"1080x{h}",
                    "-r",
                    "30",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    preset,
                    "-threads",
                    "6",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "13",
                    file,
                ],
                stdin=sp.PIPE,
            ) as writer:
                for i in range(end - start):
                    writer.stdin.write(draw(i, x).tobytes())
                writer.stdin.close()
                if writer.wait():
                    raise RuntimeError(file)
        return file, end - start

    # The first keyframe after the portal differs by one frame between crops.
    stop = 584 if x else 583
    parts = [
        (loop / f"{fmt}-start.mp4", 84),
        section("intro", 84, 336),
        section("walk", 336, stop, lambda i, x: formation(i, x) if i <= 135 else crossing(i + 510, x)),
        section("showcase", stop, 1014),
        section("training", 1014, 1134, action.training, "veryfast"),
        section("monkey", 1134, 1218, action.picture, "veryfast"),
        (loop / f"{fmt}-end.mp4", 66),
    ]
    lst = WORK / f"{fmt}.txt"
    lst.write_text(
        "".join(f"file '{os.path.relpath(file, WORK)}'\nduration {n / 30:.9f}\n" for file, n in parts)
    )
    music.run(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        lst,
        "-i",
        audio,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        dest,
    )
    streams = json.loads(sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", dest]))[
        "streams"
    ]
    assert int(streams[0]["nb_frames"]) == 1284 and all(float(s["duration"]) == 42.8 for s in streams)
    music.run("-xerror", "-i", dest, "-f", "null", "-")
    print(dest, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--roll", type=Path)
    args = cli.parse_args()
    if args.roll:
        action.render(args.roll)
    loop = WORK if args.roll else CACHE / "Encore"
    audio = music.make(("Monkey-Business", 3))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda fmt: encode(fmt, loop, audio), ["Vertical", "X"]))
