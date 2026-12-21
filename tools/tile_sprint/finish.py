"""Encode two graphics mixes and matching clean plates from the same camera pass."""

import argparse
import subprocess
import time
from contextlib import ExitStack, contextmanager

from effects import HEIGHT, OUT, RACE, W, paint_race, prepare
from graphics import composite, speedfx


@contextmanager
def encode(version, height, folder=OUT, cut=RACE, name=None, soundtrack="Mix.wav"):
    name = name or ("Snappy-vs-Harambot" if folder == OUT else "Banana-Run")
    target = folder / f"{name}-{version}.mp4"
    temp = target.with_suffix(".partial.mp4")
    fps = int(cut["fps"])
    keyframes = ",".join(f"{n / fps:.6f}" for n in cut["cuts"])
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-video_size",
        f"{W}x{height}",
        "-framerate",
        str(fps),
        "-pixel_format",
        "rgb24",
        "-i",
        "-",
        "-i",
        str(folder / soundtrack),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "15",
        "-threads",
        "3",
        "-force_key_frames",
        keyframes,
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-movflags",
        "+faststart",
        "-metadata",
        f"title=Snappy vs Harambot | {name.replace('-', ' ')} ({version})",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as worker:
        try:
            yield worker.stdin
        finally:
            worker.stdin.close()
        if worker.wait():
            raise RuntimeError(f"Encoding {version} failed")
    temp.replace(target)
    print(target.name, flush=True)


def ready(n, folder=OUT):
    path = folder / "frames" / f"{n:04d}.png"
    if not path.exists() or path.stat().st_size < 12:
        return False
    with path.open("rb") as png:
        png.seek(-8, 2)
        return png.read(4) == b"IEND"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--banana", action="store_true", help="Cut in the banana distraction and chase"
    )
    parser.add_argument(
        "--follow", action="store_true", help="Wait for an in-progress Blender sequence"
    )
    args = parser.parse_args()
    folder, cut, hud = OUT, RACE, composite
    if args.banana:
        import gag

        folder, cut, hud = gag.OUT, gag.RACE, gag.hud
    then = time.monotonic()
    with ExitStack() as stack:
        tall = stack.enter_context(encode("Vertical", HEIGHT, folder, cut))
        square = stack.enter_context(encode("X", W, folder, cut))
        clean_tall = stack.enter_context(encode("Clean-Vertical", HEIGHT, folder, cut))
        clean_square = stack.enter_context(encode("Clean-X", W, folder, cut))
        for n in cut["frame"]:
            src = OUT if not args.banana or n < gag.FIRST else folder
            deadline = time.monotonic() + 120
            while not ready(n, src):
                if not args.follow or time.monotonic() >= deadline:
                    raise RuntimeError(f"Frame {n} missing or incomplete")
                time.sleep(0.65)
            im, mask = prepare(n, root=src)
            clean_tall.write(im.tobytes())
            clean_square.write(im[420:1500].tobytes())
            if args.banana and gag.FIRST <= n < gag.BACK:
                im = gag.overlay(n, im, mask)
            else:
                clock = n - gag.OFFSET if args.banana and n >= gag.BACK else n
                im = paint_race(clock, im, mask)
                speedfx(clock, im)
            tall.write(hud(im, n, False).tobytes())
            square.write(hud(im, n, True).tobytes())
            if n % 15 == 0 or n == len(cut["frame"]) - 1:
                print(f"Frame {n} in {time.monotonic() - then:.1f}s", flush=True)


if __name__ == "__main__":
    main()
