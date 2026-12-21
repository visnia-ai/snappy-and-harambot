"""Transparent free-standing artwork for corner pinning to real tiles."""

import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import cv2 as cv
import numpy as np
from effects import OUT, floor_art
from PIL import Image

ART = OUT / "Floor-art"


def decal(n, origin, size, reverse=False):
    # Point the direction of travel up in each graphic. The origin is its centre on the floor.
    w, h = size
    canvas = np.zeros((h * 2, w * 2, 4), np.uint8)
    for points, col in floor_art(n, reverse=reverse):
        xy = (np.asarray(points) - origin)[:, ::-1]
        pixels = np.rint([w, h] - xy * 4000).astype(np.int32)
        # Exclude stray pieces of the lane ticks outside this particular decal.
        if (pixels >= 0).all() and (pixels < [2 * w, 2 * h]).all():
            cv.fillConvexPoly(canvas, pixels, col)
    return Image.fromarray(canvas).resize((w, h), Image.Resampling.LANCZOS)


def pad(name, trigger, centre):
    frames = [decal(n, centre, (840, 840)) for n in range(trigger - 9, trigger - 4)]
    frames[0].save(ART / f"{name}.png")
    # The chevrons repeat every five frames. Preserve unassociated alpha for the editor.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-video_size",
        "840x840",
        "-pixel_format",
        "rgba",
        "-framerate",
        "30",
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuva444p10le",
        "-c:v",
        "prores_ks",
        "-profile:v",
        "4444",
        "-alpha_bits",
        "16",
        "-vendor",
        "apl0",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-threads",
        "4",
        str(ART / f"{name}.mov"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(60):
            proc.stdin.write(frames[i % len(frames)].tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ProRes encode failed")


def main():
    ART.mkdir(exist_ok=True)
    decal(0, (-0.2, 0), (2240, 960)).save(ART / "Start.png")
    decal(312, (2.048, 0), (2880, 256)).save(ART / "Finish.png")
    pad("Harambot-Boost", 152, (0.438, 0.30))
    pad("Snappy-Boost", 207, (0.906, -0.34))
    notes = """SNAPPY vs HARAMBOT     /     FLOOR ART
All artwork looks down from above with travel towards the top.
The PNGs have transparency. Each boost also has a 2 second loop
in ProRes 4444 with straight alpha at 30 fps.

1   Track one patch of floor using four tile corners. Keep those
    corners visible in a second or two of empty footage per setup.
2   Pin the graphic to the floor plane and rotate it so the arrows
    point towards the finish. Put a masked copy of the robots above it.
3   Place each pad where the feet actually land. In this storyboard
    the centres are 44 cm (Harambot) and 91 cm (Snappy) from the start.
    Each pad canvas is 42 x 42 cm. The artwork is a little smaller.
4   The start canvas covers 112 x 48 cm. Align the solid lines with
    the front of the robots. The finish canvas covers 144 x 12.8 cm.
    Match the leading checker edge to the near edge of the white tape.

At 30 fps the first frame is 0. Launch on 72, blue boost on 152,
orange boost on 207, shutter on 327 and winner cut on 348.
These are edit cues. Adapt them to the real takes.
"""
    (ART / "Read me.txt").write_text(notes)
    with ZipFile(
        OUT / "Floor-art.zip", "w", compression=ZIP_DEFLATED, compresslevel=5
    ) as z:
        for f in sorted(ART.iterdir()):
            if f.suffix in {".png", ".mov", ".txt"}:
                z.write(f, f.name)


if __name__ == "__main__":
    main()
