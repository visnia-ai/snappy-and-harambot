"""Transparent toss and filming kit for the banana cut."""

import argparse
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "out/tile-sprint/banana"


def toss(folder=OUT, first=259, reverse_to=None):
    dest = (reverse_to or folder) / "Banana-Toss.mov"
    for frame in range(first, first + 60):
        with Image.open(folder / "toss" / f"{frame:04d}.png") as im:
            assert im.mode == "RGBA" and im.size == (1080, 1080)
            x, y, r, b = im.getbbox()
            assert min(x, y, 1080 - r, 1080 - b) > 30
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "30",
            "-start_number",
            str(first),
            "-i",
            str(folder / "toss" / "%04d.png"),
            "-frames:v",
            "60",
            "-an",
            "-vf",
            ("hflip," if reverse_to else "")
            + "scale=out_color_matrix=bt709:out_range=tv,format=yuva444p10le",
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
            str(dest),
        ],
        check=True,
    )
    pixels = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(dest),
            "-vf",
            "alphaextract,format=gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    alpha = np.frombuffer(pixels, dtype=np.uint8).reshape((60, 1080, 1080))
    for k in (0, 266 - first, 276 - first, 289 - first, 297 - first, 302 - first, 59):
        with Image.open(folder / "toss" / f"{k + first:04d}.png") as src:
            ref = np.asarray(src.getchannel("A"), int)
        if reverse_to:
            ref = ref[:, ::-1]
        assert np.mean(np.abs(alpha[k] - ref)) < 1
        assert np.min(alpha[k]) == 0 and np.max(alpha[k]) == 255
    print("60 frames of ProRes 4444 with alpha", dest)


GUIDE = """BANANA RUN     /     SNAPPY vs HARAMBOT

The mock-up uses a straight two-metre run on black tiles with one white tape finish.
Keep the running path clear. Capture the claw, throw, landing and reaction as separate
inserts. The animated grip and release are staged and have not been tested on hardware.

Camera
Shoot vertical with both robots framed inside the middle square. Line up the front
edges of the robots about 60 cm apart from centre to centre. In the front view Snappy
is on the left. Keep two seconds of empty floor per setup. A few tile corners make
good tracking points. Capture one full pass and an overhead finish.

The trick
1. Keep the camera still for the claw close-up. Match an empty claw with a second
   shot of a whole banana supported at the same spot. Add the B chime on the cut.
2. Film the wide toss with a clear floor. Banana-Toss.mov is a 1080 x 1080 ProRes
   4444 layer with straight alpha, no background and no shadow. It includes the
   wind-up, release, flight, two small rebounds and a hold on the floor.
3. Put clip frame 0 on edit frame 259. Match the launch to Snappy's inner claw
   and the landing beside Harambot, to the inside of the lane. Align the actual
   endpoints with position, uniform scale and rotation. Mask the claw over the fruit
   before release. A small soft contact shadow helps ground the banana.
4. Cut to a separate floor-level shot of the fruit landing. Position the real banana
   with the stem closer to the camera. Shoot the reaction with Harambot stationary.
   Look down, tilt, pause, then look sharply towards the passing crab.
5. For the next wide shot, film Snappy passing the stationary Harambot in a separate
   take. Match the paused fruit position with the held final frame of the alpha clip.

Sound
Mix.wav includes the light rhythm track. Race-SFX.wav has the same timing without it.
Use either file at frame zero. Both are stereo 48 kHz PCM.

Timing at 30 fps, counting from frame 0
 72  Launch
152  Blue boost
207  Red boost
235  Banana appears
266  Release, toss clip frame 7
289  First contact, toss clip frame 30
297  First rebound lands
302  Second rebound lands
304  Harambot looks down
327  Snappy passes
354  Reaction close-up
362  Alarm and double take
380  Chase
459  Photo finish
480  Winner

Floor graphics
The start, pads and checks are optional. The artwork faces up in plan view.
Track the tile plane and corner-pin the graphics. Put a masked copy of the robots
and fruit above the art. The start canvas covers 112 x 48 cm. Both boost canvases
are 42 cm squares, with a still PNG and a looping ProRes 4444 option. Position the
pads where the robots actually step. The checker canvas covers 144 x 12.8 cm.
Align the leading row with the near edge of the finish tape.
"""


def package():
    (OUT / "Filming-notes.txt").write_text(GUIDE)
    with ZipFile(
        OUT / "Banana-Run-Filming-Kit.zip",
        "w",
        compression=ZIP_DEFLATED,
        compresslevel=5,
    ) as z:
        for name in [
            "Camera-guide.png",
            "Filming-notes.txt",
            "Banana-Toss.mov",
            "Mix.wav",
            "Race-SFX.wav",
        ]:
            z.write(OUT / name, name)
        for file in sorted((OUT.parent / "Floor-art").iterdir()):
            if file.suffix in (".png", ".mov"):
                z.write(file, "Floor-art/" + file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--toss-only", action="store_true")
    parser.add_argument("--package-only", action="store_true")
    args = parser.parse_args()
    if not args.package_only:
        toss()
    if not args.toss_only:
        package()
