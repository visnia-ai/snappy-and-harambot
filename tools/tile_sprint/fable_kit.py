"""Portable graphics and sound for The Monkey and the Crab."""

import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import board
import kit
import numpy as np
import pickup
from fable import EXPORT as ROOT
from fable import LAST, NAME, PLATES, cast_tag, page
from PIL import Image
from post import decal

GUIDE = """THE MONKEY & THE CRAB

Harambot races on the left. Snappy trails on the right, picks up the floating
box and wins a whole banana. Harambot only turns around once Snappy throws it.
The crab passes the distracted monkey and wins by just over half a tile.

Set
Use the black tiles and one strip of white tape two metres from the start.
Set the robot centres about 60 cm apart. Record vertically, keeping both robots
in the centre square. Capture two seconds of empty floor per setup. Give
Harambot a head start of about a quarter second. Keep both paths clear.
Shoot the fruit inserts separately.

Mystery box and item draw
All MOVs have straight alpha, in ProRes 4444 at 30 fps. Track the tile under the
box and anchor the glowing rings to that point. Mystery-Box.mov includes the
hover and breakup. It is an isolated front three-quarter view for your own
camera, with frame 72 on contact. Put that frame on Snappy reaching the box.
The simulated box centre is about 1.12 m ahead of the start in Snappy's lane.
Use the approach from the right, walking left. Keep the top third of the next
close-up clear. Put Roulette-X.mov or Roulette-Vertical.mov on edit frame 227.
The reel locks on a banana at clip frame 32. The prize flies towards Snappy's
inside claw. Match cut to the real fruit on edit frame 278.

Throw and reaction
Hold a side view with the tape beyond Harambot. Give the monkey about half a
metre of lead and let him face the finish until the banana leaves the claw.
His head turns first, then his feet. The banana lands behind him, between
the two lanes. The grip and throw are storyboard animation.

On a locked-off take, align Banana-Toss.mov with edit frame 292. Match the
release to Snappy's inside claw with position, rotation and uniform scale.
Mask the claw over the fruit until release. A soft contact shadow helps the
landing. Capture Harambot looking back at the real banana as a separate insert.

Staging the lead
Match the marked overhead view in Finish-reference.png.
Use the tape as your reference. After the throw Harambot turns and steps back
about 16 cm. Hold his torso roughly 50 cm short of the finish while Snappy passes.
Start the turn back towards the finish when Snappy's leading claw is about
20 cm from the stripe. Use their positions as your cues. The real gaits can vary.
Aim for 30–35 cm of clear floor between the near edge of the tape and Harambot's
nearest part as Snappy crosses it. That is just over half a 60 cm tile.
For a repeatable insert, shoot straight down with both robots in view. If the
live gap closes too quickly, hold Harambot a little longer on the next take.

Edit clock at 30 fps, counting from frame 0
  0  Introduce the monkey and crab
 72  Harambot starts
 78  Snappy starts
148  Box begins appearing
201  Cut to the approaching crab
220  Box opens on contact
227  Reel spins
259  Banana wins
267  Move the prize to the claw
278  Whole banana appears
292  Harambot leads and looks forward
309  Release, toss clip frame 17
310  Start turning back
332  Landing, toss clip frame 40
340  First rebound lands
345  Second rebound lands
347  Harambot steps back towards the fruit
370  Hold Harambot still and frame both lanes
383  Snappy pulls ahead
397  Reaction
405  Alarm and double take
423  Show the chase from the side
502  Overhead finish with a 33 cm lead
523  Keep Harambot visible behind Snappy
573  Turn the page
587  Full illustration
628  Strike out the word
637  Write the correction
689  Last frame

Audio and graphics
Mix.wav includes the book ending. Race.wav follows the clean filming cut.
Race-SFX.wav has the same timing as the longer mix and omits the backing track.
Start the chosen stereo 48 kHz file on frame 0. The kit includes the English
cast badges and the illustrated page in both aspect ratios.
The title and story are a playful adaptation of Jean de La Fontaine.
The start and finish PNGs face up in plan view. Match their corners to the
floor, using the gold lane for Harambot and the red one for Snappy.
"""


def alpha_movie(name, height, frames):
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-video_size",
        f"1080x{height}",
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
        str(ROOT / name),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for img in frames:
            assert img.size == (1080, height) and img.mode == "RGBA"
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(name)
    print("Rendered", name, flush=True)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    board.main(with_fable=True)
    kit.toss(PLATES, 249, ROOT)
    cam = np.array([*pickup.BOX, 59, 15, 0.695, 57, 9, 0])
    alpha_movie(
        "Mystery-Box.mov",
        1080,
        (
            pickup.box(n, cam).crop((0, 420, 1080, 1500))
            for n in range(148, pickup.REEL)
        ),
    )
    for wide, suffix, h in [(True, "X", 1080), (False, "Vertical", 1920)]:
        alpha_movie(
            f"Roulette-{suffix}.mov",
            h,
            (pickup.reel(n, wide) for n in range(pickup.REEL, pickup.REVEAL)),
        )
    (ROOT / "Filming-notes.txt").write_text(GUIDE)
    floor = ROOT / "Floor-art"
    floor.mkdir(exist_ok=True)
    decal(0, (-0.2, 0), (2240, 960), reverse=True).save(floor / "Start.png")
    decal(312, (2.048, 0), (2880, 256)).save(floor / "Finish.png")
    folder = ROOT / "Illustrations"
    folder.mkdir(exist_ok=True)
    for wide, size in [(True, "X"), (False, "Vertical")]:
        Image.fromarray(page(LAST, False, wide)).save(folder / f"Moral-EN-{size}.png")
    for snappy, name in [(True, "Snappy"), (False, "Harambot")]:
        Image.fromarray(cast_tag(snappy, False, False)).save(folder / f"{name}-EN.png")
    with ZipFile(
        ROOT / f"{NAME}-Filming-Kit.zip",
        "w",
        compression=ZIP_DEFLATED,
        compresslevel=5,
    ) as z:
        for name in (
            "Camera-guide.png",
            "Finish-reference.png",
            "Filming-notes.txt",
            "Banana-Toss.mov",
            "Mystery-Box.mov",
            "Roulette-X.mov",
            "Roulette-Vertical.mov",
            "Mix.wav",
            "Race-SFX.wav",
            "Race.wav",
        ):
            z.write(ROOT / name, name)
        for f in [
            floor / "Start.png",
            floor / "Finish.png",
            *sorted(folder.glob("*-EN*.png")),
        ]:
            z.write(f, f.parent.name + "/" + f.name)


if __name__ == "__main__":
    main()
