"""Assets and editorial timings for filming Banana Fable in the real tiled room."""

from zipfile import ZIP_DEFLATED, ZipFile

import board
import kit
from fable import BASE, LANGS, LAST, ROOT, cast_tag, page
from PIL import Image

GUIDE = """BANANA FABLE    /    SNAPPY vs HARAMBOT

Cast Snappy as the tortoise and Harambot as the hare. Harambot races ahead and
turns around to investigate the banana. Only then does Snappy slip past him.

Set
Use the black tiles and one strip of white tape two metres from the start.
Set the robot centres about 60 cm apart. Record vertically, keeping both robots
in the centre square. Capture two seconds of empty floor for each angle.
Keep the path clear and shoot the fruit and close-ups separately.

The toss
Keep Snappy on the left of the frame and Harambot ahead on the right, with
the tape visible beyond him. Use a side view from Snappy's side of the run.
Let Harambot lead by about half a metre. He should face forward until release.
Then the head goes first and his feet follow, turning back towards Snappy.
The banana comes to rest behind Harambot and between the two lanes.

The simulation uses a walking-policy turn with an animated gaze. The grip and
throw are storyboard poses. Use a match cut to put a whole banana in the claw.
For a locked-off take, Banana-Toss.mov carries the side-view throw with straight
alpha at 30 fps. Align its first frame with edit frame 249. Match release to
the inner claw with a small position, rotation and uniform scale adjustment.
Mask the claw over the fruit until release. A soft contact shadow grounds it.
Film the floor insert and head tilt separately, then the pass and return turn.

Edit clock at 30 fps, counting from frame 0
  0  Introduce the tortoise and hare
 72  Launch
152  Blue boost
207  Red boost
235  Banana appears
249  Show Harambot well ahead and still looking forward
266  Release, toss clip frame 17
267  Start turning back
289  First contact, toss clip frame 40
297  First rebound lands
302  Second rebound lands
304  Harambot pauses over the fruit
327  Overhead pass
354  Reaction
362  Alarm and double take
380  Turn back towards the finish
459  Photo finish
480  Winner
530  Page begins to turn
544  Full illustration
585  Strike out the word
594  Write the correction
646  Last frame

Audio
Race.wav follows the 18 second clean footage. Mix.wav includes the book ending.
Race-SFX.wav has the same timing as the longer mix and omits the backing track.
Use one of these stereo 48 kHz files starting on frame 0.

The book page
The English and French pages and the cast badges are supplied separately.
The original French fable is Jean de La Fontaine, Le Lièvre et la Tortue,
Livre VI, fable X. The red handwritten corrections are jokes for this film.

"""


def main():
    board.main(with_fable=True)
    kit.toss(ROOT, 249)
    notes = GUIDE + "Floor graphics" + kit.GUIDE.split("Floor graphics")[-1]
    (ROOT / "Filming-notes.txt").write_text(notes)
    folder = ROOT / "Illustrations"
    folder.mkdir(exist_ok=True)
    for lang in LANGS:
        for wide, size in [(True, "X"), (False, "Vertical")]:
            Image.fromarray(page(LAST, lang == "FR", wide)).save(
                folder / f"Moral-{lang}-{size}.png"
            )
        for snappy, name in [(True, "Snappy"), (False, "Harambot")]:
            Image.fromarray(cast_tag(snappy, lang == "FR", False)).save(
                folder / f"{name}-{lang}.png"
            )
    with ZipFile(
        ROOT / "Banana-Fable-Filming-Kit.zip",
        "w",
        compression=ZIP_DEFLATED,
        compresslevel=5,
    ) as z:
        for name in (
            "Camera-guide.png",
            "Filming-notes.txt",
            "Banana-Toss.mov",
            "Mix.wav",
            "Race-SFX.wav",
            "Race.wav",
        ):
            z.write(ROOT / name, name)
        for group in [BASE / "Floor-art", folder]:
            for f in sorted(group.iterdir()):
                if f.suffix in (".png", ".mov"):
                    z.write(f, group.name + "/" + f.name)


if __name__ == "__main__":
    main()
