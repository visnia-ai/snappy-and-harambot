"""One-page shooting reference. Use frames before the graphics pass."""

import argparse
from pathlib import Path

from effects import OUT, RACE, prepare
from PIL import Image, ImageDraw, ImageFont

SHOTS = [
    (8, "Grid", "Align the front edges of both robots."),
    (38, "Snappy", "Go low and push in on the blink."),
    (53, "Harambot", "Catch the glance, then eyes front."),
    (89, "Launch", "Keep both robots in the wide shot."),
    (128, "First lead", "Track the crab near floor level."),
    (152, "Blue boost", "Look down as Harambot speeds up."),
    (188, "The pass", "Follow Harambot from the side."),
    (214, "Red boost", "Lower the lens to claw height."),
    (270, "Side by side", "Hold both robots and the tape."),
    (293, "Approach", "Raise the phone to show the gap."),
    (327, "Photo finish", "Look straight down at the tape."),
    (372, "Winner", "Drop to eye level for the reaction."),
]


BANANA_SHOTS = SHOTS[:8] + [
    (244, "The reveal", "Match cut from empty claw to fruit."),
    (274, "The toss", "Lock off the wide. Add the arc in post."),
    (295, "The bounce", "Drop the banana into a separate shot."),
    (317, "Distracted", "Look down, pause and tilt the head."),
    (350, "Overtaken", "Hold Harambot still as Snappy passes."),
    (365, "The double take", "Snap the head towards Snappy."),
    (397, "Chase", "Cut wide as Harambot takes off."),
    (425, "Approach", "Keep the banana behind both robots."),
    (459, "Photo finish", "Shoot down across the white tape."),
    (515, "Winner", "Finish on Snappy at eye level."),
]


FABLE_SHOTS = BANANA_SHOTS.copy()
FABLE_SHOTS[1:3] = [
    (38, "The tortoise", "Push in on Snappy as he blinks."),
    (53, "The hare", "Catch Harambot glancing across."),
]
FABLE_SHOTS[9:12] = [
    (263, "The lead", "Show Harambot half a metre ahead."),
    (281, "Look back", "Turn only once the banana is in flight."),
    (311, "Distracted", "Pause facing back. Look down at the fruit."),
]
FABLE_SHOTS[13:15] = [
    (366, "Caught out", "Snap the head towards the passing crab."),
    (388, "The chase", "Turn back to the tape and hurry."),
]
FABLE_SHOTS.insert(11, (295, "The bounce", "Film the landing as a separate insert."))
FABLE_SHOTS.extend(
    [
        (566, "The fable", "Turn the page to La Fontaine."),
        (625, "The correction", "Cross out the word and add the joke."),
    ]
)


def main(proof=False, banana=False, with_fable=False):
    shots = SHOTS
    folder, cut = OUT, RACE
    if with_fable:
        import fable

        shots = FABLE_SHOTS
        folder = fable.ROOT
        cuts = [*fable.RACE["cuts"], fable.TURN, fable.STRIKE]
        cuts.insert(10, 266)
        cut = {"cuts": cuts}
    elif banana:
        import gag

        shots = BANANA_SHOTS
        folder, cut = gag.OUT, gag.RACE
    height = 3110 + 670 * ((len(shots) - 12) // 3)
    base = Image.new("RGB", (1800, height), "#0c1323")
    d = ImageDraw.Draw(base)
    fonts = Path("/System/Library/Fonts/Supplemental")
    black = "Arial Black.ttf"
    bold = "Arial Bold.ttf"
    regular = "Arial.ttf"
    ice = "#7ceef5"
    butter = "#ffce42"
    paper = "#f8fbff"
    grey = "#c4cfde"

    def write(x, y, s, name, size, c=paper, anchor="lt", limit=1700):
        font = ImageFont.truetype(str(fonts / name), size)
        while d.textlength(s, font) > limit:
            size -= 1
            font = ImageFont.truetype(str(fonts / name), size)
        d.text((x, y), s, font=font, fill=c, anchor=anchor)

    write(
        72,
        52,
        "SNAPPY   /   HARAMBOT                                     SIMULATION     +     CAMERA GUIDE",
        bold,
        29,
        ice,
    )
    write(
        68,
        102,
        "BANANA FABLE" if with_fable else "BANANA RUN" if banana else "TILE SPRINT",
        black,
        102,
    )
    for i in range(8):
        for j in range(3):
            x = 1442 + 36 * i
            y = 76 + 36 * j
            if (i + j) % 2 == 0:
                d.rectangle((x, y, x + 35, y + 35), butter)
    write(
        73,
        226,
        "2 m straight ahead     /     60 cm between centres     /     One strip of white tape at the finish",
        bold,
        34,
        grey,
    )
    for index, (start, (n, title, note)) in enumerate(
        zip(cut["cuts"], shots, strict=True)
    ):
        root = (
            fable.source(n)
            if with_fable
            else folder
            if banana and n >= gag.FIRST
            else OUT
        )
        if with_fable and n >= fable.TURN:
            frame = fable.page(n, False, True)
        else:
            image, _ = prepare(
                n, proof and not (root / "frames" / f"{n:04d}.png").exists(), root=root
            )
            frame = image[420:1500]
        x = 72 + 564 * (index % 3)
        y = 310 + 670 * (index // 3)
        still = Image.fromarray(frame).resize((528, 528), Image.Resampling.LANCZOS)
        base.paste(still, (x, y))
        d.polygon([(x, y), (x + 97, y), (x + 80, y + 58), (x, y + 58)], fill="#0c1323")
        write(x + 9, y + 8, f"{index + 1:02d}", black, 32, butter)
        write(x, y + 551, title, bold, 40, paper, limit=372)
        write(x + 528, y + 555, f"{start / 30:.2f} s", bold, 30, ice, anchor="rt")
        write(x, y + 607, note, regular, 32, grey, limit=528)
    d.line((72, height - 115, 1728, height - 115), fill="#3e4e67", width=3)
    write(
        73,
        height - 75,
        "Film a clear run. Add the whole banana in separate takes and keep two seconds of empty floor per angle."
        if banana or with_fable
        else "Shoot one full run first. Pick up the close-ups separately. Hold each empty floor angle for two seconds.",
        bold,
        31,
        grey,
        limit=1656,
    )
    if proof:
        base.resize((720, round(height * 0.4)), Image.Resampling.LANCZOS).save(
            folder / "proof" / "board.jpg", quality=92
        )
    else:
        base.save(folder / "Camera-guide.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proof", action="store_true")
    parser.add_argument("--banana", action="store_true")
    parser.add_argument("--fable", action="store_true")
    args = parser.parse_args()
    main(args.proof, args.banana, args.fable)
