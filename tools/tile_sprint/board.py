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


# Start frame, representative image and direction for each story beat.
FABLE_SHOTS = [
    (0, 7, "Grid", "Harambot left. Snappy right."),
    (24, 35, "The crab", "Catch Snappy blinking."),
    (48, 56, "The monkey", "Hold on Harambot looking across."),
    (72, 96, "Launch", "Let Harambot start first."),
    (112, 127, "In the lead", "Track the lead from the side."),
    (139, 171, "The box", "Leave an empty tile ahead of Snappy."),
    (182, 190, "Eyes forward", "Stay with Harambot out in front."),
    (201, 205, "Approach", "Frame Snappy walking into the box."),
    (220, 222, "Pickup", "Break the box in post."),
    (227, 239, "The draw", "Keep the top third free for the reel."),
    (259, 263, "Banana!", "Let the winning item settle."),
    (267, 282, "The reveal", "Open the claw and match cut to fruit."),
    (292, 306, "The lead", "Show Harambot half a metre ahead."),
    (309, 324, "Look back", "Start turning after the release."),
    (329, 338, "Bounce", "Film the landing separately."),
    (347, 356, "Distracted", "Step back and look down at the fruit."),
    (370, 395, "Overtaken", "Pause 50 cm short of the finish."),
    (397, 409, "Caught out", "Snap the head towards the crab."),
    (423, 446, "The chase", "Shoot across both lanes from the side."),
    (458, 468, "Approach", "Show the gap opening up."),
    (478, 502, "Finish", "Leave half a tile to Harambot at the line."),
    (523, 558, "Winner", "Keep Harambot behind Snappy in frame."),
    (573, 610, "The fable", "Turn the page to La Fontaine."),
    (628, 674, "The correction", "Cross out one word to reveal the joke."),
]


def finish_reference():
    """Annotate the actual crossing for the phone, keeping all marks off the video."""
    import fable

    frame = int((fable.RACE["front"][0] >= fable.RACE["finish"]).nonzero()[0][0])
    margin = round(
        100 * (fable.RACE["front"][0, frame] - fable.RACE["front"][1, frame])
    )
    with Image.open(fable.ROOT / "masks" / f"{frame:04d}.png") as ids:
        masks = ids.crop((0, 420, 1080, 1500))
    navy, white, gold = "#0c1323", "#f8fbff", "#ffce42"
    page = Image.new("RGB", (1224, 1760), navy)
    page.paste(Image.fromarray(fable.clean_frame(frame)[420:1500]), (72, 231))
    draw = ImageDraw.Draw(page)

    def text(x, y, msg, size, colour=white, font="Arial Bold.ttf", anchor="lt"):
        face = ImageFont.truetype(str(fable.FONTS / font), size)
        draw.text((x, y), msg, font=face, fill=colour, anchor=anchor)

    text(
        72,
        51,
        "THE MONKEY & THE CRAB     /     SHOT 21     /     OVERHEAD",
        29,
        "#7ceef5",
    )
    text(69, 107, "Finish spacing", 90, font="Arial Black.ttf")
    for i in range(6):
        for j in range(3):
            if (i + j) % 2 == 0:
                x, y = 976 + 29 * i, 106 + 29 * j
                draw.rectangle((x, y, x + 28, y + 28), fill=gold)

    # The leftmost point of each visible silhouette is the edge nearest the tape.
    mid = 231 + 535
    bounds = []
    for channel, name, colour in [("R", "SNAPPY", "#ff6f56"), ("G", "HARAMBOT", gold)]:
        alpha = masks.getchannel(channel)
        left = alpha.getbbox()[0]
        _, top, _, bottom = alpha.crop((left, 0, left + 3, 1080)).getbbox()
        x, y = 72 + left, 231 + (top + bottom) // 2
        bounds.append(x)
        for ly in range(min(y, mid), max(y, mid), 19):
            draw.line((x, ly, x, ly + 11), navy, 7)
            draw.line((x, ly, x, ly + 11), gold, 3)
        draw.line((x - 90, y, x, y), navy, 7)
        draw.line((x - 90, y, x, y), colour, 3)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), colour, navy, 4)
        draw.rounded_rectangle((x - 310, y - 31, x - 64, y + 31), radius=10, fill=navy)
        text(x - 187, y, name, 33, colour, anchor="mm")
    left, right = bounds
    centre = (left + right) // 2
    draw.line((left, mid, right, mid), navy, 12)
    draw.line((left, mid, right, mid), gold, 6)
    for x, dx in [(left, 22), (right, -22)]:
        draw.polygon([(x, mid), (x + dx, mid - 15), (x + dx, mid + 15)], fill=gold)
    draw.rounded_rectangle(
        (centre - 96, mid - 43, centre + 96, mid + 43), radius=13, fill=gold
    )
    text(centre, mid, f"{margin} cm", 42, navy, "Arial Black.ttf", "mm")
    text(72, 1372, "Match the first claw touch", 49)
    text(
        72,
        1454,
        "Hold Harambot about 50 cm from the tape as Snappy passes.",
        36,
        white,
        "Arial.ttf",
    )
    text(
        72,
        1510,
        "As the claw crosses, leave 30–35 cm to Harambot’s front edge.",
        36,
        white,
        "Arial.ttf",
    )
    draw.line((72, 1600, 1152, 1600), fill="#3e4e67", width=3)
    text(72, 1650, "If the gap closes too soon, extend Harambot’s pause.", 36, gold)
    page.save(fable.EXPORT / "Finish-reference.png")


def main(proof=False, banana=False, with_fable=False):
    shots = SHOTS
    folder, cut = OUT, RACE
    if with_fable:
        import fable

        shots = [row[1:] for row in FABLE_SHOTS]
        folder = fable.EXPORT
        folder.mkdir(parents=True, exist_ok=True)
        cuts = [row[0] for row in FABLE_SHOTS]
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
        "HARAMBOT   /   SNAPPY                                     SIMULATION     +     CAMERA GUIDE"
        if with_fable
        else "SNAPPY   /   HARAMBOT                                     SIMULATION     +     CAMERA GUIDE",
        bold,
        29,
        ice,
    )
    write(
        68,
        102,
        "THE MONKEY & THE CRAB"
        if with_fable
        else "BANANA RUN"
        if banana
        else "TILE SPRINT",
        black,
        87 if with_fable else 102,
        limit=1310,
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
        if with_fable:
            if n >= fable.TURN or 150 <= n < 182 or 201 <= n < 267:
                frame = fable.picture(n, False, True)
            else:
                frame = fable.clean_frame(n)[420:1500]
        else:
            root = folder if banana and n >= gag.FIRST else OUT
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
        (folder / "proof").mkdir(exist_ok=True)
        base.resize((720, round(height * 0.4)), Image.Resampling.LANCZOS).save(
            folder / "proof" / "board.jpg", quality=92
        )
    else:
        base.save(folder / "Camera-guide.png")
        if with_fable:
            finish_reference()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proof", action="store_true")
    parser.add_argument("--banana", action="store_true")
    parser.add_argument("--fable", action="store_true")
    args = parser.parse_args()
    main(args.proof, args.banana, args.fable)
