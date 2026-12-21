"""Assemble the clean X cut. Embed a scrub-and-loop shooting reference for offline use."""

import base64
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from foley import OUT, mix
from PIL import Image

MOVIE = OUT / "Harambot-Banana.mp4"
SHOTS = [
    (
        24,
        "Walk and turn",
        "Lens 24–26 cm high",
        "Start mid-stride. Keep the fruit out of frame. Stop at 2.3 s, pause, then turn his head about 50° to his left, toward screen right.",
    ),
    (
        111,
        "The look",
        "Lens 25 cm high",
        "Cut on the last part of the turn. Move in gently, keeping both ears in frame and space to the right of his nose.",
    ),
    (
        136,
        "The banana",
        "Lens 18–21 cm high",
        "Show the entire curve against the blue mat. Keep the stalk on the right. Move a little closer.",
    ),
    (
        155,
        "Eyes",
        "Lens 24 cm high",
        "Fill the frame with his eyes. Add one small downward nod. A crop from the first close-up works, too.",
    ),
    (
        172,
        "Banana detail",
        "Lens 11 cm high",
        "Cut low, almost filling the square with the fruit. Between takes, line his whole body up with the banana, roughly a metre away.",
    ),
    (
        262,
        "Drop and dash",
        "Lens 17–24 cm high",
        "Track left to right. Keep both hands visible as they land. Speed up the drop about 1.45× and the all-fours walk about 1.9× in the edit.",
    ),
    (
        315,
        "Three bites",
        "Locked lens 29 cm high",
        "Use a locked shot. Film the dips and fruit separately. Swap in the open peel at 9.27 s. Shorten the fruit at 9.60, 9.90 and 10.20 s, then hold on the skin.",
    ),
]


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True)


def validate(movie, count, fps, cuts):
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", movie]
        )
    )
    video, audio = info["streams"][:2]
    assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
    assert (video["width"], video["height"]) == (1080, 1080)
    assert video["r_frame_rate"] == f"{fps}/1" and int(video["nb_read_frames"]) == count
    assert audio["codec_name"] == "aac" and int(audio["sample_rate"]) == 48000
    assert abs(float(video["duration"]) - float(audio["duration"])) < 1 / fps
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            movie,
            "-an",
            "-vf",
            "scale=108:108",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frames = np.frombuffer(raw, np.uint8).reshape(count, 108, 108, 3).astype(float)
    assert frames.std(axis=(1, 2, 3)).min() > 12
    changes = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2, 3))
    # Compare both sides of every camera cut to the corresponding rendered still.
    for n in sorted(set(cuts) | {c - 1 for c in cuts if c > 0} | {count - 1, 278, 288, 297, 306}):
        with Image.open(OUT / "frames" / f"{n:04d}.png") as im:
            reference = np.array(im.convert("RGB").resize((108, 108)))
        assert np.mean(np.abs(reference - frames[n])) < 10, n
    print(
        f"{count} decoded frames, {video['duration']} s. Mean pixel changes at cuts",
        changes[np.asarray(cuts[1:]) - 1].round(1),
    )
    print("Audio", audio["duration"], "s")


def uri(kind, data):
    return "data:" + kind + ";base64," + base64.b64encode(data).decode("ascii")


def thumbnail(n, size):
    buf = io.BytesIO()
    with Image.open(OUT / "frames" / f"{n:04d}.png") as image:
        image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=84)
    return uri("image/jpeg", buf.getvalue())


def board(movie, name, cuts, count, fps, inline):
    data = []
    for (n, title, camera, note), start, end in zip(SHOTS, cuts, [*cuts[1:], count], strict=True):
        assert start <= n < end
        data.append(
            {
                "name": title,
                "camera": camera,
                "note": note,
                "start": start,
                "time": f"{start / fps:.2f}",
                "duration": f"{(end - start) / fps:.2f}",
                "thumb": thumbnail(n, 84 if inline else 144),
            }
        )
    html = Path(__file__).with_name("board.html").read_text()
    html = html.replace("%%POSTER%%", thumbnail(0, 320 if inline else 720))
    html = html.replace("%%SHOTS%%", json.dumps(data, ensure_ascii=False))
    html = html.replace("%%MOVIE%%", uri("video/mp4", movie.read_bytes()))
    (OUT / name).write_text(html)


def main():
    take = dict(np.load(OUT / "motion.npz"))
    count, fps, cuts = len(take["xyz"]), int(take["fps"]), take["cuts"].tolist()
    assert count == 342 and fps == 30
    for i in range(count):
        with Image.open(OUT / "frames" / f"{i:04d}.png") as im:
            assert im.size == (1080, 1080)
            im.verify()
    mix()
    keys = ",".join(str(n / fps) for n in cuts)
    work = OUT / "edit.mp4"
    ffmpeg(
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        OUT / "frames/%04d.png",
        "-i",
        OUT / "Foley.wav",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,eq=saturation=1.09:contrast=1.025",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "medium",
        "-force_key_frames",
        keys,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=Harambot | The Banana",
        work,
    )
    validate(work, count, fps, cuts)
    work.replace(MOVIE)
    board(MOVIE, "Storyboard.html", cuts, count, fps, False)
    small = OUT / "proof/inline.mp4"
    small.parent.mkdir(exist_ok=True)
    ffmpeg(
        "-i",
        MOVIE,
        "-vf",
        "scale=320:320:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-b:v",
        "155k",
        "-maxrate",
        "174k",
        "-bufsize",
        "90k",
        "-force_key_frames",
        keys,
        "-c:a",
        "aac",
        "-ac",
        "1",
        "-b:a",
        "34k",
        "-movflags",
        "+faststart",
        small,
    )
    board(small, "proof/board.html", cuts, count, fps, True)


if __name__ == "__main__":
    main()
