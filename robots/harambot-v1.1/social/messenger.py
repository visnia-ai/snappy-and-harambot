"""Export the 42.8 s Harambot cut and a poster without changing its opening.

python messenger.py path/to/master.mp4 [--poster-time 5.3] [--output-dir DIR]
Use --copy-video to attach the poster to an existing small H.264 export.
Requires ffmpeg and ffprobe. The poster is also saved for manual cover selection.
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

LIMIT = 24_000_000


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-y", *map(str, args)])


def probe(path):
    return json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path])
    )["streams"]


def checksum(path, stream):
    return ffmpeg("-i", path, "-map", stream, "-c", "copy", "-f", "hash", "-")


def export(source, output, poster_time, copy_video):
    video = output / "Harambot-Messenger-Cover.mp4"
    poster = output / "Harambot-Cover.jpg"
    if source.resolve() in (video.resolve(), poster.resolve()):
        raise ValueError("Choose a different output directory to preserve the input")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        temp = Path(temp)
        jpg = temp / poster.name
        dest = temp / video.name
        ffmpeg(
            "-ss",
            poster_time,
            "-i",
            source,
            "-map",
            "0:v:0",
            "-frames:v",
            1,
            "-q:v",
            2,
            "-pix_fmt",
            "yuvj420p",
            jpg,
        )
        encoded = source
        if not copy_video:
            encoded = temp / "compressed.mp4"
            common = [
                "-i",
                source,
                "-map",
                "0:v:0",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-profile:v",
                "high",
                "-level:v",
                "4.1",
                "-b:v",
                "4100k",
                "-maxrate",
                "7600k",
                "-bufsize",
                "10400k",
                "-g",
                60,
                "-passlogfile",
                temp / "stats",
            ]
            ffmpeg(*common, "-pass", 1, "-an", "-f", "null", "-")
            ffmpeg(*common, "-pass", 2, "-map", "0:a:0", "-c:a", "copy", encoded)
        ffmpeg(
            "-i",
            encoded,
            "-i",
            jpg,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-map",
            "1:v:0",
            "-c",
            "copy",
            "-disposition:v:1",
            "attached_pic",
            "-movflags",
            "+faststart",
            dest,
        )
        streams = probe(dest)
        if not any(s["disposition"]["attached_pic"] for s in streams):
            raise RuntimeError("Missing MP4 cover art")
        if dest.stat().st_size >= LIMIT:
            raise ValueError("Export exceeds the 24 MB target. Lower the video bitrate.")
        if checksum(source, "0:a:0") != checksum(dest, "0:a:0") or checksum(encoded, "0:v:0") != checksum(
            dest, "0:v:0"
        ):
            raise RuntimeError("Attaching the cover changed the media streams")
        ffmpeg("-xerror", "-i", dest, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-")
        jpg.replace(poster)
        dest.replace(video)
        print(video, video.stat().st_size, poster)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--poster-time", type=float, default=5.3)
    cli.add_argument("--output-dir", type=Path)
    cli.add_argument("--copy-video", action="store_true")
    args = cli.parse_args()
    export(args.source, args.output_dir or args.source.parent, args.poster_time, args.copy_video)
