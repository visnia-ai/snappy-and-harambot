"""Regression checks for the fable's throw, turn, winner and exported media."""

import argparse
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[2] / "out/tile-sprint"
ROOT = BASE / "banana/fable/arcade"
EXPORT = BASE / "the-monkey-and-the-crab"


def verify_turn():
    with (
        np.load(ROOT / "race.npz") as replay,
        np.load(ROOT / "monkey.npz") as monkey,
        np.load(ROOT / "crab.npz") as crab,
        np.load(ROOT / "banana.npz") as fruit,
    ):
        h = monkey["xyz"][:, 1]
        s = crab["xyz"][:, 1]
        # In Harambot's body frame the forward direction is negative Y.
        forward = -monkey["rot"][:, 1, :, 1]
        yaw = np.degrees(np.arctan2(forward[:, 1], forward[:, 0]))
        assert np.all(np.diff(replay["tick"]) >= 0) and np.all(
            np.diff(replay["monkey_tick"]) >= 0
        )
        # Pose files use the robot basis. The scene parent reflects the lanes in Y.
        assert np.all(-h[:, 1] < 0) and np.all(-s[:, 1] > 0)
        gap = replay["front"][1] - replay["front"][0]
        assert np.all(gap[72:370] > 0)
        passed = 72 + int(np.flatnonzero(gap[72:] < 0)[0])
        assert 370 <= passed < 397
        assert np.all(h[292:310, 0] - s[292:310, 0] > 0.35)
        assert h[309, 0] - s[309, 0] > 0.45
        assert np.abs(yaw[292:310]).max() < 8
        assert np.all(yaw[332:348] < -120)
        # The turn continues into a short step back towards the banana. Then the feet stop.
        assert 0.14 <= h[332, 0] - h[370, 0] <= 0.20
        assert np.ptp(h[365:397, 0]) < 0.015
        assert np.all(yaw[365:397] < -90)
        assert abs(yaw[443]) < 8
        assert not fruit["scale"][:278].any() and fruit["scale"][283] > 0.9
        assert fruit["xyz"][318, 2] > 0.3 and fruit["xyz"][332, 2] < 0.03
        assert fruit["xyz"][332, 0] < h[332, 0]
        aim = fruit["xyz"][353, :2] - h[353, :2]
        assert forward[353, :2] @ aim / np.linalg.norm(aim) > 0.87
        assert s[396, 0] - s[370, 0] > 0.16
        crossings = [int(np.flatnonzero(row >= 2)[0]) for row in replay["front"]]
        assert crossings[0] == 502 and crossings[1] > crossings[0]
        # Compare the actual extremities of the two CAD meshes, including arm swing.
        lead = -gap
        assert np.all(lead[passed:523] > 0)
        assert np.min(lead[440:523]) >= 0.25
        assert lead[crossings[0]] >= 0.30
        assert s[502, 0] - h[502, 0] >= 0.24
        print(
            "Torso lead at release (m)",
            round(float(h[309, 0] - s[309, 0]), 3),
            "yaw at release, landing and restart (deg)",
            yaw[[309, 332, 443]].round(1),
            "first pass",
            passed,
            "crossings",
            crossings,
            "finish margin (cm)",
            round(float(lead[crossings[0]] * 100), 1),
            flush=True,
        )


def verify_framing():
    # In the closing side and overhead shots, the robots travel screen left.
    # The square crop is the more restrictive of the two delivery windows.
    for frame in range(435, 523):
        with Image.open(ROOT / "masks" / f"{frame:04d}.png") as ids:
            window = ids.crop((0, 420, 1080, 1500))
            crab = window.getchannel("R").getbbox()
            monkey = window.getchannel("G").getbbox()
        for box in (crab, monkey):
            assert box and min(box[0], box[1], 1080 - box[2], 1080 - box[3]) >= 40, (
                frame,
                box,
            )
        assert crab[2] < monkey[0], (frame, crab, monkey)
        assert monkey[0] - crab[0] >= 0.2 * 1080, (frame, crab, monkey)
        if frame == 502:
            print("Projected lead at the tape (px)", monkey[0] - crab[0], flush=True)


def probe(path, *args):
    return json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", *args, "-of", "json", str(path)]
        )
    )


def verify_media(path, width, height, count, alpha=False):
    streams = probe(path, "-show_streams")["streams"]
    video = streams[0]
    assert (video["width"], video["height"]) == (width, height)
    assert video["r_frame_rate"] == "30/1" and int(video["nb_frames"]) == count
    assert abs(float(video["duration"]) - count / 30) < 0.00001
    if alpha:
        assert video["profile"] == "4444" and video["pix_fmt"].startswith("yuva")
    else:
        audio = streams[1]
        assert video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
        assert video["color_space"] == "bt709" and audio["codec_name"] == "aac"
        assert audio["channels"] == 2 and audio["sample_rate"] == "48000"
        assert abs(float(audio["duration"]) - count / 30) < 0.002
        assert abs(float(video["start_time"]) - float(audio["start_time"])) < 0.002
    packets = probe(path, "-select_streams", "v", "-show_entries", "packet=pts_time")[
        "packets"
    ]
    times = sorted(float(p["pts_time"]) for p in packets)
    assert len(times) == count and np.allclose(
        times, np.arange(count) / 30, rtol=0, atol=0.000001
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    print(path.name, width, height, count, "frames", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion-only", action="store_true")
    if parser.parse_args().motion_only:
        verify_turn()
        return
    verify_turn()
    verify_framing()
    for lang in ("EN", "Clean"):
        for aspect, h in [("X", 1080), ("Vertical", 1920)]:
            verify_media(
                EXPORT / f"Monkey-and-Crab-{lang}-{aspect}.mp4",
                1080,
                h,
                583 if lang == "Clean" else 690,
            )
    verify_media(EXPORT / "Banana-Toss.mov", 1080, 1080, 60, alpha=True)
    verify_media(EXPORT / "Mystery-Box.mov", 1080, 1080, 79, alpha=True)
    for kind, h in [("X", 1080), ("Vertical", 1920)]:
        verify_media(EXPORT / f"Roulette-{kind}.mov", 1080, h, 51, alpha=True)
    with ZipFile(EXPORT / "Monkey-and-Crab-Filming-Kit.zip") as kit:
        assert kit.testzip() is None
        assert not any("boost" in name.lower() for name in kit.namelist())
        assert not any("-FR" in name for name in kit.namelist())
        assert {
            "Camera-guide.png",
            "Finish-reference.png",
            "Filming-notes.txt",
            "Banana-Toss.mov",
            "Mystery-Box.mov",
            "Roulette-X.mov",
            "Roulette-Vertical.mov",
            "Mix.wav",
            "Race-SFX.wav",
            "Illustrations/Moral-EN-X.png",
            "Illustrations/Moral-EN-Vertical.png",
        } <= set(kit.namelist())
    print("Filming kit passed")


if __name__ == "__main__":
    main()
