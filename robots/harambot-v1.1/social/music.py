import subprocess as sp
import wave

import numpy as np

from project import CACHE, WORK

sr = 48000
length = 42.8


def at(t):
    return round(t * sr)


def run(*a):
    return sp.check_output(["ffmpeg", "-loglevel", "error", "-y", *map(str, a)])


def read(f):
    with wave.open(str(f), "rb") as src:
        assert src.getnchannels() == 2 and src.getframerate() == sr and src.getsampwidth() == 2
        return np.frombuffer(src.readframes(src.getnframes()), "<i2").astype("f").reshape(-1, 2) / 32768


def save(f, a):
    assert np.abs(a).max() < 1 and len(a) == at(length) and np.isfinite(a).all()
    with wave.open(str(f), "wb") as dst:
        dst.setparams((2, 2, sr, 0, "NONE", ""))
        dst.writeframes(np.rint(a * 32767).astype("<i2").tobytes())


def stats(f):
    p = sp.run(
        [
            "ffmpeg",
            "-nostats",
            "-hide_banner",
            "-i",
            f,
            "-af",
            "ebur128=peak=true:framelog=verbose",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import re

    return [
        float(re.search(tag + r":\s+([-\d.]+)", p.stderr.split("Summary:")[-1])[1])
        for tag in ["I", "LRA", "Peak"]
    ]


songs = [("Knuckle-Shuffle", 0), ("Loose-Screws", 1), ("Monkey-Business", 3), ("Kickstart", 2)]


def db_env(points):
    return np.interp(np.arange(at(length)) / sr, *zip(*points))


def track(number):
    f = CACHE / "Encore" / f"take{number}.mp3"
    eq = [
        "highpass=f=32:p=2,equalizer=f=84:t=q:w=.95:g=-1.85,equalizer=f=950:t=q:w=.75:g=1.2",
        "highpass=f=34:p=2,equalizer=f=3400:t=q:w=1:g=-.8",
        "highpass=f=33:p=2",
        "highpass=f=32:p=2,equalizer=f=180:t=q:w=1:g=.6",
    ][number]
    a = (
        np.frombuffer(run("-i", f, "-af", eq, "-ar", 48000, "-ac", 2, "-f", "f32le", "-"), "<f4")
        .reshape(-1, 2)
        .copy()
    )
    assert len(a) >= at(length)
    a = a[: at(length)]

    def pickup(start, source, dur=0.039):
        # Join on the upbeat ahead of the attack, through a short equal-power fade.
        x = at(start)
        y = at(source)
        k = at(dur)
        lead = at(0.012)
        t = np.linspace(0, np.pi / 2, k)[:, None]
        a[x - lead - k : x - lead] = a[x - lead - k : x - lead] * np.cos(t) + a[
            y - lead - k : y - lead
        ] * np.sin(t)
        a[x - lead :] = a[y - lead : y + len(a) - x]

    if number == 0:
        pickup(39.6, 35.2)
        motion = [
            (0, 0.35),
            (2.65, 0.15),
            (4.20, 0),
            (6.35, 0.2),
            (7.13, -1),
            (10.86, -1),
            (11.2, 0.05),
            (14.6, 0.1),
            (17.2, 0),
            (20.5, 0),
            (21, -0.9),
            (22.4, -0.9),
            (23.55, 0.65),
            (26.0, 0.5),
            (30.75, 0.65),
            (33.5, 0.1),
            (34.0, 0.7),
            (39.45, 0.58),
            (39.65, -0.65),
            (40.65, -1.3),
            (42.17, 0.23),
        ]
    elif number == 1:
        pickup(41.6, 30.8)
        motion = [
            (0, 0.2),
            (2.6, 0.2),
            (4.36, 0.1),
            (7.2, -0.25),
            (10.8, -0.4),
            (11.25, 0.4),
            (12.48, 1.3),
            (12.8, -0.5),
            (17.4, -0.4),
            (20, -0.15),
            (21.2, -1.1),
            (26.42, -0.8),
            (28.3, 0.5),
            (30, 0),
            (33.6, 0.55),
            (34, 0.45),
            (38.4, 0.4),
            (39.8, 1.1),
            (41.46, 2.0),
            (41.61, -0.95),
            (42.75, -0.12),
        ]
    elif number == 2:
        # Keep the sharp first attack and land on the four-beat turnaround.
        pickup(41.2, 36.8)
        motion = [
            (0, 0.35),
            (2.6, 0.15),
            (4.1, -0.4),
            (7.2, -0.8),
            (10.7, -0.85),
            (11.3, 0.28),
            (16.4, 0.1),
            (20, -0.55),
            (21.2, -1),
            (23.1, -1.1),
            (26, 0),
            (30, 0),
            (33.75, -0.4),
            (34, 0.48),
            (40.0, 0.3),
            (41.1, -0.9),
            (42.7, 0.1),
        ]
    else:
        pickup(40, 13.2)
        motion = [
            (0, 1.65),
            (3.8, 1.45),
            (6.24, 1.05),
            (6.41, -0.24),
            (11.05, -0.28),
            (11.24, 0.33),
            (17.5, 0),
            (20.05, -0.3),
            (23.0, -0.35),
            (26, 0.05),
            (28.48, 0.9),
            (31.48, 0.6),
            (32, -0.24),
            (34.0, 0.3),
            (39.5, 0.4),
            (40.0, 0),
            (42.7, 0.1),
        ]
    # Spot the dynamics to the new 2.8 s intro followed by the greeting, assembly, portal and scans.
    cues = [
        (0, 0),
        (0.24, 0),
        (0.33, -1.3),
        (0.50, 0),
        (1.4, 0),
        (1.48, -1.5),
        (1.65, 0),
        (2.70, 0),
        (2.81, -5.7),
        (3.92, -5.2),
        (4.22, -0.15),
        (7, 0),
        (7.23, -1),
        (8.44, -1),
        (8.85, -2.1),
        (10.32, -2.1),
        (10.57, 0),
        (11.2, 0.35),
        (16.42, 0.15),
        (16.74, -2.6),
        (17.4, -2.6),
        (17.72, -4.3),
        (17.96, -4.3),
        (18.34, 0),
        (20.32, 0),
        (21.06, -3.3),
        (23.3, -3.3),
        (23.6, -1.5),
        (26.4, -0.7),
        (28, 0),
        (29.15, -1.5),
        (30.3, -1),
        (31.23, -2.6),
        (31.6, -2.6),
        (31.95, 0.1),
        (33.6, 0),
        (34.05, 0.46),
        (40.23, 0.46),
        (40.5, -1.45),
        (41.82, -1.3),
        (42.70, 0),
    ]
    a *= 10 ** ((db_env(motion)[:, None] + db_env(cues)[:, None] - 5.5) / 20)
    a[:48] *= np.linspace(0, 1, 48)[:, None]
    a[-at(0.007) :] *= np.linspace(1, 0, at(0.007))[:, None]
    return a


def make(pair):
    name, number = pair
    fx = read(CACHE / "Encore/Effects-Mix.wav")
    song = track(number)
    out = WORK / (name + "-Mix.wav")
    for _ in range(4):
        master = 0.96962 * np.tanh(1.12 * (song + fx))
        save(out, master)
        v = stats(out)
        if abs(v[0] + 15.95) < 0.101:
            break
        song *= 10 ** ((-15.95 - v[0]) * 1.15 / 20)
    save(WORK / (name + ".wav"), song)
    print(name, stats(WORK / (name + ".wav")), v, flush=True)
    run(
        "-i",
        WORK / (name + ".wav"),
        "-map_metadata",
        "-1",
        "-metadata",
        "title=" + name.replace("-", " "),
        "-metadata",
        "album=Harambot v1.1",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "320k",
        WORK / (name + ".mp3"),
    )
    return out


if __name__ == "__main__":
    for song in songs:
        make(song)
