"""Where the glasses' heat comes from: timed runs on the real board, one setting changed at a time.

The firmware's /set changes its heat settings while it runs (camera clock, sensor idle time, CPU clock, Wi-Fi power
save, the lens's coil). Each run here cools the board to the same starting temperature, applies one set of settings
and one kind of use for a fixed time, and logs /status's chip temperature (the ESP32-S3's own sensor: the die, warmer
than the board's surface).

    python3 firmware/heat_test.py --glasses http://agent-eyes.local          # every run, about an hour
    python3 firmware/heat_test.py --glasses http://... --runs idle,record_now --seconds 120
        -> out/heat/<time>.json, <time>.png, and a table

Standard library only (matplotlib for the picture, if it is there).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

# The first firmware's settings: each run's settings are changes from these, so "as now" runs stay comparable.
DEFAULTS = {"xclk": 20, "idle": 5000, "cpu": 160, "ps": 1, "audio_awake": 1, "vcm": 0, "chunk": 20, "txp": 13}
# The flashed firmware's own defaults (agent_eyes.ino): what the board is set back to between runs and at the end.
# (Until 2026-11-20 11:40 the test left the board on DEFAULTS: 20 ms audio pieces, the camera awake 5 s.)
FIRMWARE = {"xclk": 20, "idle": 1500, "cpu": 160, "ps": 1, "audio_awake": 0, "vcm": 0, "chunk": 250, "txp": 13}
# name: (settings changed from DEFAULTS, loads, what it stands for)
RUNS = {
    "idle": ({}, [], "connected to Wi-Fi, camera asleep, nothing asked of it"),
    "audio_now": ({}, ["audio"], "live microphone, as the firmware does it now (Wi-Fi power save off)"),
    "audio_ps": ({"audio_awake": 0}, ["audio"], "live microphone, Wi-Fi power save kept on"),
    "awake_xclk20": ({"idle": 600000}, ["wake"], "camera awake, nothing sent (sensor alone, 20 MHz)"),
    "awake_xclk10": ({"idle": 600000, "xclk": 10}, ["wake"], "camera awake, nothing sent (10 MHz)"),
    "record_now": ({}, ["audio", "video:5"], "filming: video 5 fps + microphone, as now (the 70 C case)"),
    "record_xclk10": ({"xclk": 10, "audio_awake": 0}, ["audio", "video:5"], "filming, camera clock halved, power save kept"),
    "record_xclk6_cpu80": ({"xclk": 6, "cpu": 80, "audio_awake": 0}, ["audio", "video:5"],
                           "filming, camera clock 6 MHz, CPU 80 MHz, power save kept"),
    "agent_now": ({}, ["audio", "still:10"], "live microphone + a 720p still every 10 s, as now"),
    # the radio rests only between sends: the microphone's sound in larger pieces, Wi-Fi power save kept on
    "audio_c100": ({"audio_awake": 0, "chunk": 100}, ["audio"], "live microphone, 100 ms pieces"),
    "audio_c250": ({"audio_awake": 0, "chunk": 250}, ["audio"], "live microphone, 250 ms pieces"),
    "audio_c500": ({"audio_awake": 0, "chunk": 500}, ["audio"], "live microphone, 500 ms pieces"),
    "audio_c250_tx2": ({"audio_awake": 0, "chunk": 250, "txp": 2}, ["audio"], "250 ms pieces, transmit power 2 dBm"),
    "agent_c250": ({"audio_awake": 0, "chunk": 250, "idle": 1000}, ["audio", "still:10"],
                   "live microphone in 250 ms pieces + a 720p still every 10 s, camera asleep after 1 s"),
    "agent_c250_s3": ({"audio_awake": 0, "chunk": 250, "idle": 1000}, ["audio", "still:3"],
                      "live microphone in 250 ms pieces + a 720p still every 3 s"),
    "record_c250": ({"audio_awake": 0, "chunk": 250}, ["audio", "video:5"], "filming, microphone in 250 ms pieces"),
    "agent_tuned": ({"xclk": 10, "idle": 1000, "audio_awake": 0}, ["audio", "still:10"],
                    "the same use, tuned: camera asleep after 1 s, clock halved, power save kept"),
}


class Glasses:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def get(self, path, timeout=8):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return r.read()

    def status(self):
        return json.loads(self.get("/status"))

    def set(self, **kw):
        q = "&".join(f"{k}={v}" for k, v in kw.items())
        return json.loads(self.get("/set?" + q, timeout=20))


def reader(g, path, stop, counter, key):
    """Keep one self-ending stream open, renewing it, counting what arrives."""
    while not stop.is_set():
        try:
            with urllib.request.urlopen(g.base + path, timeout=10) as r:
                while not stop.is_set():
                    b = r.read(4096)
                    if not b:
                        break
                    counter[key] = counter.get(key, 0) + len(b)
        except Exception as e:                                         # noqa: BLE001
            counter["errors"] = counter.get("errors", 0) + 1
            counter["last_error"] = str(e)[:80]
            time.sleep(1.0)


def stills(g, period, stop, counter):
    while not stop.wait(period):
        try:
            counter["stills"] = counter.get("stills", 0) + (len(g.get("/capture?res=720p", timeout=10)) > 0)
        except Exception:                                              # noqa: BLE001
            counter["errors"] = counter.get("errors", 0) + 1


def temp(g):
    for _ in range(3):
        try:
            return float(g.status()["chip_temp_c"])
        except Exception:                                              # noqa: BLE001
            time.sleep(1.0)
    return float("nan")


def cool(g, target, limit):
    """The firmware's own settings, nothing running: wait until the chip is at `target` or `limit` seconds have passed."""
    g.set(**FIRMWARE)
    t0 = time.time()
    while time.time() - t0 < limit:
        t = temp(g)
        if t <= target:
            break
        time.sleep(5)
    return temp(g), round(time.time() - t0)


def run(g, name, seconds):
    settings, loads, what = RUNS[name]
    st = g.set(**{**DEFAULTS, **settings})
    stop, counter, threads = threading.Event(), {}, []
    for load in loads:
        if load == "audio":
            threads.append(threading.Thread(target=reader, args=(g, "/audio?s=60", stop, counter, "audio_bytes"), daemon=True))
        elif load.startswith("video:"):
            threads.append(threading.Thread(target=reader, args=(g, f"/stream?s=60&fps={load[6:]}", stop, counter, "video_bytes"),
                                            daemon=True))
        elif load.startswith("still:"):
            threads.append(threading.Thread(target=stills, args=(g, float(load[6:]), stop, counter), daemon=True))
        elif load == "wake":
            g.get("/capture?res=720p", timeout=10)
    t0 = time.time()
    for t in threads:
        t.start()
    log = []
    while time.time() - t0 < seconds:
        log.append((round(time.time() - t0, 1), temp(g)))
        time.sleep(max(0.0, 5.0 - ((time.time() - t0) % 5.0)))
    log.append((round(time.time() - t0, 1), temp(g)))
    stop.set()
    for t in threads:
        t.join(timeout=12)
    at = lambda s: min(log, key=lambda p: abs(p[0] - s))[1]            # noqa: E731
    out = {"what": what, "settings": {**DEFAULTS, **settings}, "start": log[0][1], "at_60": at(60), "end": log[-1][1],
           "rise": round(log[-1][1] - log[0][1], 1), "log": log, "seconds": seconds,
           "audio_kB_s": round(counter.get("audio_bytes", 0) / seconds / 1000, 1),
           "video_kB_s": round(counter.get("video_bytes", 0) / seconds / 1000, 1),
           "stills": counter.get("stills", 0), "errors": counter.get("errors", 0), "status_at_start": st}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glasses", default="http://agent-eyes.local")
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--cool", type=int, default=420, help="longest wait for the board to cool between runs, s")
    ap.add_argument("--start", type=float, help="start each run at or under this chip temperature (default: idle + 3)")
    a = ap.parse_args()
    g = Glasses(a.glasses)
    out_dir = Path(__file__).resolve().parents[1] / "out" / "heat"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M")
    results = {}
    names = [n for n in a.runs.split(",") if n in RUNS]
    target = a.start
    for n in names:
        if target is None:                       # the first cool-down finds the idle temperature: 3 min of nothing
            t_idle, _ = cool(g, -100, 180)
            target = t_idle + 3.0
            print(f"idle after 3 min: {t_idle:.1f} C; each run starts at or under {target:.1f} C", flush=True)
        t_start, waited = cool(g, target, a.cool)
        r = run(g, n, a.seconds)
        r["cooled_s"] = waited
        results[n] = r
        print(f"{n:20s} {r['start']:5.1f} -> {r['at_60']:5.1f} (60 s) -> {r['end']:5.1f} C  rise {r['rise']:+5.1f}  "
              f"audio {r['audio_kB_s']} kB/s video {r['video_kB_s']} kB/s stills {r['stills']} errors {r['errors']}", flush=True)
        (out_dir / f"{stamp}.json").write_text(json.dumps({"seconds": a.seconds, "start_target": target, "runs": results}, indent=1))
    g.set(**FIRMWARE)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 6.5))
        for n, r in results.items():
            ax.plot([p[0] for p in r["log"]], [p[1] for p in r["log"]], label=f"{n}: {r['what']}")
        ax.set_xlabel("seconds")
        ax.set_ylabel("chip temperature, C (the ESP32-S3's own sensor)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / f"{stamp}.png", dpi=90)
    except Exception as e:                                             # noqa: BLE001
        print(f"no picture: {e}")
    print(f"written: {out_dir / (stamp + '.json')}")


if __name__ == "__main__":
    main()
