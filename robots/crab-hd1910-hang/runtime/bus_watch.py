"""Live servo-bus check while wiring is being moved (the runtime must not be running; torque is never touched):
    ~/snappy/bin/python ~/snappy-runtime/bus_watch.py
Each line: the time, how many of the 22 servos answered the last 10 full reads cleanly, and which did not. Ctrl-C ends it."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hd1910 as hd  # noqa: E402
from hardware import Servos  # noqa: E402

robot = json.loads((HERE / "robot.json").read_text())
cal = json.loads((HERE / "calibration.json").read_text())
s = Servos(hd.Bus.open(cal["port"], timeout=0.002), robot["joints"], cal["joints"])
names = [j.removesuffix("_joint") for j in robot["joints"]]
try:
    while True:
        good = np.zeros(len(names), int)
        for _ in range(10):
            _, ok = s.read_state(allow_fallback=False)
            good += ok
        clean = int((good == 10).sum())
        bad = [f"{n} {g}/10" for n, g in zip(names, good) if g < 10]
        print(f"{time.strftime('%H:%M:%S')}  {clean:2d}/22 clean   " + ("  ".join(bad) if bad else "ALL GOOD"), flush=True)
except KeyboardInterrupt:
    pass
