"""One experimental stair at 50 Hz. No motor or network access here."""

from pathlib import Path
import hashlib
import secrets
import numpy as np
from .register import drive


def verified(name, digest):
    file = Path(__file__).with_name(name)
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unverified stair asset {name}")
    return np.load(file, allow_pickle=False)


P = verified(
    "one.npy", "5f12d0d382d6ec949d9cf68f52e4c79369a9b123419b1fbf92e357fd9678ef49"
)
with verified(
    "pivot.npz", "b0f84d0b376272d66fc0b18cddc7abf57ca637dd36a424468285c652c6fd6d6f"
) as net:
    W, B, U, C, V, D = net.values()


class Missed(Exception):
    """Stop advancing this attempt."""


def residual(i, a, q, pitch):
    error = (a[[0, 11]] - q[[0, 11]]) * [1, -1]
    x = np.array(
        [
            (i - 308) / 24,
            (pitch - 39) / 18,
            *((error - 0.18) * 4),
            *(q[[1, 12]] * [1, -1]),
        ]
    )
    action = (V @ np.tanh(U @ np.tanh(W @ x + B) + C) + D).item()
    relief = min(max(action, 0) * 0.16, 0.32, max(0, min(error) - 0.09))
    a[[1, 12]] += np.array([-relief, relief])


WALK = verified(
    "walk.npy", "e9da175b88a8719633ac8b0dca53bd3b2d497235a17bd21ab6253988f5a58954"
)
DISTANCES = (10, 15, 20, 25, 30)


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def shape_transfer(i, a):
    """Modify a private target in reference time. Keep support checks in climb()."""
    if 295 <= i <= 364:
        # Keep the initial purchase. Curl both claws into the gap as the
        # body pivots, then unfold them for the pull across the tread.
        curl = ease((i - 295) / 19) * (1 - ease((i - 337) / 22))
        offset = curl * np.array([-0.13, 0, 0.36, -0.98, -0.19])
        a[6:11] += offset
        a[17:22] -= offset

        # Shorten the trailing legs after push-off. Start the right hip
        # eight frames sooner and follow with the left three frames later.
        knee = 0.35 * ease((i - 315) / 14) * (1 - ease((i - 340) / 15))
        for j, sign, delay in ((3, 1, 3), (14, -1, 0)):
            if i >= 334 + delay:
                u = ease((i - 333 - delay) / 20)
                a[j + 1 : j + 3] = sign * (
                    np.array([-0.48, -1.08]) * (1 - u) + np.array([1.12, -1.45]) * u
                )
            a[j + 2] -= sign * knee
    if i >= 395:
        # J1 has the same sign on both arms. Leave room for the middle
        # legs during the pull, then roll the wrists further.
        lift = ease((i - 395) / 16)
        a[[6, 17]] += np.array([-0.04, 0.04]) * lift
        a[[7, 18]] -= 0.13 * lift + 0.16 * ease((i - 469) / 9)
        a[[8, 19]] += np.array([0.04, -0.04]) * lift
        a[[9, 20]] += (
            np.array([0.19, -0.19]) * ease((i - 455) / 12) * (1 - ease((i - 481) / 14))
        )
    return a


class Sequence:
    def __init__(self, owner, distance=None):
        self.owner = owner
        self.stage = "finding"
        self.search = drive(pause=True)
        self.started = False
        self.token = None
        self.note = "Finding edge"
        self.film = distance is not None
        self.walk = ()
        self.frame = 0
        if self.film:
            # One partial stride, alternating pairs, matching exit and 240 ms settle.
            n = 3 + 2 * DISTANCES.index(distance)
            self.walk = np.vstack([WALK[: 18 * n], WALK[-30:]])
            self.stage = "approaching"
            self.note = "Walking to stair"
        self.i = 155
        self.bridge = 0
        self.peak = self.hips = self.level = self.wait = self.retries = 0
        self.pull = 0.0
        self.extra = []
        self.unload = None
        self.over = False
        self.rest = 0
        self.ready = 0

    @staticmethod
    def supported(err):
        return min(-err[8], err[19]) > 0.012 and min(-err[10], err[21]) > 0.008

    def begin(self, who, token, now, last, q):
        if (
            self.stage != "placed"
            or who is not self.owner
            or not token
            or token != self.token
            or now >= self.deadline
            or not self.supported(last - q)
        ):
            return False
        self.token = None
        self.start = last.copy()
        self.stage = "climbing"
        self.note = "Climbing one step"
        return True

    def tick(self, now, last, q, pitch):
        if self.stage == "approaching":
            if self.frame < len(self.walk):
                self.frame += 1
                return self.walk[self.frame - 1]
            self.stage = "finding"
        err = last - q
        if self.stage == "climbing":
            return self.climb(last, q, pitch, err)
        if self.stage == "placed":
            if now < self.deadline and self.supported(err):
                return last
            self.stage = "withdrawing"
            self.token = None
        try:
            a, label = self.search.send((err, pitch) if self.started else None)
        except StopIteration as end:
            self.stage = "finished"
            result, marks = end.value
            detail = " / ".join("?" if v is None else f"{v:g}" for v in marks)
            reason = {"miss": "Edge mismatch", "unconfirmed": "Pads not loaded"}.get(
                result, "Placement expired"
            )
            self.note = f"{reason} · L/R {detail} · withdrew"
            return last
        self.started = True
        if label == "placed":
            self.stage = "placed"
            self.token = secrets.token_hex(12)
            self.deadline = now + 3.0
            self.note = (
                "Checking support"
                if self.film
                else "Claws placed · 3 s to climb before withdrawal"
            )
            return last
        if label in ("No match • lift away", "Lift off", "Return to stance"):
            self.stage = "withdrawing"
        self.note = label
        return a

    def climb(self, last, q, pitch, err):
        if self.bridge < 32:
            self.bridge += 1
            return self.start + (P[154] - self.start) * (self.bridge / 32)
        i = self.i
        if 282 <= i <= 317:
            self.peak = max(self.peak, pitch)
            self.hips += int(min(err[0], -err[11]) > 0.09)
        if 318 <= i <= 364:
            self.level = self.level + 1 if abs(pitch) < 8 else 0
        if i == 364:
            if self.level < 4 and self.wait < 20:
                self.wait += 1
                return last
            if self.level < 4 or self.peak < 32 or self.hips < 3:
                raise Missed("support not confirmed")
        if 402 <= i <= 404:
            self.pull = max(self.pull, pitch)
        if i == 415 and self.pull > 10 and not self.extra:
            if self.retries >= 3:
                raise Missed("pull did not settle")
            self.retries += 1
            self.pull = 0
            self.extra = list(
                np.linspace(shape_transfer(414, P[414].copy()), P[364], 18)[1:]
            )
        if self.extra:
            a = self.extra.pop(0)
            if not self.extra:
                self.i = 365
            return a
        if i == 468 and min(-err[4], err[15]) < 0.025:
            raise Missed("rear support missing")
        if i == 342 and not self.over:
            if self.rest >= 32:
                raise Missed("pivot not confirmed")
            self.rest += 1
            i = 341
        a = P[i].copy()
        if 329 <= i < 342:
            if (
                self.unload is None
                and pitch < 44
                and max(abs(err[0]), abs(err[11])) > 0.07
            ):
                self.unload = i
            if self.unload is not None:
                scale = 0.9 * min(1, (i - self.unload + 1) / 6, (342 - i) / 4)
                for j in (0, 11):
                    delta = a[j] - q[j]
                    a[j] -= scale * (delta - np.clip(delta, -0.025, 0.025))
            self.ready = self.ready + 1 if abs(pitch) < 5 else 0
            if self.ready >= 3:
                self.over = True
                i = 342
                a = P[i].copy()
        if 285 <= i <= 328:
            residual(i, a, q, pitch)
        shape_transfer(i, a)
        if i == 588:
            if abs(pitch) > 4:
                raise Missed("stance not level")
            self.stage = "finished"
            self.note = "Climb ended · check footing"
        self.i = i + 1
        return a
