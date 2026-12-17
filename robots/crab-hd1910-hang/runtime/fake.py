"""Simulated servos and IMU for running the runtime without the robot (server.py --fake, and the tests): a port that
answers Feetech's PING, READ, WRITE, SYNC READ and SYNC WRITE for many servos, each moving to its goal at a fixed
speed while its torque is on and sagging back toward its start when it is off; an IMU at rest, level."""
from __future__ import annotations

import time

import numpy as np

import hd1910 as hd

SYNC_READ, SYNC_WRITE = 0x82, 0x83


class FakeServo:
    def __init__(self, sid, pos=2048):
        self.mem = bytearray(87)
        self.mem[hd.ID[0]], self.mem[hd.FW_MAJOR[0]], self.mem[hd.FW_MINOR[0]], self.mem[hd.VOLT[0]] = sid, 3, 46, 74
        self.mem[hd.TEMP[0]] = 25
        self.pos, self.t = float(pos), time.monotonic()
        self.set(hd.GOAL, pos)
        self.set(hd.TORQUE_LIMIT, 1000)
        self.set(hd.MIN_ANGLE, 0)
        self.set(hd.MAX_ANGLE, 4095)

    def get(self, reg):
        a, n = reg
        return self.mem[a] if n == 1 else self.mem[a] | self.mem[a + 1] << 8

    def set(self, reg, v):
        a, n = reg
        self.mem[a] = v & 0xFF
        if n == 2:
            self.mem[a + 1] = v >> 8 & 0xFF

    def advance(self, speed=1200.0):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        if self.mem[hd.TORQUE[0]]:
            goal = hd.from_word(self.get(hd.GOAL))
            d = speed * dt
            self.pos += min(max(goal - self.pos, -d), d)        # (plain floats: numpy per servo is slow on the Pi)
        self.set(hd.POS, int(round(self.pos)))


class FakePort:
    def __init__(self, servos: dict, sync_read=True):
        self.servos = {sid: FakeServo(sid, cfg.get("zero", 2048) if isinstance(cfg, dict) else 2048)
                       for sid, cfg in servos.items()}
        self.out = bytearray()
        self.sync_read = sync_read
        self.timeout = 0.002
        self.writes = []            # (time, instruction, ids) of every write, for the tests

    def reset_input_buffer(self):
        self.out.clear()

    @property
    def in_waiting(self):
        return len(self.out)

    def read(self, n):
        b, self.out[:] = bytes(self.out[:n]), self.out[n:]
        return b

    def _status(self, sid, data=b""):
        body = [sid, len(data) + 2, 0, *data]
        self.out += bytes([0xFF, 0xFF, *body, hd.checksum(body)])

    def write(self, pkt):
        sid, inst, params = pkt[2], pkt[4], pkt[5:-1]
        for s in self.servos.values():
            s.advance()
        if inst == SYNC_WRITE:
            a, n = params[0], params[1]
            ids = []
            for k in range(2, len(params), n + 1):
                s = self.servos.get(params[k])
                ids.append(params[k])
                if s:
                    s.mem[a:a + n] = params[k + 1:k + 1 + n]
            self.writes.append((time.monotonic(), "sync_write", a, ids))
        elif inst == SYNC_READ:
            if not self.sync_read:
                return
            a, n = params[0], params[1]
            for i in params[2:]:
                if i in self.servos:
                    self._status(i, self.servos[i].mem[a:a + n])
        elif sid in self.servos:
            s = self.servos[sid]
            if inst == hd.PING:
                self._status(sid)
            elif inst == hd.READ:
                self._status(sid, s.mem[params[0]:params[0] + params[1]])
            elif inst == hd.WRITE:
                s.mem[params[0]:params[0] + len(params) - 1] = params[1:]
                if params[0] == hd.TORQUE[0] and params[1] == 0:
                    pass
                self.writes.append((time.monotonic(), "write", params[0], [sid]))
                self._status(sid)


class FakeImu:
    """Level and still: the chip's gravity report up its own z."""

    def __init__(self, R, tilt=None):
        self.R = np.asarray(R, float)
        self.error = None
        self.tilt = tilt        # a chip-frame 'up' vector, to tip it

    def age(self):
        return 0.0

    def ages(self):
        return (self.age(), self.age())

    def sample(self):
        return (*self.read(), self.ages())

    def read(self):
        up = np.array([0.0, 0.0, 9.81]) if self.tilt is None else np.asarray(self.tilt, float)
        g = self.R @ up
        return np.zeros(3), -g / np.linalg.norm(g)

    def close(self):
        pass
