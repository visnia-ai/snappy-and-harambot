"""One array interface for the environment, over numpy (the CPU backend) or torch (MuJoCo Warp's device).

The environment's observations, rewards, commands and resets are written once against this interface (`Env.xp`).
On the CPU backend the arrays are numpy arrays on the host, as they always were; on the GPU backend they are torch
tensors on the device, zero-copy views of MuJoCo Warp's state, so a control step never copies the batch to the host
and back. Masks stand in for index lists (a reset is `where(done, fresh, old)`), so nothing here makes the host wait
for the device; the few places that need a number on the host (statistics, once per training iteration) ask for it
with `host`. Constants the step uses are made into device arrays once, up front: a Python number is fine in an
expression, but an array made from host data inside the step would cost a copy to the device, and a wait, each time.
"""

from __future__ import annotations

import numpy as np


class NumpyXP:
    """numpy, float64, with numpy's random generator."""

    name = "numpy"
    device = "cpu"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.float = np.float64

    # ---------------------------------------------------------------- arrays
    def asarray(self, x, dtype=None):
        if dtype is None:
            dtype = None if np.asarray(x).dtype.kind in "biu" else self.float
        return np.asarray(x, dtype=dtype)

    def index(self, x):
        return np.asarray(x, dtype=np.int64)

    def zeros(self, shape, dtype=None):
        return np.zeros(shape, dtype or self.float)

    def ones(self, shape, dtype=None):
        return np.ones(shape, dtype or self.float)

    def full(self, shape, value, dtype=None):
        return np.full(shape, value, dtype or self.float)

    def bools(self, shape, value=False):
        return np.full(shape, value, bool)

    def ints(self, shape, value=0):
        return np.full(shape, value, np.int64)

    def arange(self, n):
        return np.arange(n)

    def copy(self, x):
        return np.array(x, copy=True)

    def host(self, x):
        return np.asarray(x)

    def any_host(self, mask) -> bool:
        """Whether any is set, when that only saves work: numpy answers on the host at no cost."""
        return bool(np.any(mask))

    def tile(self, x, n):
        return np.tile(np.asarray(x, self.float), (n, 1))

    # ---------------------------------------------------------------- math (numpy's own)
    def exp(self, x):
        return np.exp(x)

    def abs(self, x):
        return np.abs(x)

    def sqrt(self, x):
        return np.sqrt(x)

    def sin(self, x):
        return np.sin(x)

    def cos(self, x):
        return np.cos(x)

    def arctan2(self, y, x):
        return np.arctan2(y, x)

    def isfinite(self, x):
        return np.isfinite(x)

    def where(self, c, a, b):
        return np.where(c, a, b)

    def clip(self, x, lo, hi):
        return np.clip(x, lo, hi)

    def maximum(self, a, b):
        return np.maximum(a, b)

    def minimum(self, a, b):
        return np.minimum(a, b)

    def stack(self, xs, axis=0):
        return np.stack(list(xs), axis)

    def concatenate(self, xs, axis=0):
        return np.concatenate(list(xs), axis)

    def norm(self, x, axis):
        return np.linalg.norm(x, axis=axis)

    def float_(self, x):
        return np.asarray(x, self.float)

    def to_int(self, x):
        return np.asarray(x).astype(np.int64)

    def amax(self, x, axis):
        return np.max(x, axis)

    def nan_to_num(self, x):
        return np.nan_to_num(x)

    def one_hot(self, idx, n):
        return np.eye(n)[idx]

    def scalar(self):
        return np.zeros((), self.float)

    # ---------------------------------------------------------------- random numbers
    def uniform(self, lo, hi, shape):
        return self.rng.uniform(lo, hi, shape)

    def random(self, shape):
        return self.rng.random(shape)

    def normal(self, shape):
        return self.rng.normal(0.0, 1.0, shape)

    def integers(self, n, shape):
        """Uniform integers in [0, n); n may be an array broadcast against shape."""
        return self.rng.integers(0, n, shape)

    def categorical(self, p, size):
        """`size` draws of an index with probabilities proportional to p."""
        p = np.asarray(p, float)
        return self.rng.choice(len(p), size, p=p / p.sum())

    # ---------------------------------------------------------------- in place, under a mask
    def put(self, dst, mask, value):
        """dst[mask] = value, in place; value is a scalar or an array the shape of dst."""
        if np.ndim(value) == 0:
            dst[mask] = value
        else:
            dst[mask] = np.broadcast_to(value, dst.shape)[mask]


class TorchXP:
    """torch on a device (float32), with a torch generator on the same device: nothing leaves the device."""

    name = "torch"

    def __init__(self, device="cpu", seed: int = 0):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        self.float = torch.float32

    # ---------------------------------------------------------------- arrays
    def asarray(self, x, dtype=None):
        t = self.torch
        if isinstance(x, t.Tensor):
            out = x.to(self.device)
            if dtype is not None:
                return out.to(dtype)
            return out.to(self.float) if out.is_floating_point() else out
        a = np.asarray(x)
        if dtype is None:
            dtype = t.bool if a.dtype == bool else (t.int64 if a.dtype.kind in "iu" else self.float)
        return t.as_tensor(a, dtype=dtype, device=self.device)

    def index(self, x):
        return self.torch.as_tensor(np.asarray(x, dtype=np.int64), device=self.device)

    def zeros(self, shape, dtype=None):
        return self.torch.zeros(_shape(shape), dtype=dtype or self.float, device=self.device)

    def ones(self, shape, dtype=None):
        return self.torch.ones(_shape(shape), dtype=dtype or self.float, device=self.device)

    def full(self, shape, value, dtype=None):
        return self.torch.full(_shape(shape), value, dtype=dtype or self.float, device=self.device)

    def bools(self, shape, value=False):
        return self.torch.full(_shape(shape), bool(value), dtype=self.torch.bool, device=self.device)

    def ints(self, shape, value=0):
        return self.torch.full(_shape(shape), int(value), dtype=self.torch.int64, device=self.device)

    def arange(self, n):
        return self.torch.arange(n, device=self.device)

    def copy(self, x):
        return x.clone()

    def host(self, x):
        return x.detach().cpu().numpy() if isinstance(x, self.torch.Tensor) else np.asarray(x)

    def any_host(self, mask) -> bool:
        return True                     # asking would make the host wait for the device: do the work regardless

    def tile(self, x, n):
        x = self.asarray(x)
        return x.unsqueeze(0).repeat(n, *([1] * x.dim()))

    # ---------------------------------------------------------------- math
    def exp(self, x):
        return self.torch.exp(x)

    def abs(self, x):
        return self.torch.abs(x)

    def sqrt(self, x):
        return self.torch.sqrt(x)

    def sin(self, x):
        return self.torch.sin(x)

    def cos(self, x):
        return self.torch.cos(x)

    def arctan2(self, y, x):
        return self.torch.atan2(y, x)

    def isfinite(self, x):
        return self.torch.isfinite(x)

    def _t(self, x, like):
        """A tensor for an array argument. A Python number stays one: torch takes it as a kernel argument, where a
        tensor made from it would cost a copy to the device, and a wait, every call."""
        if isinstance(x, self.torch.Tensor) or np.ndim(x) == 0:
            return x
        return self.torch.as_tensor(np.asarray(x), dtype=like.dtype if like.is_floating_point() else self.float,
                                    device=self.device)

    def where(self, c, a, b):
        t = self.torch
        if isinstance(a, np.ndarray):
            a = self.asarray(a)
        if isinstance(b, np.ndarray):
            b = self.asarray(b)
        if isinstance(a, t.Tensor) and isinstance(b, t.Tensor) and a.dtype != b.dtype:
            dtype = t.promote_types(a.dtype, b.dtype)
            a, b = a.to(dtype), b.to(dtype)
        if not isinstance(a, t.Tensor) and not isinstance(b, t.Tensor):
            floaty = isinstance(a, float) or isinstance(b, float)
            a = t.full_like(c, a, dtype=self.float if floaty else t.int64)
        return t.where(c, a, b)

    def clip(self, x, lo, hi):
        t = self.torch
        if np.ndim(lo) == 0 and np.ndim(hi) == 0 and not isinstance(lo, t.Tensor) and not isinstance(hi, t.Tensor):
            return t.clamp(x, lo, hi)
        return t.minimum(t.maximum(x, self._t(lo, x)), self._t(hi, x))

    def maximum(self, a, b):
        t = self.torch
        if not isinstance(b, t.Tensor):
            return t.clamp(a, min=b)
        if not isinstance(a, t.Tensor):
            return t.clamp(b, min=a)
        return t.maximum(a, b)

    def minimum(self, a, b):
        t = self.torch
        if not isinstance(b, t.Tensor):
            return t.clamp(a, max=b)
        if not isinstance(a, t.Tensor):
            return t.clamp(b, max=a)
        return t.minimum(a, b)

    def stack(self, xs, axis=0):
        return self.torch.stack(list(xs), axis)

    def concatenate(self, xs, axis=0):
        return self.torch.cat(list(xs), axis)

    def norm(self, x, axis):
        return self.torch.linalg.norm(x, dim=axis)

    def float_(self, x):
        return x.to(self.float)

    def to_int(self, x):
        return x.long()

    def amax(self, x, axis):
        return self.torch.amax(x, axis)

    def nan_to_num(self, x):
        return self.torch.nan_to_num(x)

    def one_hot(self, idx, n):
        return self.torch.nn.functional.one_hot(idx, n).to(self.float)

    def scalar(self):
        return self.torch.zeros((), dtype=self.float, device=self.device)

    # ---------------------------------------------------------------- random numbers
    def uniform(self, lo, hi, shape):
        r = self.torch.rand(_shape(shape), generator=self.gen, device=self.device, dtype=self.float)
        lo, hi = self._t(lo, r), self._t(hi, r)
        return r * (hi - lo) + lo

    def random(self, shape):
        return self.torch.rand(_shape(shape), generator=self.gen, device=self.device, dtype=self.float)

    def normal(self, shape):
        return self.torch.randn(_shape(shape), generator=self.gen, device=self.device, dtype=self.float)

    def integers(self, n, shape):
        t = self.torch
        r = t.rand(_shape(shape), generator=self.gen, device=self.device, dtype=t.float64)
        if isinstance(n, t.Tensor):
            return t.minimum((r * n.to(t.float64)).long(), n.long() - 1)
        return (r * float(n)).long().clamp(max=int(n) - 1)

    def categorical(self, p, size):
        t = self.torch
        p = p / p.sum() if isinstance(p, t.Tensor) else self.asarray(np.asarray(p, float) / np.sum(p))
        return t.multinomial(p, int(size), replacement=True, generator=self.gen)

    # ---------------------------------------------------------------- in place, under a mask
    def put(self, dst, mask, value):
        """dst[mask] = value, in place, without asking the device how many are set."""
        t = self.torch
        m = mask
        while m.dim() < dst.dim():
            m = m.unsqueeze(-1)
        if not isinstance(value, t.Tensor):
            if np.ndim(value) == 0:
                dst.masked_fill_(m, value)
                return
            value = t.as_tensor(np.asarray(value), dtype=dst.dtype, device=self.device)
        dst.copy_(t.where(m, value.to(dst.dtype), dst))


def _shape(shape):
    return (shape,) if isinstance(shape, int) else tuple(shape)
