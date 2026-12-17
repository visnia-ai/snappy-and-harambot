"""Cut a stretch out of one of crab-hd1910-hang's reference motions (2026-10-22, the user on the barrel roll: "looks
almost perfect as is, just the pause in the first bent over the shoulder position needs to be shorter"). The frames
from t0 to t1 are dropped and the rest closes up; the base's x-y after the cut is shifted by what it moved during the
cut, so the path stays continuous (the joints and the body's height and attitude are where they were: cut only where
the robot holds still). Both copies are written, each from its own source and keeping its stamps: out/ (the live
model's) and the bundle's (the frozen model's).

    .venv/bin/python robots/crab-hd1910-hang/analysis/trim_reference.py SOURCE NAME t0 t1
        -> out/NAME_reference.npz and gym/bundles/crab-hd1910-hang/NAME_reference.npz
    (barrel_roll2: barrel_roll barrel_roll2 1.15 1.45, the lean held at a 41 deg roll from 1.0 to 1.5 s cut to 0.2 s)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
BASE = 0                       # the free joint's qpos address (the base is the model's first joint)


def main(source, name, t0, t1):
    for folder in (HERE / "out", REPO / "gym" / "bundles" / "crab-hd1910-hang"):
        with np.load(folder / f"{source}_reference.npz") as z:
            fields = {k: z[k] for k in z.files}
        q, dt = fields["qpos"], float(fields["dt"])
        k0, k1 = int(round(t0 / dt)), int(round(t1 / dt))
        jump = np.abs(q[k1, BASE + 7:] - q[k0 - 1, BASE + 7:]).max()
        out = np.concatenate([q[:k0], q[k1:]]).copy()
        out[k0:, BASE:BASE + 2] += q[k0 - 1, BASE:BASE + 2] - q[k1, BASE:BASE + 2]
        fields["qpos"] = out
        np.savez(folder / f"{name}_reference.npz", **fields)
        print(f"{folder / f'{name}_reference.npz'}: {len(q)} -> {len(out)} frames ({(k1 - k0) * dt:.2f} s cut; "
              f"the joints jump {jump:.3f} rad at most across it), stamped {fields['mjcf_sha256']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], float(a[2]), float(a[3]))
