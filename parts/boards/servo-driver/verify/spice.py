"""A minimal driver for ngspice as a library (the one KiCad ships), so the board's circuits can be simulated from
Python without installing anything: run(netlist_text, ["v(a)", "i(vsense)"]) -> {"time": array, "v(a)": array, ...}."""
import ctypes
import os
import tempfile

import numpy as np

LIB = "/Applications/KiCad/KiCad.app/Contents/Frameworks/libngspice.0.dylib"
_ng = None
_log = []
_keep = []


def _init():
    global _ng
    if _ng is not None:
        return _ng
    ng = ctypes.CDLL(LIB)
    SendChar = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
    SendStat = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
    Exit = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_bool, ctypes.c_int, ctypes.c_void_p)

    def on_char(s, i, p):
        _log.append(s.decode(errors="replace"))
        return 0

    def on_stat(s, i, p):
        return 0

    def on_exit(status, immediate, quit_, i, p):
        _log.append(f"ngspice exit {status}")
        return 0
    cbs = (SendChar(on_char), SendStat(on_stat), Exit(on_exit))
    _keep.extend(cbs)
    ng.ngSpice_Init(cbs[0], cbs[1], cbs[2], None, None, None, None)
    ng.ngSpice_Command.argtypes = [ctypes.c_char_p]
    _ng = ng
    return ng


def run(netlist, vectors, quiet=True):
    """Run a netlist that contains its own .tran line; return the named vectors on the simulation's own time steps."""
    ng = _init()
    del _log[:]
    d = tempfile.mkdtemp(prefix="ngspice-")
    cir, out = os.path.join(d, "c.cir"), os.path.join(d, "o.txt")
    with open(cir, "w") as f:
        f.write(netlist if netlist.rstrip().endswith(".end") else netlist + "\n.end\n")
    for cmd in ("destroy all", "remcirc", f"source {cir}", "run", "set wr_singlescale", "set wr_vecnames",
                f"wrdata {out} " + " ".join(vectors)):
        ng.ngSpice_Command(cmd.encode())
    errs = [m for m in _log if "rror" in m and "remcirc" not in m and "no circuit" not in m.lower()]
    if not os.path.exists(out):
        raise RuntimeError("ngspice wrote nothing:\n" + "\n".join(_log[-25:]))
    if errs and not quiet:
        print("\n".join(errs[:5]))
    names = open(out).readline().split()
    data = np.loadtxt(out, skiprows=1)
    return {n.lower(): data[:, i] for i, n in enumerate(names)}


if __name__ == "__main__":
    r = run("rc test\nv1 a 0 pulse(0 1 0 1u 1u 1 2)\nr1 a b 1k\nc1 b 0 1u\n.tran 10u 5m\n", ["v(b)"])
    t, v = r["time"], r["v(b)"]
    print("RC check: v(b) at 1 ms = %.4f (expect 0.632)" % np.interp(1e-3, t, v))
