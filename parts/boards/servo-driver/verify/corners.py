"""The simulations of verify/sim.py again, with every part at the ends of its tolerance instead of its nominal value:
the power switch, the 5 V ideal diode and the bus's direction signal. Run from the repository root (about 5 minutes):

    .venv/bin/python parts/boards/servo-driver/verify/corners.py

For each circuit: each value alone at its low and its high end (which way it pushes each result), then all values
together at the ends that push a result the wrong way (the "stack": every part bad at once, which no real board
is), then 200 boards drawn at random inside the ranges. Each result has a limit with its reason; the stack is what
is judged. Before any of it, each circuit is given a known error that its limits must catch. Writes
verify/out/corners.json and exits 1 if a stack breaks a limit.

The ranges are the makers' figures where the datasheets give them and estimates where they do not: each says which.
The models are still fits (sim.py), so these are estimates of the spread, not measurements.
"""
import json
import os
import sys

import numpy as np

import sim
import spice

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
N_RANDOM = 200
RNG = np.random.default_rng(20261208)

T_BODY = 45.0            # inside Snappy's body, as verify/pdn.py takes it
TJ_MAX = 150.0           # AO4447A, absolute maximum junction temperature
# The junction before the switch is opened on stalled servos (all estimates, each stated):
#   after walking: the FETs' pads under 10 K above the body's air at 2.5 A (VERIFICATION.md, section 4)
T_WALK = T_BODY + 10.0
#   after ten seconds of all six servos stalled, from walking: 12.6 A in 8.2 mohm at 25 C, about 10.5 mohm hot, is
#   1.3 to 1.7 W a FET, and AOS gives 31 (typical) to 40 K/W junction to air over ten seconds on its test board
T_STALL = (T_WALK + 1.3 * 31.0, T_WALK + 1.7 * 40.0)

# name: (low, nominal, high, where the range comes from)
SWITCH = {
    "vto": (1.05, 1.7, 2.35, "FET threshold, V: AOS 1.2 / 1.7 / 2.2 at 25 C, 0.15 V more each way for -10 to 60 C (estimate)"),
    "kp": (40.0, 57.0, 75.0, "FET gain, A/V2: 57 fits 6.3 mohm at -4.5 V; 40 is 10.5 mohm (maximum, hot) at the highest threshold; 75 an estimate of a strong part"),
    "cg": (0.7, 1.0, 1.3, "the FETs' gate capacitances, x nominal: estimate of their spread"),
    "c1": (0.83, 1.0, 1.17, "C1 22 nF X7R, x nominal: 10 % tolerance and 7 % for -10 to 60 C (estimate)"),
    "c2": (0.83, 1.0, 1.17, "C2 220 nF X7R, x nominal: the same"),
    "c2bias": (0.8, 1.0, 1.0, "C2 while the switch is on, x: X7R loses capacitance with the 5 to 7 V across it (estimate; its rated voltage was not looked up)"),
    "r1": (0.99, 1.0, 1.01, "R1 220k, x nominal: 1 %"),
    "r2": (0.99, 1.0, 1.01, "R2 47k, x nominal: 1 %"),
    "vbat": (6.0, 8.4, 8.4, "pack, V: empty to full"),
    "rbat": (0.02, 0.06, 0.15, "pack and its leads, ohm: assumed (a bench supply to a tired pack)"),
    "cservo": (1e-9, 2200e-6, 4700e-6, "capacitance inside the servos on the rail, F: assumed (none to twice the nominal guess)"),
}
TXEN = {
    "v33": (3.23, 3.3, 3.37, "the board's 3.3 V: XC6206, 2 %"),
    "vhigh": (3.13, 3.3, 3.47, "the Pi's high level, V: its own 3.3 V rail, 5 %"),
    "rtx": (20.0, 30.0, 50.0, "the Pi's pin, ohm: estimate"),
    "edge": (2e-9, 5e-9, 10e-9, "the Pi's edge, s: estimate"),
    "r3": (9.9e3, 10e3, 10.1e3, "R3 10k: 1 %"),
    "r4": (9.9e3, 10e3, 10.1e3, "R4 10k: 1 %"),
    "r5": (19.8e3, 20e3, 20.2e3, "R5 20k: 1 %"),
    "cl": (8e-12, 12e-12, 20e-12, "capacitance on TXEN, F: two enable pins and the trace (estimate)"),
    "bf": (100.0, 180.7, 300.0, "Q5's gain: the MMBT3906's range at 10 mA"),
    "tr": (16.7e-9, 33.42e-9, 66.8e-9, "Q5's stored charge (the model's reverse transit time): half to double, an estimate; no maker states it for this drive"),
    "temp": (-10.0, 27.0, 60.0, "temperature, C"),
}
DIODE = {
    "vbuck": (4.94, 5.10, 5.26, "the buck's output, V: the first review's tolerance stack"),
    "mismatch": (0.46, 1.0, 2.16, "Q6 against Q4, x saturation current: 20 mV either way (two parts from one reel, not a matched pair)"),
    "r13": (0.99, 1.0, 1.01, "R13 10k, x nominal: 1 %"),
    "r14": (0.99, 1.0, 1.01, "R14 47k, x nominal: 1 %"),
    "vto": (1.05, 1.7, 2.35, "Q3's threshold, V: as the switch's FETs"),
    "kp": (40.0, 57.0, 75.0, "Q3's gain, A/V2: as the switch's FETs"),
    "temp": (-10.0, 27.0, 60.0, "temperature, C"),
    "usb": (4.75, 5.25, 5.25, "the Pi's 5 V while it is on USB, V: USB's own limits"),
}


def run(net, vec, tstop):
    """A simulation that stops early would give results that look better than they are: refuse it."""
    r = spice.run(net, vec)
    if r["time"][-1] < 0.999 * tstop:
        raise RuntimeError(f"the simulation stopped at {r['time'][-1]:.3g} s of {tstop} s")
    return r


def swap(net, old, new):
    assert net.count(old) == 1, f"sim.py's netlist no longer holds {old!r}"
    return net.replace(old, new)


# ---------------------------------------------------------------- the power switch

def switch_net(p, vbat, ctl, load, c2bias, tstop):
    net = sim.switch_netlist(vbat, ctl, load, c_servo=p["cservo"], c1=22e-9 * p["c1"],
                             c2=220e-9 * p["c2"] * (p["c2bias"] if c2bias else 1.0), tstop=tstop)
    net = swap(net, ".model PFET PMOS (LEVEL=1 VTO=-1.7 KP=57 LAMBDA=0.02)",
               f".model PFET PMOS (LEVEL=1 VTO={-p['vto']} KP={p['kp']} LAMBDA=0.02)")
    for name, node in (("CGS1", "gate fets 5n"), ("CGS2", "gate fets 5n")):
        net = swap(net, f"{name} {node}", f"{name} gate fets {5e-9 * p['cg']}")
    net = swap(net, "CGD1 gate vin 0.8n", f"CGD1 gate vin {0.8e-9 * p['cg']}")
    net = swap(net, "CGD2 gate vswx 0.8n", f"CGD2 gate vswx {0.8e-9 * p['cg']}")
    net = swap(net, "R1 fets gate 220k", f"R1 fets gate {220e3 * p['r1']}")
    net = swap(net, "R2 gate swa 47k", f"R2 gate swa {47e3 * p['r2']}")
    return swap(net, "RBAT bat b1 0.06", f"RBAT bat b1 {p['rbat']}")


def switch_case(p):
    vec = ["v(vin)", "v(fets)", "v(gate)", "v(vsw)", "i(vq2)", "i(vbat)"]
    off = "PWL(0 0 1 0)"
    v = p["vbat"]
    # on at 5 ms; all six servos stalled (0.65 ohm: 12.6 A at 8.4 V) from 60 ms; off at 80 ms
    r = run(switch_net(p, f"{v}", "PWL(0 0 5m 0 5.001m 1 80m 1 80.001m 0)",
                       (0.65, "PWL(0 0 60m 0 60.001m 1)"), True, 1.2), vec, 1.2)
    t = r["time"]
    start, stop = sim.analyse(r, 5e-3, 55e-3), sim.analyse(r, 80e-3, 1.2)
    out = {"start: inrush, A": float((-r["i(vbat)"])[(t > 5e-3) & (t < 55e-3)].max()),
           "start: Q2 warms by, K": start["dtj_k"],
           "on: gate drive, V": float(-(r["v(gate)"] - r["v(fets)"])[np.searchsorted(t, 55e-3)]),
           "off under stall: Q2 takes, J": stop["energy_j"],
           "off under stall: Q2 warms by, K": stop["dtj_k"],
           "off under stall: rail left at the end, V": float(r["v(vsw)"][-1])}
    # the pack plugged in with the switch open: the rail must stay off (no C2 bias: the gate is at the sources)
    r = run(switch_net(p, f"PWL(0 0 1m 0 1.002m {v})", off, (1e6, off), False, 20e-3), vec, 20e-3)
    out["plug in, switch open: rail reaches, V"] = float(r["v(vsw)"].max())
    out["plug in, switch open: gate kick, V"] = float(-(r["v(gate)"] - r["v(fets)"]).min())
    return out


SWITCH_LIMITS = {   # result: (the worse direction, the limit, why)
    "start: inrush, A": ("high", 74.0, "the AO4447A's pulsed current (what the pack's protection allows is not published)"),
    "start: Q2 warms by, K": ("high", TJ_MAX - T_BODY, f"{TJ_MAX:.0f} C from the body's {T_BODY:.0f} C"),
    "on: gate drive, V": ("low", 4.5, "the gate voltage the maker states the on-resistance at"),
    "off under stall: Q2 warms by, K": ("high", TJ_MAX - T_WALK, f"{TJ_MAX:.0f} C from {T_WALK:.0f} C: the switch opened as the servos stall, after walking"),
    "off under stall: rail left at the end, V": ("high", 0.5, "the rail is off 1.1 s after the switch opens"),
    "plug in, switch open: rail reaches, V": ("high", 0.5, "the rail stays off"),
}


# ---------------------------------------------------------------- the bus's direction signal

def txen_case(p):
    """Two patterns, each followed by 5 us of idle line so the release can be timed to its end: one low bit, and
    nine (a start bit and a byte of zeros), after which the transistor has been on longest."""
    out = {}
    for name, low in (("one low bit", 1e-6), ("nine low bits", 9e-6)):
        k = None
        for nudge in (1.0, 1.003, 0.997, 1.01):       # ngspice now and then cannot step over an edge: move it a hair
            try:                                      # the first low bit: the line has been idle before it
                k = {x.split(" ")[0]: v for x, v in sim.txen(**{**p, "edge": p["edge"] * nudge}, low=low, period=low + 6e-6, bit=0).items()}
                break
            except RuntimeError:
                continue
        if k is None:
            raise RuntimeError(f"the direction signal's simulation did not finish for {p}")
        if low == 1e-6:
            out["enable, ns"] = k["enable_ns"]
        out[f"hold after {name}, ns"] = k["hold_ns"]
        out[f"release after {name}, ns"] = k["release_ns"]
    return out


TXEN_LIMITS = {
    "enable, ns": ("high", 200.0, "the driver is on well before the middle of the start bit (500 ns), where the servo samples it"),
    "hold after one low bit, ns": ("low", 60.0, "the driver stays on for twice the 30 ns the bus takes to rise, so it drives the rising edge"),
    "release after one low bit, ns": ("high", 1000.0, "the driver is off before the stop bit ends, so no reply can meet it however soon the servo answers"),
    "release after nine low bits, ns": ("high", 1000.0, "the same, after a byte of zeros"),
}


# ---------------------------------------------------------------- the 5 V ideal diode

def diode_net(p, vbuck, iload, usb, direct=False, tstop=40e-3):
    net = sim.diode_netlist(vbuck, iload, usb, p["mismatch"], tstop=tstop)
    net = swap(net, ".model PFET PMOS (LEVEL=1 VTO=-1.7 KP=57 LAMBDA=0.02)",
               f".model PFET PMOS (LEVEL=1 VTO={-p['vto']} KP={p['kp']} LAMBDA=0.02)")
    net = swap(net, "R13 bias 0 10k", f"R13 bias 0 {10e3 * p['r13']}")
    net = swap(net, "R14 g5 0 47k", f"R14 g5 0 {47e3 * p['r14']}")
    net = swap(net, ".options reltol=1e-3 abstol=1e-9 vntol=1e-6 method=gear",
               f".options reltol=1e-3 abstol=1e-9 vntol=1e-6 method=gear temp={p['temp']}")
    if direct:                                       # a Pi whose USB socket feeds its 5 V pins with no diode between
        net = swap(net, "DUSB usw v5x DBODY", "RDIRECT usw v5x 1m")
    return net


def diode_case(p):
    vec = ["v(vb)", "v(v5)", "v(g5)", "v(bias)", "i(vib)"]
    r = run(diode_net(p, f"PWL(0 0 2m {p['vbuck']})", "PWL(0 0 10m 0 12m 3)", "0"), vec, 40e-3)
    out = {"lost at 3 A, mV": float((r["v(vb)"] - r["v(v5)"])[-1] * 1e3)}
    r = run(diode_net(p, "0", "0", f"PWL(0 0 2m {p['usb']})", direct=True), vec, 40e-3)
    out["Pi on USB, board off: into the board, mA"] = float(-r["i(vib)"][-1] * 1e3)
    out["Pi on USB, board off: Q4 base-emitter in reverse, V"] = float((r["v(bias)"] - r["v(vb)"])[-1])
    return out


DIODE_LIMITS = {
    "lost at 3 A, mV": ("high", 100.0, "the Pi's 4.75 V from the buck's least 4.94 V leaves 190 mV for the diode and the harness: half for each"),
    "Pi on USB, board off: into the board, mA": ("high", 1.0, "a Pi on USB must not feed the board"),
    "Pi on USB, board off: Q4 base-emitter in reverse, V": ("high", 5.0, "the MMBT3906's absolute maximum"),
}


# ---------------------------------------------------------------- the sweep

def nominal(ranges):
    return {k: v[1] for k, v in ranges.items()}


def worse(a, b, direction):
    return a > b if direction == "high" else a < b


def breaks(value, direction, limit):
    return value > limit if direction == "high" else value < limit


def sweep(name, ranges, case, limits, n_random=N_RANDOM):
    nom = case(nominal(ranges))
    one = {}                                          # each value alone at each end
    for k, (lo, _, hi, _) in ranges.items():
        for end, val in (("low", lo), ("high", hi)):
            if val != ranges[k][1]:
                one[(k, end)] = case({**nominal(ranges), k: val})
    res = {}
    for m, (direction, limit, why) in limits.items():
        pick = {}                                     # the end of each value that pushes this result the wrong way
        for k in ranges:
            ends = {e: one[(k, e)][m] for e in ("low", "high") if (k, e) in one}
            e = (max if direction == "high" else min)(ends, key=ends.get)
            pick[k] = ranges[k][0 if e == "low" else 2] if worse(ends[e], nom[m], direction) else ranges[k][1]
        stack = case(pick)[m]
        alone = (max if direction == "high" else min)(one.items(), key=lambda kv: kv[1][m])
        res[m] = {"nominal": nom[m], "worst of one value alone": alone[1][m], "that value": f"{alone[0][0]} {alone[0][1]}",
                  "stack": stack, "stack is": {k: v for k, v in pick.items() if v != ranges[k][1]},
                  "limit": limit, "worse when": direction, "why": why, "stack passes": not breaks(stack, direction, limit)}
    draws = []
    for _ in range(n_random):
        draws.append(case({k: (v[1] if v[0] == v[2] else float(RNG.uniform(v[0], v[2]))) for k, v in ranges.items()}))
    for m, (direction, limit, _) in limits.items():
        vals = np.array([d[m] for d in draws])
        res[m]["random boards"] = {"n": n_random, "least": float(vals.min()), "most": float(vals.max()),
                                   "break the limit": int(sum(breaks(v, direction, limit) for v in vals))}
    extra = {m: {"nominal": nom[m], "least of the random boards": float(min(d[m] for d in draws)),
                 "most of the random boards": float(max(d[m] for d in draws))} for m in nom if m not in limits}
    return {"ranges": {k: {"low": v[0], "nominal": v[1], "high": v[2], "from": v[3]} for k, v in ranges.items()},
            "results": res, "not judged": extra}


def selftest():
    """Each circuit with a known error: its limits must catch it."""
    found = {}
    first = switch_case(nominal(SWITCH) | {"c1": 100 / 22, "c2": 1000 / 220})   # r1's first values: 2.4 J at switch-off
    m = "off under stall: Q2 warms by, K"
    found["switch with the first design's C1 100 nF, C2 1 uF"] = (first[m], breaks(first[m], *SWITCH_LIMITS[m][:2]))
    slow = txen_case(nominal(TXEN) | {"r5": 200e3})                             # ten times the pull-down
    m = "release after one low bit, ns"
    found["direction signal with R5 200k"] = (slow[m], breaks(slow[m], *TXEN_LIMITS[m][:2]))
    off = diode_case(nominal(DIODE) | {"mismatch": 10.0})                       # Q6 60 mV low
    found["ideal diode with Q6 60 mV low"] = (off["lost at 3 A, mV"], breaks(off["lost at 3 A, mV"], *DIODE_LIMITS["lost at 3 A, mV"][:2]))
    return found


def main():
    st = selftest()
    for k, (v, hit) in st.items():
        print(f"known error, {k}: {v:.4g} -> {'found' if hit else 'NOT FOUND'}")
    if not all(hit for _, hit in st.values()):
        print("a known error was not found: the limits are not to be trusted")
        return 1
    res = {"known errors": {k: {"value": v, "found": hit} for k, (v, hit) in st.items()},
           "power switch": sweep("power switch", SWITCH, switch_case, SWITCH_LIMITS),
           "direction signal": sweep("direction signal", TXEN, txen_case, TXEN_LIMITS),
           "ideal diode": sweep("ideal diode", DIODE, diode_case, DIODE_LIMITS)}
    # the switch opened on servos that have been stalled for ten seconds: the junction starts hot (estimates above)
    m = res["power switch"]["results"]["off under stall: Q2 warms by, K"]
    res["switch opened after ten seconds of stall"] = {
        "junction before, C (typical to worst, estimates)": list(T_STALL),
        "junction at the end, C: nominal pulse": [T_STALL[0] + m["nominal"], T_STALL[1] + m["nominal"]],
        "junction at the end, C: the stack's pulse": [T_STALL[0] + m["stack"], T_STALL[1] + m["stack"]],
        "limit, C": TJ_MAX}
    json.dump(res, open(os.path.join(OUT, "corners.json"), "w"), indent=1)
    bad = 0
    for c in ("power switch", "direction signal", "ideal diode"):
        print(f"\n{c}")
        for m, r in res[c]["results"].items():
            rb = r["random boards"]
            bad += not r["stack passes"]
            print(f"  {'ok  ' if r['stack passes'] else 'FAIL'} {m}: nominal {r['nominal']:.4g}; one value alone "
                  f"{r['worst of one value alone']:.4g} ({r['that value']}); stack {r['stack']:.4g}; random "
                  f"{rb['least']:.4g} to {rb['most']:.4g}, {rb['break the limit']} of {rb['n']} over; limit {r['limit']:.4g}")
        for m, r in res[c]["not judged"].items():
            print(f"       {m}: nominal {r['nominal']:.4g}; random {r['least of the random boards']:.4g} to {r['most of the random boards']:.4g}")
    h = res["switch opened after ten seconds of stall"]
    print("\nswitch opened after ten seconds of stall: junction before", [round(x) for x in h["junction before, C (typical to worst, estimates)"]],
          "C; at the end", [round(x) for x in h["junction at the end, C: nominal pulse"]], "C with the nominal pulse,",
          [round(x) for x in h["junction at the end, C: the stack's pulse"]], "C with the stack's; limit", TJ_MAX)
    print(f"\n{bad} limits broken by a stack")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
