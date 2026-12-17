"""SPICE checks of the three circuits on the board that a rule check cannot judge: the power switch (soft start,
switching off under stalled servos, plugging the pack in, a reversed pack), the 5 V ideal diode, and the bus's
direction signal. Run from the repository root:

    .venv/bin/python parts/boards/servo-driver/verify/sim.py

Writes verify/out/sim.json and plots. Models: the MOSFET is a level-1 fit to the AO4447A datasheet (threshold -1.7 V,
6.3 mohm at -4.5 V, about 5 nF gate, 0.8 nF gate-drain); the PNP is Fairchild's 2N3906 model. Loads are stated per
case. These are estimates of behaviour, not measurements.
"""
import json
import os

import numpy as np

import spice

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

MODELS = """
.model PFET PMOS (LEVEL=1 VTO=-1.7 KP=57 LAMBDA=0.02)
.model DBODY D (IS=1e-11 N=1.05 RS=5m)
.model D4148 D (IS=2.52n RS=0.568 N=1.752 CJO=4p M=0.4 TT=20n BV=100)
.model DZ12 D (IS=1e-14 BV=12 IBV=1m RS=5)
.model DTVS D (IS=1e-12 BV=10.5 IBV=1m RS=0.12)
.model SWM SW (RON=0.05 ROFF=200MEG VT=0.5 VH=0.1)
.model PNP3906 PNP (Is=1.41f Xti=3 Eg=1.11 Vaf=18.7 Bf=180.7 Ne=1.5 Ise=0 Ikf=80m Xtb=1.5 Br=4.977 Nc=2 Isc=0
+ Ikr=0 Rc=2.5 Cjc=9.728p Mjc=.5776 Vjc=.75 Fc=.5 Cje=8.063p Mje=.3677 Vje=.75 Tr=33.42n Tf=179.3p Itf=.4 Vtf=4
+ Xtf=6 Rb=10)
"""


def zth(t):
    """Junction temperature rise per watt for a single pulse of length t (SO-8 on this board): an estimate fitted to
    the two points the independent review read from AOS's curves (125 K at 65 W for 10 ms and at 22 W for 50 ms)."""
    return 1.9 * (max(t, 1e-4) / 10e-3) ** 0.68


VARIANTS = {"as built (C1 22 nF, C2 220 nF)": (22e-9, 220e-9), "C1 33 nF, C2 330 nF": (33e-9, 330e-9),
            "first design (C1 100 nF, C2 1 uF)": (100e-9, 1e-6)}


def switch_netlist(vbat, ctl, load, c_servo=2200e-6, c1=22e-9, c2=220e-9, tstop=0.1):
    """The power switch as drawn: R1 220k gate to sources, R2 47k gate to the switch, C1 gate to the rail (the
    soft start), C2 gate to sources."""
    miller = f"C1 gate vsw {c1}\nC2 fets gate {c2}\n"
    return f"""power switch
{MODELS}
VBAT bat 0 {vbat}
RBAT bat b1 0.06
LBAT b1 vin 300n
M1 vin gate fets fets PFET
DB1 vin fets DBODY
CGS1 gate fets 5n
CGD1 gate vin 0.8n
VQ2 vswx vsw 0
M2 vswx gate fets fets PFET
DB2 vswx fets DBODY
CGS2 gate fets 5n
CGD2 gate vswx 0.8n
R1 fets gate 220k
R2 gate swa 47k
S1 swa 0 ctl 0 SWM
VCTL ctl 0 {ctl}
{miller}
CB vsw nb 810u
RB nb 0 7m
CS vsw ns {c_servo}
RS ns 0 50m
D1 0 vsw DTVS
RLEAK vsw 0 2k
S2 vsw nl lctl 0 SWM
LL nl nl2 2u
RL nl2 0 {load[0]}
VLC lctl 0 {load[1]}
.options reltol=1e-3 abstol=1e-9 vntol=1e-5 method=gear
.tran 5u {tstop} 0 20u
"""


def analyse(r, t0, t1):
    t = r["time"]
    m = (t >= t0) & (t <= t1)
    vds = (r["v(fets)"] - r["v(vsw)"])[m]
    iq = r["i(vq2)"][m]
    p = vds * iq
    tt = t[m]
    e = float(np.trapezoid(p, tt))
    on = tt[p > 0.5]
    dur = float(on[-1] - on[0]) if len(on) > 1 else 0.0
    return dict(peak_w=float(p.max()), energy_j=e, pulse_s=dur, avg_w=e / dur if dur else 0.0,
                dtj_k=(e / dur) * zth(dur) if dur else 0.0, peak_a=float(iq.max()))


def power_switch():
    res = {}
    vec = ["v(vin)", "v(fets)", "v(gate)", "v(vsw)", "i(vq2)", "i(vbat)"]
    off = "PWL(0 0 1 0)"
    for name, (c1, c2) in VARIANTS.items():
        kw = dict(c1=c1, c2=c2)
        one = {}
        # on at 5 ms into 810 uF + 2200 uF (the servos' own capacitors: an assumption); a stall load (0.65 ohm,
        # about 12.6 A) from 60 ms; off at 80 ms
        r = spice.run(switch_netlist("8.4", "PWL(0 0 5m 0 5.001m 1 80m 1 80.001m 0)",
                                     (0.65, "PWL(0 0 60m 0 60.001m 1)"), tstop=0.7, **kw), vec)
        t = r["time"]
        a_, b_ = t[(r["v(vsw)"] > 0.84) & (t > 5e-3)][0], t[(r["v(vsw)"] > 7.5) & (t > 5e-3)][0]
        fall = t[(t > 80e-3) & (r["v(vsw)"] < 0.5)]
        one["start"] = dict(rise_ms=(b_ - a_) * 1e3, slope_v_per_ms=6.66 / ((b_ - a_) * 1e3),
                            inrush_peak_a=float((-r["i(vbat)"])[(t > 5e-3) & (t < 55e-3)].max()),
                            q2=analyse(r, 5e-3, 55e-3), vgs_on=float((r["v(gate)"] - r["v(fets)"])[np.searchsorted(t, 55e-3)]))
        one["off at 12.6 A (stalled servos)"] = dict(q2=analyse(r, 80e-3, 0.7),
                                                     rail_gone_after_ms=float(fall[0] - 80e-3) * 1e3 if len(fall) else None)
        if c1 == 22e-9:
            plot(r, "power switch: on at 5 ms, 12.6 A from 60 ms, off at 80 ms", "switch.png", (0, 160))
        r = spice.run(switch_netlist("8.4", "PWL(0 0 5m 0 5.001m 1 80m 1 80.001m 0)",
                                     (2.5, "PWL(0 0 60m 0 60.001m 1)"), tstop=0.7, **kw), vec)
        one["off at 3.3 A (walking)"] = dict(q2=analyse(r, 80e-3, 0.7))
        # the pack plugged in with the switch open: the gate must stay with the sources
        r = spice.run(switch_netlist("PWL(0 0 1m 0 1.002m 8.4)", off, (1e6, off), tstop=20e-3, **kw), vec)
        one["plug in, switch open"] = dict(vgs_min=float((r["v(gate)"] - r["v(fets)"]).min()),
                                           vsw_max=float(r["v(vsw)"].max()), q2_peak_a=float(r["i(vq2)"].max()))
        # the pack plugged in with the switch already closed (or J2 jumpered): the soft start must still run
        r = spice.run(switch_netlist("PWL(0 0 1m 0 1.002m 8.4)", "PWL(0 1 1 1)", (1e6, off), tstop=0.3, **kw), vec)
        one["plug in, switch closed"] = dict(inrush_peak_a=float((-r["i(vbat)"]).max()), q2=analyse(r, 0, 0.3),
                                             vsw_end=float(r["v(vsw)"][-1]))
        res[name] = one
    kw = {}
    # a reversed pack, switch closed
    r = spice.run(switch_netlist("PWL(0 0 1m 0 1.002m -8.4)", "PWL(0 1 1 1)", (1e6, off), tstop=30e-3), vec)
    res["reversed pack"] = dict(vsw_min=float(r["v(vsw)"].min()), vsw_max=float(r["v(vsw)"].max()),
                                pack_current_max_a=float(np.abs(r["i(vbat)"])[r["time"] > 2e-3].max()),
                                vgs_min=float((r["v(gate)"] - r["v(fets)"]).min()),
                                vgs_max=float((r["v(gate)"] - r["v(fets)"]).max()))
    # the lowest pack voltage (6.0 V): gate drive
    r = spice.run(switch_netlist("6.0", "PWL(0 0 5m 0 5.001m 1)", (1e6, off), tstop=60e-3), vec)
    res["6.0 V pack"] = dict(vgs_on=float((r["v(gate)"] - r["v(fets)"])[-1]), vsw_end=float(r["v(vsw)"][-1]))
    # less capacitance on the rail than assumed (the board's own 810 uF only): the start is the same slope
    r = spice.run(switch_netlist("8.4", "PWL(0 0 5m 0 5.001m 1)", (1e6, off), c_servo=1e-9, tstop=60e-3), vec)
    res["start, board's capacitors only"] = dict(inrush_peak_a=float((-r["i(vbat)"]).max()))
    return res


def diode_netlist(vbuck, iload, usb, mismatch=1.0, tstop=40e-3):
    return f"""5 V ideal diode
{MODELS}
.model PNPB PNP (Is={1.41 * mismatch}f Xti=3 Eg=1.11 Vaf=18.7 Bf=180.7 Ne=1.5 Ise=0 Ikf=80m Xtb=1.5 Br=4.977 Nc=2
+ Isc=0 Ikr=0 Rc=2.5 Cjc=9.728p Mjc=.5776 Vjc=.75 Fc=.5 Cje=8.063p Mje=.3677 Vje=.75 Tr=33.42n Tf=179.3p Itf=.4
+ Vtf=4 Xtf=6 Rb=10)
VBUCK src 0 {vbuck}
RSRC src vbk 0.03
VIB vbk vb 0
COUT vb 0 80u
RBLEED vb 0 51k
M3 vb g5 v5 v5 PFET
DB3 vb v5 DBODY
CGS3 g5 v5 5n
CGD3 g5 vb 0.8n
Q4 bias bias vb PNP3906
Q6 g5 bias v5 PNPB
R13 bias 0 10k
R14 g5 0 47k
CPI v5 0 100u
ILOAD v5 0 {iload}
VUSB usb 0 {usb}
RUSB usb usw 0.25
DUSB usw v5x DBODY
RUX v5x v5 1m
.options reltol=1e-3 abstol=1e-9 vntol=1e-6 method=gear
.tran 10u {tstop} 0 20u
"""


def ideal_diode():
    res = {}
    vec = ["v(vb)", "v(v5)", "v(g5)", "v(bias)", "i(vib)"]
    for mm, label in ((1.0, "matched"), (1.47, "Q6 10 mV low"), (0.68, "Q6 10 mV high"), (2.16, "Q6 20 mV low"),
                      (0.46, "Q6 20 mV high")):
        row = {}
        for amps in (0.05, 0.5, 1.0, 3.0):
            r = spice.run(diode_netlist("PWL(0 0 2m 5.1)", f"PWL(0 0 10m 0 12m {amps})", "0", mm), vec)
            row[f"drop_mv_at_{amps}A"] = float((r["v(vb)"] - r["v(v5)"])[-1] * 1e3)
        # the Pi on USB (5.0 V through a diode-OR here, 0.25 ohm), the buck off: current into the board
        r = spice.run(diode_netlist("0", "0", "PWL(0 0 2m 5.25)", mm), vec)
        row["back_feed_ma_buck_off"] = float(-r["i(vib)"][-1] * 1e3)
        row["v5_buck_node_v"] = float(r["v(vb)"][-1])
        # both on, then the buck switched off at 20 ms (falls in 2 ms): peak current back into the board
        r = spice.run(diode_netlist("PWL(0 0 2m 5.1 20m 5.1 22m 0)", "PWL(0 0 10m 0 12m 0.5)", "PWL(0 0 2m 5.25)", mm,
                                    tstop=60e-3), vec)
        t = r["time"]
        row["back_feed_peak_ma_at_switch_off"] = float((-r["i(vib)"])[t > 20e-3].max() * 1e3)
        row["back_feed_ma_after_switch_off"] = float(-r["i(vib)"][-1] * 1e3)
        row["veb_reverse_q4_v"] = float((r["v(bias)"] - r["v(vb)"])[-1])
        res[label] = row
        if mm == 1.0:
            plot2(r, "ideal diode: buck off at 20 ms with the Pi on USB", "ideal_diode.png")
    return res


def txen_netlist(v33=3.3, vhigh=3.3, rtx=30.0, edge=5e-9, r3=10e3, r4=10e3, r5=20e3, cl=12e-12, bf=180.7,
                 tr=33.42e-9, temp=27.0, low=1e-6, period=2e-6, bit=2):
    """The direction circuit as drawn; the defaults are the nominal case (alternating bits), the arguments what
    verify/corners.py varies (the board's 3.3 V, the Pi's high level, its pin's resistance and edge, the resistors,
    the load on TXEN, the transistor's gain and storage, the temperature) and the pattern on TX: low for `low`
    seconds every `period`, so the line can be left high long enough to time the release; the run ends 5 us after
    low bit number `bit` (counted from 0)."""
    return f"""txen
{MODELS}
.model PNPQ5 PNP (Is=1.41f Xti=3 Eg=1.11 Vaf=18.7 Bf={bf} Ne=1.5 Ise=0 Ikf=80m Xtb=1.5 Br=4.977 Nc=2 Isc=0
+ Ikr=0 Rc=2.5 Cjc=9.728p Mjc=.5776 Vjc=.75 Fc=.5 Cje=8.063p Mje=.3677 Vje=.75 Tr={tr} Tf=179.3p Itf=.4 Vtf=4
+ Xtf=6 Rb=10)
V33 v33 0 {v33}
VTX txs 0 PULSE({vhigh} 0 2u {edge} {edge} {low - edge} {period})
RTX txs tx {rtx}
R3 v33 tx {r3}
R4 tx base {r4}
Q5 txen base v33 PNPQ5
R5 txen 0 {r5}
CL txen 0 {cl}
.options reltol=1e-4 temp={temp}
.tran 1n {2e-6 + bit * period + low + 5e-6} 0 1n
"""


def txen(**kw):
    """The direction signal at 1 Mbit/s: alternating bits from a 30 ohm source (the Pi's pin)."""
    edge, low, period, bit = kw.get("edge", 5e-9), kw.get("low", 1e-6), kw.get("period", 2e-6), kw.get("bit", 2)
    r = spice.run(txen_netlist(**kw), ["v(tx)", "v(txen)", "v(base)"])
    t, tx, en = r["time"], r["v(tx)"], r["v(txen)"]
    if t[-1] < 0.999 * (2e-6 + bit * period + low + 5e-6):
        raise RuntimeError(f"the simulation stopped at {t[-1]:.3g} s")     # (it did, at 9 us of 12, unnoticed, until
    #                                the largest step went from 2 ns to 1 ns on 2026-12-08; the bit measured lay before it)

    out = {}                                          # by default a settled bit: the third (TX falls at 6 us, rises at 7 us)
    def first(cond, t0):
        idx = np.where(cond & (t > t0))[0]
        return float(t[idx[0]]) if len(idx) else None
    fall = 2e-6 + bit * period + edge / 2
    rise = fall + low
    def ns(a, t0):                                    # None: the level is never reached in the bit looked at
        return (a - t0) * 1e9 if a is not None else float("inf")
    out["enable_ns (TX falls -> TXEN above 2.0 V)"] = ns(first(en > 2.0, fall), fall)
    out["hold_ns (TX rises -> TXEN below 2.0 V: U1 may let go)"] = ns(first(en < 2.0, rise), rise)
    out["release_ns (TX rises -> TXEN below 0.8 V: U1 off, U2 on)"] = ns(first(en < 0.8, rise), rise)
    out["bus_rise_ns (10 ohm + 20 ohm driver into 1.06 nF, to 2.0 V)"] = 30 * 1.06e-9 * np.log(3.3 / 1.3) * 1e9
    return out


def plot(r, title, name, xlim=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = r["time"] * 1e3
    fig, ax = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)
    ax[0].plot(t, r["v(vsw)"], label="servo rail (VSW)")
    ax[0].plot(t, r["v(gate)"], label="gate")
    ax[0].plot(t, r["v(fets)"], label="FET sources", lw=0.8)
    ax[0].set_ylabel("V"); ax[0].legend(loc="center right", fontsize=8); ax[0].set_title(title, fontsize=10)
    ax[1].plot(t, r["i(vq2)"]); ax[1].set_ylabel("Q2 current, A")
    ax[2].plot(t, (r["v(fets)"] - r["v(vsw)"]) * r["i(vq2)"]); ax[2].set_ylabel("Q2 power, W"); ax[2].set_xlabel("ms")
    for a in ax:
        a.grid(alpha=0.3)
        if xlim:
            a.set_xlim(*xlim)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=110); plt.close(fig)


def plot2(r, title, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = r["time"] * 1e3
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    ax[0].plot(t, r["v(vb)"], label="buck output"); ax[0].plot(t, r["v(v5)"], label="Pi 5 V"); ax[0].plot(t, r["v(g5)"], label="Q3 gate")
    ax[0].set_ylabel("V"); ax[0].legend(fontsize=8); ax[0].set_title(title, fontsize=10)
    ax[1].plot(t, r["i(vib)"] * 1e3); ax[1].set_ylabel("into the Pi side, mA"); ax[1].set_xlabel("ms")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=110); plt.close(fig)


if __name__ == "__main__":
    res = {"power switch": power_switch(), "ideal diode": ideal_diode(), "txen": txen()}
    json.dump(res, open(os.path.join(OUT, "sim.json"), "w"), indent=1)

    def show(d, ind=0):
        for k_, v in d.items():
            if isinstance(v, dict):
                print(" " * ind + k_ + ":")
                show(v, ind + 3)
            else:
                print(" " * ind + f"{k_}: {v:.4g}" if isinstance(v, float) else " " * ind + f"{k_}: {v}")
    show(res)
