"""How the claw's TPU grip strips are held (2026-10-19; the user was unsure how they would be fastened). Two ways,
drawn at the jaws' sizes, as cross-sections and along the jaw:

  A  a dovetail: a channel along the jaw's inner face, closed at the root; the strip, printed flat with a dovetail
     tongue under it, bends into the jaw's curve as it slides in from the tip; the tip cap, pushed onto a barbed stub
     as the legs' toes are, closes the channel's end. No glue, no holes; a worn strip slides out once the cap is off.
  B  snap pegs: three mushroom pegs under the strip pop through holes in the jaw (as a grommet does).

    .venv/bin/python robots/crab-hd1910-hang/analysis/grip_strip_fastening.py   -> out/pictures/grip_strip_fastening.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

HERE = Path(__file__).resolve().parents[1]
PLA, TPU = "#e0703f", "#222224"

# the fixed jaw at mid-length: 21 wide, 7 high; the strip 16 wide, 2.2 thick
JW, JH, SW, ST = 21.0, 7.0, 16.0, 2.2
DT_TOP, DT_BOT, DT_D = 4.0, 6.0, 1.6        # the dovetail: 4 wide at the face, 6 at its floor, 1.6 deep
CLR = 0.15                                   # a sliding fit for TPU 90A, each side (an estimate, to test-print)


def jaw(ax, z0, label):
    ax.add_patch(FancyBboxPatch((-JW / 2, z0), JW, JH, boxstyle="round,pad=0,rounding_size=3.2", fc=PLA, ec="k", lw=0.8))
    ax.text(JW / 2 + 1.0, z0 + JH / 2, label, va="center", fontsize=9)


def section_A(ax):
    jaw(ax, -JH, "PLA jaw")
    # the channel
    ax.add_patch(Polygon([(-DT_TOP / 2, 0), (DT_TOP / 2, 0), (DT_BOT / 2, -DT_D), (-DT_BOT / 2, -DT_D)], fc="white", ec="k",
                         lw=0.8))
    # the strip and its tongue
    t = CLR
    ax.add_patch(FancyBboxPatch((-SW / 2, 0.0), SW, ST, boxstyle="round,pad=0,rounding_size=0.9", fc=TPU, ec="k", lw=0.6))
    ax.add_patch(Polygon([(-DT_TOP / 2 + t, 0), (DT_TOP / 2 - t, 0), (DT_BOT / 2 - t, -DT_D + t), (-DT_BOT / 2 + t, -DT_D + t)],
                         fc=TPU, ec="k", lw=0.6))
    for x in (-5.0, 0.0, 5.0):
        pass
    ax.annotate("dovetail: 4 mm at the face, 6 at the floor, 1.6 deep\n0.15 mm clearance each side",
                xy=(DT_BOT / 2, -DT_D + 0.2), xytext=(6.0, -12.0), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("TPU 90A strip, 2.2 mm, ribs across its face", xy=(-SW / 2 + 1, ST), xytext=(-21.0, 6.5), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set_title("A, dovetail: the fixed jaw cut across at mid-length", fontsize=10)


def section_B(ax):
    jaw(ax, -JH, "PLA jaw")
    ax.add_patch(FancyBboxPatch((-SW / 2, 0.0), SW, ST, boxstyle="round,pad=0,rounding_size=0.9", fc=TPU, ec="k", lw=0.6))
    # a peg through a 3.0 mm hole, its 4.2 mm head under the jaw (in a 0.8 mm counterbore)
    ax.add_patch(Polygon([(-1.5, 0), (1.5, 0), (1.5, -JH), (-1.5, -JH)], fc="white", ec="k", lw=0.6))
    ax.add_patch(Polygon([(-2.4, -JH), (2.4, -JH), (2.4, -JH + 0.8), (-2.4, -JH + 0.8)], fc="white", ec="k", lw=0.6))
    ax.add_patch(Polygon([(-1.35, 0), (1.35, 0), (1.35, -JH + 0.8), (2.1, -JH + 0.8), (1.2, -JH - 0.3), (-1.2, -JH - 0.3),
                          (-2.1, -JH + 0.8), (-1.35, -JH + 0.8)], fc=TPU, ec="k", lw=0.6))
    ax.annotate("mushroom peg, 2.7 mm shank, 4.2 head:\nsquashes through a 3.0 hole, opens under the jaw",
                xy=(1.8, -JH + 0.4), xytext=(5.0, -13.0), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set_title("B, snap pegs: the fixed jaw cut across at a peg", fontsize=10)


def along_A(ax):
    # the jaw from the side, root at left: the channel closed at the root, open at the tip, the cap closing it
    xs = [0, 15, 35, 50, 54]
    ax.add_patch(FancyBboxPatch((0, -7), 52, 7, boxstyle="round,pad=0,rounding_size=3", fc=PLA, ec="k", lw=0.8))
    ax.add_patch(Polygon([(4, 0), (48, 0), (48, -1.6), (4, -1.6)], fc="white", ec="k", lw=0.6))
    ax.add_patch(FancyBboxPatch((4.2, 0.0), 43.6, 2.2, boxstyle="round,pad=0,rounding_size=0.9", fc=TPU, ec="k", lw=0.6))
    for x in range(8, 47, 4):
        ax.add_patch(Polygon([(x - 0.5, 2.2), (x + 0.5, 2.2), (x + 0.5, 1.5), (x - 0.5, 1.5)], fc="white", ec="none"))
    # the barbed stub and the cap
    ax.add_patch(Polygon([(52, -5.5), (56, -5.5), (57, -4.5), (56, -3.5), (57, -2.5), (56, -1.5), (52, -1.5)], fc=PLA,
                         ec="k", lw=0.6))
    ax.add_patch(FancyBboxPatch((47.6, -6.6), 11.4, 9.2, boxstyle="round,pad=0,rounding_size=3", fc=TPU, ec="k", lw=0.6,
                                alpha=0.85))
    ax.annotate("channel closed at the root:\nthe strip's stop", xy=(4, -0.8), xytext=(-2, -15), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("the strip slides in from the tip", xy=(30, 2.4), xytext=(14, 8.5), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("TPU tip cap pushed onto a barbed stub\n(as the legs' toes): it closes the channel", xy=(55, -6.6),
                xytext=(34, -16), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set_title("A along the jaw (drawn straight; the strip bends into the jaw's curve as it goes in)", fontsize=10)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    section_A(axs[0])
    section_B(axs[1])
    along_A(axs[2])
    for ax, lim in zip(axs, (((-22, 22), (-17, 10)), ((-22, 22), (-17, 10)), ((-6, 62), (-19, 12)))):
        ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Holding the claw's TPU grip strips: A dovetail and tip cap (recommended), B snap pegs (mm)", fontsize=12)
    fig.tight_layout()
    out = HERE / "out" / "pictures" / "grip_strip_fastening.png"
    fig.savefig(out, dpi=90)
    print(out)


if __name__ == "__main__":
    main()
