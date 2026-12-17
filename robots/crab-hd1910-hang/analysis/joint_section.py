"""A schematic section through a two-sided joint (the hip lift), today's holder F against the proposed drum."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle

OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "out" / "pictures" / "joint_section_F_vs_drum.png")
C = dict(servo="#232326", disc="#c8c9cc", yoke="#dc5c42", plate="#eeebe3", cover="#e07a5f", cable="#f2a516", strip="#b84a33")


def rect(ax, x0, x1, r0, r1, col, z=2, a=1.0):
    for s in (1, -1):
        ax.add_patch(Rectangle((x0, s * r0 if s > 0 else -r1), x1 - x0, r1 - r0, fc=col, ec="#222", lw=0.6, zorder=z, alpha=a))


def base(ax, title):
    # the servo (case, horn, rear disc) and the thigh's two plates; x along the axis, r up/down from it
    ax.add_patch(Rectangle((-26, -10), 23, 20, fc=C["servo"], ec="#000", lw=0.6, zorder=1))
    ax.add_patch(Rectangle((-2.8, -8), 2.8, 16, fc=C["disc"], ec="#222", lw=0.6, zorder=2))      # horn
    ax.add_patch(Rectangle((-29, -8), 2.8, 16, fc=C["disc"], ec="#222", lw=0.6, zorder=2))       # rear disc
    rect(ax, -28, -26, 8.6, 11, C["plate"])                                                    # rear plate (open round disc)
    rect(ax, -3, -1, 8.6, 11, C["plate"])                                                      # front plate
    ax.add_patch(Rectangle((0.2, -11), 3, 22, fc=C["yoke"], ec="#222", lw=0.6, zorder=2))     # coxa arm on the horn
    ax.set_title(title, fontsize=12)
    ax.set_xlim(-48, 8); ax.set_ylim(-20, 26); ax.set_aspect("equal"); ax.axis("off")
    ax.axhline(0, color="#888", lw=0.6, ls="-.", zorder=0)
    ax.text(-14.5, 0, "servo", color="w", ha="center", va="center", fontsize=9, zorder=5)


fig, axs = plt.subplots(1, 2, figsize=(15, 6.6))
# --- today
ax = axs[0]
base(ax, "Today (holder F): the loop sits in an open 7.6 mm gap")
ax.add_patch(Rectangle((-35.6, -7.2), 6.6, 14.4, fc=C["yoke"], ec="#222", lw=0.6, zorder=2))   # boss
ax.add_patch(Rectangle((-38.6, -11), 3, 22, fc=C["yoke"], ec="#222", lw=0.6, zorder=2))      # rear arm pod R 11
ax.add_patch(Rectangle((-38.6, 11), 3, 13, fc=C["yoke"], ec="#222", lw=0.6, zorder=2))       # the arm up to the coxa plate
rect(ax, -34.6, -33.4, 8.2, 12, C["cover"])                                                  # thigh cover (hole R 8.2)
for s in (1, -1):
    ax.add_patch(Circle((-31.6, s * 9.2), 1.2, fc=C["cable"], ec="#222", lw=0.6, zorder=4))  # the loop, cut twice
ax.plot([-31.6, -31.6], [10.4, 22], color=C["cable"], lw=7, solid_capstyle="round", zorder=3)  # coming down the arm's inside
ax.annotate("", xy=(-31.6, 14.5), xytext=(-31.6, 24.5), arrowprops=dict(arrowstyle="<-", color="#555"))
ax.annotate("seen from the side\nthrough the gap", xy=(-31, 11.8), xytext=(-24, 19), fontsize=10, color="#b00",
            arrowprops=dict(arrowstyle="->", color="#b00"))
ax.text(-37.1, -14, "coxa's rear arm\nand boss", ha="center", fontsize=9)
ax.text(-34, -15.5, "cover", ha="center", fontsize=9)
ax.text(-27, -14, "rear\nplate", ha="center", fontsize=9)
# --- proposed
ax = axs[1]
base(ax, "Proposed: the loop inside a closed tray; the cable comes through the arm")
ax.add_patch(Rectangle((-35.6, -7.2), 6.6, 14.4, fc=C["yoke"], ec="#222", lw=0.6, zorder=2))   # boss
ax.add_patch(Rectangle((-38.6, -12.5), 3, 25, fc=C["yoke"], ec="#222", lw=0.6, zorder=2))    # pod R 12.5
ax.add_patch(Rectangle((-38.6, 12.5), 3, 11.5, fc=C["yoke"], ec="#222", lw=0.6, zorder=2))
rect(ax, -34.6, -33.4, 11.2, 16.2, C["cover"])                                               # cover, hole R 11.2
rect(ax, -33.4, -28.1, 15.0, 16.2, C["cover"])                                               # the tray's rim, r 15
for s in (1, -1):
    ax.add_patch(Circle((-31.6, s * 12.6), 1.2, fc=C["cable"], ec="#222", lw=0.6, zorder=4))  # the loop in the tray
# the cable: down the arm's back in a groove under a strip, through the arm beside the boss, through the cover's opening
ax.add_patch(Rectangle((-44.4, 8.6), 1.2, 15.4, fc=C["strip"], ec="#222", lw=0.6, zorder=2))   # clip-on strip
ax.add_patch(Rectangle((-43.2, 8.6), 4.6, 15.4, fc=C["yoke"], ec="#222", lw=0.6, zorder=2, alpha=0.55))  # thicker arm (groove)
ax.plot([-40.9, -40.9, -31.6, -31.6], [24, 9.6, 9.6, 11.4], color=C["cable"], lw=7, solid_capstyle="round", zorder=3)
ax.text(-44, -15.5, "groove + clip-on strip\non the arm's back (+4.6 mm)", ha="center", fontsize=9)
ax.text(-31, -19, "tray: cover, rim and rear plate\n(screwed to the thigh)", ha="center", fontsize=9)
ax.annotate("cable passes beside\nthe boss, r 9.6", xy=(-37, 9.6), xytext=(-47, 0.5), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="#333"))
fig.suptitle("Hip lift (J1), cut through its axis: why the joints still show wire, and the fix (schematic, mm)", fontsize=14)
fig.tight_layout()
fig.savefig(OUT, dpi=90)
print(OUT)
