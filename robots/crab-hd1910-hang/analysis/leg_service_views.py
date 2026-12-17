"""Pictures of what leg_assembly.py found for a built body: which screws of a leg's hip a screwdriver can still reach
once the rest of the body is in (the shell off). For each leg, at the screwdriver's own angles:

1. looking straight down the yaw horn's screws, the bottom plate only (what the driver sees with the leg just hung on);
2. the same with the rest of the body built: the top plate and what sits on it over the screws;
3. a section through the yaw axis and two of the horn's screws: the driver's blade drawn up from each screw head to
   where it stops;
4. (where one is covered) a section through a coxa screw under the bottom plate.

Orthographic, drawn from the parts' meshes (Robot Studio's export): each part's triangles projected, the parts drawn
from the lowest up, so a window in a plate shows what is under it. Run leg_assembly.py first.

    .venv/bin/python robots/crab-hd1910-hang/analysis/leg_service_views.py [LM LR]   -> out/assembly/service_<leg>.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leg_assembly as A  # noqa: E402

OK, WARN, BAD = "#2f8f4e", "#c98a12", "#c2372f"


def state(t):
    """green: a driver reaches it and it can come out; amber: a driver turns it, its head cannot come out straight;
    red: no straight driver reaches it."""
    return OK if t["verdict"] == "ok" and t.get("head_out", True) else (WARN if t["verdict"] == "ok" else BAD)


PLATE_BOTTOM, PLATE_TOP = np.array([0.74, 0.72, 0.67]), np.array([0.33, 0.47, 0.66])   # told apart at a glance


def colour(k):
    if k.endswith("/plate_bottom"):
        return PLATE_BOTTOM
    if k.endswith("/plate_top"):
        return PLATE_TOP
    c = np.array(A.MESH[k][2][:3], float)
    return np.clip(c * 0.9 + 0.08, 0, 1)


def top_view(ax, keys, box, title, alpha_above=None):
    """keys projected straight down onto z, the lowest part first; box (x0, x1, y0, y1). alpha_above (z, alpha): parts
    whose bottom is over z drawn see-through, so what they cover still shows faintly."""
    x0, x1, y0, y1 = box
    order = sorted(keys, key=lambda k: A.MESH[k][0][:, 2].max())
    for k in order:
        V, F, _ = A.MESH[k]
        V = np.asarray(V)
        tri = V[np.asarray(F)]
        c = tri.mean(1)
        keep = (c[:, 0] > x0 - 5) & (c[:, 0] < x1 + 5) & (c[:, 1] > y0 - 5) & (c[:, 1] < y1 + 5)
        if not keep.any():
            continue
        tri = tri[keep]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        up = np.abs(n[:, 2]) / (np.linalg.norm(n, axis=1) + 1e-12)
        base = colour(k)
        cols = np.clip(base[None, :] * (0.6 + 0.4 * up[:, None]), 0, 1)
        al = alpha_above[1] if alpha_above and V[:, 2].min() > alpha_above[0] else 1.0
        cols = np.c_[cols, np.full(len(cols), al)]
        ax.add_collection(PolyCollection(tri[:, :, :2], facecolors=cols, edgecolors="none", antialiased=False))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x, mm (forward)")
    ax.set_ylabel("y, mm (left)")


def mark(ax, xy, col, label, centre, r=13.0):
    """A ring round a screw head in its state's colour, its label pushed out from centre."""
    v = np.asarray(xy, float) - centre
    v = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.5 else np.array([-0.6, -0.8])
    ax.add_patch(Circle(xy, 2.6, fill=False, lw=2.4, ec=col, zorder=10))
    t = np.asarray(xy) + v * r
    ax.annotate(label, xy + v * 2.8, xytext=t, fontsize=9, color=col, zorder=11, fontweight="bold", ha="center",
                va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.9))


def section(ax, keys, origin, d, box, title):
    """The parts cut by the vertical plane through origin along d (horizontal): their outlines filled, in (u, z)."""
    d = A.unit([d[0], d[1], 0.0])
    n = np.cross(d, [0, 0, 1.0])
    u0, u1, z0, z1 = box
    for k in sorted(keys, key=lambda k: A.MESH[k][0][:, 2].max()):
        V, F, _ = A.MESH[k]
        m = trimesh.Trimesh(V, F, process=False)
        side = (np.asarray(V) - origin) @ n
        if side.min() > 0 or side.max() < 0:                    # not cut by the plane
            continue
        try:
            s = m.section(plane_origin=origin, plane_normal=n)
        except Exception:                                        # noqa: BLE001
            s = None
        if s is None:
            continue
        for e in s.discrete:
            uv = np.c_[(e - origin) @ d, e[:, 2]]
            if uv[:, 0].max() < u0 or uv[:, 0].min() > u1 or uv[:, 1].max() < z0 or uv[:, 1].min() > z1:
                continue
            ax.fill(uv[:, 0], uv[:, 1], color=colour(k), alpha=0.9, lw=0.4, ec="k")
    ax.set_xlim(u0, u1)
    ax.set_ylim(z0, z1)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("z, mm (up)")


def blade(ax, u, z_head, reach, col, name, label_at=None):
    """The driver's blade (3 mm across) up from a screw head: solid as far as it gets, then a stop bar; its name
    under the head."""
    w = A.BLADE_D
    L = min(reach, 60.0)
    ax.add_patch(Rectangle((u - w / 2, z_head), w, max(L, 0.4), color=col, alpha=0.8, zorder=8))
    if reach < 60:
        ax.plot([u - 3.2, u + 3.2], [z_head + L, z_head + L], color=BAD, lw=3, zorder=9)
    ax.text(u, z_head - 2.5 if label_at is None else label_at, name, color=col, fontsize=8.5, fontweight="bold",
            ha="center", va="top", zorder=11, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


def run(leg):
    res = json.loads((A.OUT / f"leg_{leg}.json").read_text())
    svc = {s["name"]: s for s in res["service"] if "tool" in s}
    built_leg = [k for k in res["steps"][-1]["present_after"] if k in A.MESH]
    skip = (f"{leg}_", f"base_{leg}_")
    body = [k for k in A.MESH if k.startswith("base_link/")
            and not k.split("/")[1].startswith(("shell", "cable", "wires") + skip)]
    hip = np.array(A.D["links"][f"{leg}_hip_link"]["T"])[:3, 3]
    F = {f["name"]: f for f in A.D["fasteners"]}
    head = lambda n: np.array(F[n]["start"]) - np.array(F[n]["axis"]) * F[n]["head_h"]   # noqa: E731
    horn = {n.rsplit("_", 1)[1]: n for n in svc if n.startswith(f"base_{leg}_J0_horn_screw")}
    tray = sorted(n for n in svc if n.startswith(f"{leg}_hip_tray_screw"))
    cn = f"{leg}_J0_horn_centre"
    reach = lambda n: svc[n]["tool"]["verdict"] == "ok"                                     # noqa: E731
    stop_h = lambda t: ", ".join(x.split("/")[1].replace("_", " ") for x in t["head_stopped_by"])   # noqa: E731
    built_st = lambda n: state(svc[n]["tool"])                                              # noqa: E731
    # with the bottom plate only (the leg just hung on): each screw checked again against the plate and the leg
    plate_only = {}
    for n in list(horn.values()) + tray:
        f_ = F[n]
        stat = [k for k in ["base_link/plate_bottom"] + built_leg if not k.endswith("/" + n)]
        plate_only[n] = A.tool_check(head(n), -np.array(f_["axis"]), stat, f_["head_d"], f_["length"])
    stop = lambda n: ", ".join(x.split("/")[1].replace("_", " ") for x in (svc[n]["tool"]["reach_stopped_by"] or []))  # noqa: E731
    box = (hip[0] - 30, hip[0] + 30, hip[1] - 28, hip[1] + 30)
    plate_level = [k for k in body if A.MESH[k][0][:, 2].max() <= -8.0] + built_leg
    above = list(dict.fromkeys(plate_level + body))
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9])
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    top_view(ax1, list(dict.fromkeys(plate_level + [f"base_link/{n}" for n in horn.values()])), box,
             "1. Straight down the yaw horn's screws, the bottom plate (grey) only:\nthe leg just hung on, the top plate not on yet")
    top_view(ax2, list(dict.fromkeys(above + [f"base_link/{n}" for n in horn.values()])), box,
             "2. The same with the rest of the body built (shell off): the top plate\n(blue, 23 mm higher) and what sits on it, see-through", alpha_above=(0.0, 0.8))
    for ax, built in ((ax1, False), (ax2, True)):
        st_ = (lambda n: built_st(n)) if built else (lambda n: state(plate_only[n]) if n in plate_only else OK)
        for ang, n in horn.items():
            mark(ax, head(n)[:2], st_(n), ang, hip[:2])
        if cn in svc:
            mark(ax, hip[:2], st_(cn), "centre", hip[:2] + np.array([3.0, 6.0]), r=11.0)
        for n in tray:
            hx = head(n)[:2]                      # labelled sideways, away from the other coxa screw
            mark(ax, hx, st_(n), f"coxa {n[-1]}", hx - np.array([np.sign(hx[0] - hip[0]) or 1.0, 0.25]), r=8.0)
        ax.text(0.01, 0.01, "green: a driver reaches it   amber: turns, cannot come out   red: out of reach",
                transform=ax.transAxes, fontsize=8.5, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85))
    # 3, 4: sections through the yaw axis and each opposite pair of the horn's screws
    angs = sorted(horn, key=float)                  # opposite pairs, whatever the pattern's turn (the rear hips': 23.4)
    pairs = [(angs[0], angs[2]), (angs[1], angs[3])]
    for col, (p, q) in zip((2, 0), pairs):
        ax = fig.add_subplot(gs[0, 2] if col == 2 else gs[1, 0])
        a_, b_ = head(horn[p]), head(horn[q])
        d = A.unit([*(b_ - a_)[:2], 0.0])
        section(ax, list(dict.fromkeys(above + [f"base_link/{n}" for n in horn.values()])), hip, d, (-24, 24, -28, 30),
                f"{3 if col == 2 else 4}. Section through the yaw axis and screws {p} and {q}:\nthe driver's blade drawn up from each head to where it stops")
        for nm in (p, q):
            h = head(horn[nm])
            blade(ax, float((h - hip) @ d), float(h[2]), svc[horn[nm]]["tool"]["reach_mm"], built_st(horn[nm]), nm)
        if cn in svc:
            blade(ax, 0.0, hip[2] + 0.8, svc[cn]["tool"]["reach_mm"], built_st(cn), "centre", label_at=hip[2] - 4.5)
        zt = max(A.MESH["base_link/plate_top"][0][:, 2].min(), -50)
        ax.text(-23, zt + 3.5, "top plate", fontsize=9, color=PLATE_TOP * 0.7, fontweight="bold")
        ax.text(-23, -7.5, "bottom plate", fontsize=9, color=PLATE_BOTTOM * 0.6, fontweight="bold")
        ax.set_xlabel("along the section, mm")
    # 5: a coxa screw under the bottom plate, if one is covered
    ax5 = fig.add_subplot(gs[1, 1])
    covered = [n for n in tray if not plate_only[n]["head_out"] or plate_only[n]["verdict"] != "ok"]
    n = covered[0] if covered else tray[0]
    h = head(n)
    # cut toward the bottom plate's nearest point to the screw's axis, so its edge shows over the head
    plate = trimesh.Trimesh(*A.MESH["base_link/plate_bottom"][:2], process=False)
    pts = np.array([h + np.array([0, 0, t]) for t in np.linspace(0, 6, 31)])
    q, dist, _ = trimesh.proximity.closest_point(plate, pts)
    i = int(np.argmin(dist))
    v = (q[i] - pts[i])[:2]
    v = v / np.linalg.norm(v)
    section(ax5, above, h, (v[0], v[1], 0.0), (-16, 16, -26, 20),
            f"5. Section through coxa screw {n[-1]} toward the bottom plate's edge:\n" +
            (f"the edge {dist[i]:.2f} mm from its axis, over its head ({F[n]['head_d'] / 2:.2f} mm radius)"
             if covered else f"the plate {dist[i]:.1f} mm from its axis, clear of its head"))
    blade(ax5, 0.0, float(h[2]), svc[n]["tool"]["reach_mm"], built_st(n), f"coxa {n[-1]}")
    ax5.set_xlabel("across the screw, toward the plate's edge, mm")
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    lines = [f"{leg} leg, the rest of the body built (shell off):", ""]
    for nm, label in [(horn[a_], f"yaw horn screw {a_}") for a_ in angs] + \
            [(cn, "yaw horn centre screw")] + [(t_, f"coxa screw {t_[-1]}") for t_ in tray]:
        if nm in svc:
            t_ = svc[nm]["tool"]
            lines.append(f"{label:22s} " + (("reachable" if t_["head_out"] else "turns; cannot come out") if reach(nm)
                                            else f"blade stops after {t_['reach_mm']:g} mm: {stop(nm)}"))
            if not t_["head_out"] and t_["head_stopped_by"]:
                lines.append(f"{'':22s} (its head under the {stop_h(t_)})")
    # the shell's screws, from below (the shell comes off first)
    shells = sorted(n for n in F if n.startswith("base_shell_screw"))
    legs_all = [k for k in A.MESH if not k.startswith("base_link/") and not k.split("/")[1].startswith(("cable", "wires"))]
    for n_ in shells:
        f_ = F[n_]
        stat = [k for k in body + legs_all + [k for k in A.MESH if k.startswith("base_link/shell")] if not k.endswith("/" + n_)]
        t_ = A.tool_check(head(n_), -np.array(f_["axis"]), stat, f_["head_d"], f_["length"])
        lines.append(f"shell screw {n_[-1]:15s} " + ("reachable from below" if t_["verdict"] == "ok" else
                                                    f"from below: blade stops after {t_['reach_mm']:g} mm"))
    lines += ["", "The bottom plate's top is 23 mm under the", "top plate's underside. The yaw horn's screws go",
              "down through the bottom plate from that gap; a", "driver reaches them through the hole cut in the",
              "top plate over each hip (2026-10-25), the shell", "off. The shell's screws go up through the top",
              "plate, driven from below through the bottom plate."]
    ax6.text(0, 1, "\n".join(lines), va="top", fontsize=10.5, family="monospace")
    fig.tight_layout()
    out = A.OUT / f"service_{leg}.png"
    fig.savefig(out, dpi=105)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    A.D.update(A.design())
    m, sh = A.load_meshes()
    A.MESH.update(m)
    for leg in sys.argv[1:] or ["LM", "LR"]:
        run(leg)
