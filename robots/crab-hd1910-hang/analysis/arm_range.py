"""What limits the left arm's J1 and J3 (2026-10-21; the user: J1 stops at -84.5 and +78.8 deg, J3 at +84.5, which rules
out the arm pointing down with J3 near +84). Each joint turned a full circle in 0.025 rad steps, the rest of the robot
in its standing pose (or with the overrides given): at every step the parts beyond the joint are tested against every
other part (out/glb, posed by the MJCF). Pairs already touching standing are the joint's own seats and are left out.
Prints, per joint: its declared range (JLIM), the build's range (the MJCF), the free range around the
standing angle with what touches first each way, and the touching intervals over the whole circle.

    .venv/bin/python robots/crab-hd1910-hang/analysis/arm_range.py [LF_J1_joint=1.47 ...] [-palm_rear ...]
        (joint overrides in rad; -name leaves that part out, to see what would stop the joint without it)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import glb_items  # noqa: E402

OUT = HERE / "out"
CHAIN = ["LF_shoulder_link", "LF_upper_arm_link", "LF_forearm_link", "LF_palm_link", "LF_finger_link"]
JOINTS = {"LF_J1_joint": 1, "LF_J3_joint": 3}         # joint -> index in CHAIN of its child link
JLIM = {"LF_J1_joint": (-1.5, 1.4), "LF_J3_joint": (-2.1, 1.65)}
SKIP = ("screws", "wiring_body")
STEP = 0.025


def main():
    import mujoco
    import trimesh
    over = {a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[1:] if "=" in a}
    without = tuple(a[1:] for a in sys.argv[1:] if a.startswith("-"))
    tree = json.loads((OUT / "tree.json").read_text())
    links = [l["name"] for l in tree["links"]]
    m = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_hd1910.xml"))
    d = mujoco.MjData(m)
    pose0 = dict(tree["home"], **over)
    parts = {n: {k: v for k, v in glb_items(OUT, n).items() if not k.startswith(SKIP) and k not in without} for n in links}

    def poses(q):
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        for j, v in q.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jid >= 0:
                d.qpos[m.jnt_qposadr[jid]] = v
        mujoco.mj_kinematics(m, d)
        T = {}
        for n in links:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
            t = np.eye(4)
            t[:3, :3] = d.xmat[b].reshape(3, 3)
            t[:3, 3] = d.xpos[b] * 1000
            T[n] = t
        return T

    print("overrides:", {k: f"{math.degrees(v):.1f} deg" for k, v in over.items()} or "none (standing pose)",
          f"; left out: {', '.join(without)}" if without else "")
    for joint, ci in JOINTS.items():
        moving = CHAIN[ci:]
        mov, rest = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
        T0 = poses(pose0)
        for n in links:
            for name, mesh in parts[n].items():
                (mov if n in moving else rest).add_object(f"{n}/{name}", mesh, transform=T0[n])

        def touching(a):
            T = poses(dict(pose0, **{joint: a}))
            for n in moving:
                for name in parts[n]:
                    mov.set_transform(f"{n}/{name}", T[n])
            hit, cd = mov.in_collision_other(rest, return_data=True)
            return {tuple(sorted(c.names)) for c in cd} if hit else set()

        a0 = pose0[joint]
        seats = touching(a0)
        rng = [float(v) for v in next(x for x in open(OUT / "mjcf" / "crab_hd1910.xml") if f'name="{joint}"' in x)
               .split('range="')[1].split('"')[0].split()]
        deg = lambda v: f"{math.degrees(v):+.1f}"
        print(f"\n{joint}: standing {deg(a0)} deg; declared {deg(JLIM[joint][0])}..{deg(JLIM[joint][1])}; "
              f"the build's (MJCF) {deg(rng[0])}..{deg(rng[1])}; seats left out: {len(seats)} pairs")
        angles = np.round(a0 + STEP * np.arange(-int(math.pi / STEP), int(math.pi / STEP) + 1), 4)
        hits = {float(a): touching(float(a)) - seats for a in angles}
        order = sorted(hits)
        i0 = order.index(min(order, key=lambda a: abs(a - a0)))
        ends = []
        for way in (-1, 1):
            i = i0
            while 0 <= i + way < len(order) and not hits[order[i + way]]:
                i += way
            nxt = order[i + way] if 0 <= i + way < len(order) else None
            ends.append((order[i], nxt, sorted(hits[nxt])[:4] if nxt is not None else []))
        print(f"  free around standing: {deg(ends[0][0])}..{deg(ends[1][0])} deg")
        for name, (a, nxt, what) in zip(("low", "high"), ends):
            print(f"    {name}: first touch at {deg(nxt) if nxt is not None else '(none within a turn)'}: "
                  + "; ".join(" x ".join(p) for p in what))
        runs, cur = [], None                              # touching intervals over the circle
        for a in order:
            if hits[a]:
                cur = [a, a, set(hits[a])] if cur is None else [cur[0], a, cur[2] | hits[a]]
            elif cur:
                runs.append(cur)
                cur = None
        if cur:
            runs.append(cur)
        short = lambda p_: p_.split("/")[0].replace("_link", "").replace("LF_", "") + "/" + p_.split("/")[1]
        for lo, hi, what in runs:                         # the pairs touching first at each end of the interval
            print(f"  touching {deg(lo)}..{deg(hi)}")
            for a in (lo, hi):
                pairs = sorted({tuple(sorted(short(x) for x in pr)) for pr in hits[a]
                                if not all("screw" in x for x in pr)})
                print(f"    at {deg(a)}: " + "; ".join(" x ".join(pr) for pr in pairs[:6]) + (" ..." if len(pairs) > 6 else ""))
        rear = sorted({a for a in order for pr in hits[a] if any("palm_rear" in x for x in pr)})
        print(f"  palm_rear touches at: {', '.join(deg(a) for a in rear[:3])}{' ...' if len(rear) > 3 else ''}"
              if rear else "  palm_rear touches nothing over the turn")


if __name__ == "__main__":
    main()
