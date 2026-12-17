"""A raised-arm pose for the claws-up tasks on this design (2026-10-21: the user saw walk-claws-up's [home], made on
2026-10-20 for the arm before the elbows-out standing pose and the claw's flip, fold the arms up and back over the shell).
Searches the left arm's J0..J3 on a grid (the right mirrors it), the legs standing with the middle hips turned forward as
walk-claws-up has them, for poses that
  - hold both claws up (every point of the palm and finger at least MIN_UP above the floor; the elbow, beside the
    shoulder 7 cm up, keeps the forearm's root low),
  - keep the claw in front of the face (no point of the palm or finger more than 10 mm behind the face's front), elbows
    out (the elbow
    outboard of the shoulder), J1 within +-180 deg (the tasks' [action.bounds]),
  - touch nothing (the arm's meshes against every other part, out/glb),
and ranks them by the centre of mass's margin inside the four feet. Prints the best few, distinct in J1, and renders them.

    .venv/bin/python robots/crab-hd1910-hang/analysis/raised_arms.py   -> out/pictures/raised_arms.png, stdout
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import colour, glb_items  # noqa: E402

OUT = HERE / "out"
MID_YAW = 0.45                     # walk-claws-up's middle hips, turned forward (rad, left negative)
MIN_UP = 0.08                      # m: every point of the claw (palm and finger) this far above the floor
ARM = ["LF_shoulder_link", "LF_upper_arm_link", "LF_forearm_link", "LF_palm_link", "LF_finger_link"]
GRID = {"LF_J0_joint": np.radians(np.arange(-110, 31, 10)), "LF_J1_joint": np.radians(np.arange(-180, 81, 15)),
        "LF_J2_joint": np.radians(np.arange(-85, 84, 12)), "LF_J3_joint": np.radians(np.arange(-115, 84, 12))}


def main():
    import mujoco
    import trimesh
    tree = json.loads((OUT / "tree.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_hd1910.xml"))
    d = mujoco.MjData(m)
    links = [l["name"] for l in tree["links"]]
    base_q = dict(tree["home"], LM_J0_joint=-MID_YAW, RM_J0_joint=MID_YAW)
    bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in links}
    jadr = {j: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in tree["home"]}
    # claw sample points (body frames): the claw's meshes' vertices, thinned
    parts = {n: {k: v for k, v in glb_items(OUT, n).items() if not k.startswith(("screws", "wiring_body"))} for n in links}
    claw_pts = {n: np.vstack([v.vertices for v in parts[n].values()])[::25] / 1000 for n in ARM[2:]}
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("LM_foot", "LR_foot", "RM_foot", "RR_foot")]
    face_x = max(float(v.bounds[1, 0]) for k, v in parts["base_link"].items() if k.startswith(("face", "shell"))) / 1000

    def pose(q):
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        for j, v in q.items():
            if j in jadr:
                d.qpos[jadr[j]] = v
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

    def mirrored(arm):
        q = dict(base_q)
        for j, v in arm.items():
            q[j] = v
            q["R" + j[1:]] = v if j.endswith("J1_joint") else -v            # the roll turns the same way both sides
        q["LF_J4_joint"] = q["RF_J4_joint"] = 0.0
        return q

    pose(base_q)
    floor = min(float(d.geom_xpos[g][2]) for g in feet) - 0.004            # the toes' centres sit ~4 mm up
    shoulder = d.xpos[bid["LF_shoulder_link"]].copy()
    rows = []
    for vals in itertools.product(*GRID.values()):
        arm = dict(zip(GRID, vals))
        q = mirrored(arm)
        pose(q)
        pts = np.vstack([d.xpos[bid[n]] + claw_pts[n] @ d.xmat[bid[n]].reshape(3, 3).T for n in ARM[2:]])
        hand = np.vstack([d.xpos[bid[n]] + claw_pts[n] @ d.xmat[bid[n]].reshape(3, 3).T for n in ARM[3:]])
        up = float(hand[:, 2].min()) - floor                          # the claw's lowest point
        behind = float(hand[:, 0].min()) + 0.010                  # the claw (palm, finger) at most 10 mm behind the face
        elbow_out = float(d.xpos[bid["LF_forearm_link"]][1] - shoulder[1])
        if up < MIN_UP or behind < face_x or elbow_out < 0:
            continue
        com = d.subtree_com[bid["base_link"]][:2]
        fp = np.array([d.geom_xpos[g][:2] for g in feet])
        hull = fp[[0, 1, 3, 2]]                                               # LM, LR, RR, RM: round the polygon
        cr = lambda u, v: u[0] * v[1] - u[1] * v[0]
        margin = min(float(cr(b - a, com - a) / np.linalg.norm(b - a)) for a, b in zip(hull, np.roll(hull, -1, 0)))
        rows.append((margin, up, behind, arm))
    print(f"{len(rows)} poses hold the claws {MIN_UP * 100:.0f} cm up, in front of the face (x {face_x * 1000:.0f} mm), "
          "elbows out")
    rows.sort(key=lambda r: -r[0])
    # clash test for the best ones, keeping a few distinct in J1
    rest_m = trimesh.collision.CollisionManager()
    arm_m = trimesh.collision.CollisionManager()
    for n in links:
        for k, v in parts[n].items():
            (arm_m if n.startswith(("LF_", "RF_")) and n not in ("LF_shoulder_link", "RF_shoulder_link")
             else rest_m).add_object(f"{n}/{k}", v)

    def clashes(q):
        pose(q)
        for n in links:
            T = np.eye(4)
            T[:3, :3] = d.xmat[bid[n]].reshape(3, 3)
            T[:3, 3] = d.xpos[bid[n]] * 1000
            for k in parts[n]:
                (arm_m if n.startswith(("LF_", "RF_")) and n not in ("LF_shoulder_link", "RF_shoulder_link")
                 else rest_m).set_transform(f"{n}/{k}", T)
        hit, cd = arm_m.in_collision_other(rest_m, return_data=True)
        pairs = {tuple(sorted(c.names)) for c in cd} if hit else set()
        own = {p for p in pairs if all(x.split("/")[0][:2] in ("LF", "RF") or x.startswith("base_link/LF") or
                                       x.startswith("base_link/RF") for x in p)}
        return sorted(p for p in pairs if p not in own and not all("cable" in x or "wires" in x for x in p))

    seat = set(map(tuple, clashes(mirrored({j: tree["home"][j] for j in GRID}))))   # the standing pose's own seats
    picks, used = [], []
    for margin, up, behind, arm in rows:
        j1 = round(math.degrees(arm["LF_J1_joint"]))
        if any(abs(j1 - u) < 40 for u in used):
            continue
        c = [p for p in clashes(mirrored(arm)) if p not in seat]
        if c:
            continue
        picks.append((margin, up, behind, arm))
        used.append(j1)
        if len(picks) == 3:
            break
    for i, (margin, up, behind, arm) in enumerate(picks):
        print(f"  {chr(65 + i)}: " + ", ".join(f"{j[3:5]} {math.degrees(v):+.0f}" for j, v in arm.items())
              + f" deg; claws {up * 100:.1f} cm up, centre of mass {margin * 1000:.1f} mm inside the four feet")
    json.dump([{"arm": {j: float(v) for j, v in a.items()}, "margin_mm": mg * 1000, "claws_up_cm": u * 100}
               for mg, u, b, a in picks], open(OUT / "raised_arms.json", "w"), indent=1)

    # pictures: each pick from the front-left, the robot standing
    spec = mujoco.MjSpec.from_file(str(OUT / "mjcf" / "crab_hd1910.xml"))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 900, 900
    rm = spec.compile()
    rd = mujoco.MjData(rm)
    r = mujoco.Renderer(rm, 520, 620)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, max(1, len(picks)), figsize=(6.2 * max(1, len(picks)), 5.4))
    axs = np.atleast_1d(axs)
    for ax, (i, (margin, up, behind, arm)) in zip(axs, enumerate(picks)):
        q = mirrored(arm)
        rd.qpos[:] = 0
        rd.qpos[2] = -floor
        rd.qpos[3] = 1.0
        for j, v in q.items():
            jid = mujoco.mj_name2id(rm, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jid >= 0:
                rd.qpos[rm.jnt_qposadr[jid]] = v
        mujoco.mj_forward(rm, rd)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.03, 0.0, 0.09]
        cam.distance, cam.azimuth, cam.elevation = 0.62, -150, -18
        r.update_scene(rd, cam)
        ax.imshow(r.render())
        ax.set_axis_off()
        ax.set_title(f"{chr(65 + i)}: " + ", ".join(f"{j[3:5]} {math.degrees(v):+.0f}" for j, v in arm.items())
                     + f"\nclaws {up * 100:.1f} cm up, CoM {margin * 1000:.0f} mm inside the feet", fontsize=10)
    fig.suptitle("Raised-arm poses for the claws-up tasks (left arm's angles; the right mirrors; middle hips turned "
                 f"forward {math.degrees(MID_YAW):.0f} deg)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "pictures" / "raised_arms.png", dpi=80)
    print(OUT / "pictures" / "raised_arms.png")


if __name__ == "__main__":
    main()
