"""Search leg standing poses that lower the worst holding torque (MuJoCo, out_lite model)."""
import itertools, json, sys
import mujoco, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "out_lite")
tree = json.loads((out / "tree.json").read_text())
HOME = tree["home"]
m = mujoco.MjModel.from_xml_path(str(out / "mjcf" / "crab_bot.xml"))


def stand(q):
    d = mujoco.MjData(m)
    for j, v in q.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        lo, hi = m.jnt_range[jid]
        v = float(np.clip(v, lo, hi))
        d.qpos[m.jnt_qposadr[jid]] = v
        d.ctrl[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j)] = v
    d.qpos[2] += 0.03
    for _ in range(2000):
        mujoco.mj_step(m, d)
    tq = np.abs(d.actuator_force)
    names = {m.geom(g).name for i in range(d.ncon) for g in (d.contact[i].geom1, d.contact[i].geom2)}
    feet = sum(1 for n in names if n.endswith(("_foot", "_pad")))
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2), -1, 1)))
    body_contact = any(n == "" or n.startswith("base") for n in names) and False
    return tq.max(), m.actuator(int(tq.argmax())).name, d.qpos[2] * 1000, tilt, feet


base = stand(HOME)
print(f"HOME: max {base[0]:.3f} N.m ({base[1]}), height {base[2]:.0f} mm, tilt {base[3]:.1f}, contacts {base[4]}")
best = (base[0], 0, 0, base)
for d1, d2 in itertools.product(np.linspace(-0.2, 0.9, 12), np.linspace(-1.0, 0.2, 13)):
    q = dict(HOME)
    for L in ("LM", "LR", "RM", "RR"):
        s = 1 if L[0] == "L" else -1
        q[f"{L}_J1_joint"] = HOME[f"{L}_J1_joint"] + s * d1
        q[f"{L}_J2_joint"] = HOME[f"{L}_J2_joint"] + s * d2
    r = stand(q)
    if r[4] >= 6 and r[2] >= 115 and r[3] < 4 and r[0] < best[0]:
        best = (r[0], d1, d2, r)
print(f"best: thigh {best[1]:+.2f} rad, knee {best[2]:+.2f} rad -> max {best[0]:.3f} N.m ({best[3][1]}), "
      f"height {best[3][2]:.0f} mm, tilt {best[3][3]:.1f}, contacts {best[3][4]}")
json.dump({"d_thigh": best[1], "d_knee": best[2], "max_nm": best[0], "height_mm": best[3][2]},
          open(out / "stance_search.json", "w"), indent=1)
