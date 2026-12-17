"""The parts of one leg and one arm: an exploded view (each part pulled off along the way it is fitted, labelled) and
every printed part on its own with its mass.

    .venv/bin/python robots/crab-hd1910-hang/analysis/parts_sheet.py
        -> out/pictures/parts_{leg,arm}_exploded.png, parts_{leg,arm}_pieces.png
"""
import sys
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
PICS = HERE / "out" / "pictures"

# (link, item names or prefixes, offset in that link's frame mm, label); items not listed stay where they are
LEG = [
    ("LM_hip_link", ("coxa_bracket", "cable_", "J0_horn"), (0, 0, 32), "coxa (printed), on the hip-yaw servo's horn"),
    ("LM_thigh_link", ("thigh_plates",), (18, 0, 0), "front plate (printed, white)"),
    ("LM_thigh_link", ("J1_servo", "J2_servo"), (0, 0, 0), "two servos (bought)"),
    ("LM_hip_link", ("J1_horn", "J1_disc"), (0, 0, 0), "horn and rear disc (part of the servo)"),
    ("LM_thigh_link", ("plug_", "wires_", "cable_"), (-12, 0, 0), "plugs and cables"),
    ("LM_thigh_link", ("thigh_rear",), (-26, 0, 0), "rear shell (printed): over plugs and cables"),
    ("LM_calf_link", ("calf_blade", "foot"), (0, 30, 0), "calf (printed) and its rubber foot"),
]
ARM = [
    ("LF_shoulder_link", ("shoulder_bracket", "J0_horn"), (0, 0, 30), "shoulder (printed), on the yaw servo's horn"),
    ("LF_shoulder_link", ("J1_servo", "J1_servo_disc"), (0, 0, 0), "roll servo (bought)"),
    ("LF_shoulder_link", ("plug_", "wires_", "cable_"), (0, -12, 0), "plugs and cables"),
    ("LF_shoulder_link", ("shoulder_rear",), (0, -28, 0), "shoulder rear shell (printed)"),
    ("LF_upper_arm_link", ("upper_arm_bracket", "cable_", "J1_horn"), (0, 16, 0), "upper arm (printed), on the roll horn"),
    ("LF_forearm_link", ("forearm_plates",), (18, 0, 0), "forearm front plate (printed, white)"),
    ("LF_forearm_link", ("J2_servo", "J3_servo"), (0, 0, 0), "elbow and wrist servos (bought)"),
    ("LF_upper_arm_link", ("J2_horn", "J2_disc"), (0, 0, 0), "horn and rear disc (part of the servo)"),
    ("LF_forearm_link", ("plug_", "wires_", "cable_"), (-12, 0, 0), "plugs and cables"),
    ("LF_forearm_link", ("forearm_rear",), (-26, 0, 0), "forearm rear shell (printed)"),
    ("LF_palm_link", ("palm_shell", "J4_servo", "J3_horn", "J3_disc", "plug_", "wires_", "cable_", "claw_pad"), (0, 26, 0),
     "palm and fixed jaw (printed), claw servo"),
    ("LF_palm_link", ("palm_rear",), (-24, 26, 0), "palm rear shell (printed)"),
    ("LF_finger_link", ("finger_jaw", "J4_"), (0, 26, 18), "finger (printed), the moving jaw"),
]


def main():
    sys.path.insert(0, str(HERE / "cad"))
    import crab_hd1910 as m
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from checks.pictures import _scene
    # a plain pose reads best: the leg's thigh out level and the calf straight down, the arm straight out (each cable
    # piece is drawn with the part it is laid in, so the pieces part at the joints here)
    pose = {j: 0.0 for j in m.HOME}
    pose.update({"LM_J2_joint": -1.57, "RM_J2_joint": 1.57})
    Tw = m.world_transforms(pose)

    def exploded(spec, prefix):
        items, groups = [], []
        claimed = set()
        for k, (ln, names, off, label) in enumerate(spec):
            T = Tw[ln].copy()
            T[:3, 3] += T[:3, :3] @ np.asarray(off, float)
            pts = []
            for it in m.links[ln].items:
                if it.name in m.LUMPS or (ln, it.name) in claimed or not it.name.startswith(names):
                    continue
                claimed.add((ln, it.name))
                mesh = m.item_mesh(ln, it)
                rgba = (0.08, 0.08, 0.08, 1) if it.name.startswith(("cable_", "wires_")) else tuple(it.color)
                items.append((f"{ln}/{it.name}", mesh, rgba, f"g{k}"))
                pts.append((T @ np.c_[mesh.vertices, np.ones(len(mesh.vertices))].T)[:3].T)
                Tw[f"g{k}"] = T
            if pts:
                groups.append((label, np.vstack(pts)))
        for ln in [n for n in m.order if n.startswith(prefix)]:            # the rest of the limb, in place
            for it in m.links[ln].items:
                if it.name in m.LUMPS or (ln, it.name) in claimed:
                    continue
                items.append((f"{ln}/{it.name}", m.item_mesh(ln, it), tuple(it.color), ln))
        return items, groups

    for name, spec, prefix, views in (("leg", LEG, "LM", [(215, -20), (35, -20)]), ("arm", ARM, "LF", [(215, -25), (35, -25)])):
        items, groups = exploded(spec, prefix)
        model = _scene(items, Tw)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        allp = np.vstack([g[1] for g in groups]) / 1000
        look = (allp.min(0) + allp.max(0)) / 2
        dist = 1.15 * float(np.linalg.norm(allp.max(0) - allp.min(0)))
        W, H = 1500, 1150
        ren = mujoco.Renderer(model, H, W)
        fovy = float(model.vis.global_.fovy)
        shots = []
        for az, el in views:
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, el
            ren.update_scene(data, camera=cam)
            img = ren.render()
            a, e = np.radians(az), np.radians(el)
            fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            eye = look - dist * fwd
            f = (H / 2) / np.tan(np.radians(fovy / 2))
            labels = []
            for label, pts in groups:
                c = pts.mean(0) / 1000 - eye
                labels.append((label, W / 2 + f * (c @ right) / (c @ fwd), H / 2 - f * (c @ up) / (c @ fwd)))
            shots.append(((az, el), img, labels))
        # every printed part on its own, and the servo as it comes from Feetech (its case, horn and rear disc)
        solo = []
        for ln, names, off, label in spec:
            for it in m.links[ln].items:
                if it.printable and it.name.startswith(names) and it.name not in m.LUMPS:
                    solo.append((it.name, [(m.item_mesh(ln, it), tuple(it.color))], it.mass_g, it.notes))
        sv_ln = "LM_thigh_link" if name == "leg" else "LF_forearm_link"
        sv = [it for it in m.links[sv_ln].items if it.name.endswith("_servo")][0]
        hn_ln = "LM_hip_link" if name == "leg" else "LF_upper_arm_link"
        hn = [it for it in m.links[hn_ln].items if it.name.endswith(("J1_horn", "J1_disc") if name == "leg" else ("J2_horn", "J2_disc"))]
        T_rel = np.linalg.inv(Tw[sv_ln]) @ Tw[hn_ln]
        parts = [(m.item_mesh(sv_ln, sv), tuple(sv.color))]
        for it in hn:
            mm = m.item_mesh(hn_ln, it).copy()
            mm.apply_transform(T_rel)
            parts.append((mm, tuple(it.color)))
        solo.append(("HD-1910 servo, as bought", parts, m.P["S_MASS"],
                     "bought: Feetech HD-1910-C001; the horn (front) and rear disc (grey) come fitted to it"))
        solo_imgs = []
        for nm, meshes, g, notes in solo:
            sm = _scene([(f"{nm}{k}", me, col, None) for k, (me, col) in enumerate(meshes)])
            sd = mujoco.MjData(sm)
            mujoco.mj_forward(sm, sd)
            r2 = mujoco.Renderer(sm, 520, 640)
            allv = np.vstack([me.vertices for me, _ in meshes])
            c = (allv.min(0) + allv.max(0)) / 2000
            ext = float(np.linalg.norm(np.ptp(allv, axis=0))) / 1000
            pair = []
            for az, el in ((215, -25), (35, -25)):
                cam = mujoco.MjvCamera()
                cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = c, 1.5 * ext, az, el
                r2.update_scene(sd, camera=cam)
                pair.append(r2.render())
            r2.close()
            solo_imgs.append((nm, g, np.ptp(allv, axis=0), notes, np.hstack(pair)))
        ren.close()
        from matplotlib.patches import Patch
        key = [Patch(fc=tuple(m.C["joint"])[:3], ec="#333", label="printed PLA, orange"),
               Patch(fc=tuple(m.C["shell"])[:3], ec="#333", label="printed PLA, white"),
               Patch(fc=tuple(m.C["servo"])[:3], ec="#333", label="bought: servo case"),
               Patch(fc=tuple(m.C["horn"])[:3], ec="#333", label="bought: horn and rear disc (fitted to the servo)"),
               Patch(fc=tuple(m.C["plug"])[:3], ec="#333", label="bought: cable plug"),
               Patch(fc=(0.08, 0.08, 0.08), ec="#333", label="bought: cable")]
        limb = "middle leg" if name == "leg" else "left arm"
        # (a) the exploded views, large
        fig, axs = plt.subplots(2, 1, figsize=(21, 19))
        for ax, ((az, el), img, labels) in zip(axs, shots):
            ax.imshow(img); ax.axis("off")
            ax.set_xlim(-620, W + 620); ax.set_ylim(H, 0)
            ax.set_title(f"from the {'front' if az > 180 else 'back'}", fontsize=17)
            sides = {"l": sorted([l_ for l_ in labels if l_[1] < W / 2], key=lambda t: t[2]),
                     "r": sorted([l_ for l_ in labels if l_[1] >= W / 2], key=lambda t: t[2])}
            for sd_, lst in sides.items():
                for j, (label, u, v) in enumerate(lst):
                    ty = H * (j + 1) / (len(lst) + 1)
                    ax.annotate(label, xy=(u, v), xytext=(-20 if sd_ == "l" else W + 20, ty), fontsize=14,
                                ha="right" if sd_ == "l" else "left", va="center",
                                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888"),
                                arrowprops=dict(arrowstyle="-", color="#333", lw=1.0))
        fig.legend(handles=key, loc="upper center", ncol=6, fontsize=14, bbox_to_anchor=(0.5, 0.965), frameon=False)
        fig.suptitle(f"The {limb} pulled apart (holder {m.P['HOLDER']}): every part moved off the way it is fitted", fontsize=19)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(PICS / f"parts_{name}_exploded.png", dpi=70)
        plt.close(fig)
        # (b) each part on its own
        cols = 2
        rows = (len(solo_imgs) + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(22, 5.4 * rows))
        for ax in np.ravel(axs):
            ax.axis("off")
        for ax, (nm, g, bb, notes, img) in zip(np.ravel(axs), solo_imgs):
            ax.imshow(img)
            short = notes.split(":", 1)[1].strip() if ":" in notes else notes
            body = "\n".join(textwrap.wrap(short, 88)[:2])
            ax.set_title(f"{nm}: {g:.1f} g, {bb[0]:.0f} x {bb[1]:.0f} x {bb[2]:.0f} mm (front, back)\n{body}", fontsize=13)
        total = sum(g for nm, g, *_ in solo_imgs if not nm.startswith("HD-1910"))
        fig.legend(handles=key, loc="lower center", ncol=6, fontsize=13, bbox_to_anchor=(0.5, 0.0), frameon=False)
        fig.suptitle(f"The {limb}'s parts one by one: printed {total:.0f} g, and the servo as it comes", fontsize=18)
        fig.tight_layout(rect=(0, 0.25 / rows, 1, 1 - 0.12 / rows))
        fig.savefig(PICS / f"parts_{name}_pieces.png", dpi=70)
        plt.close(fig)
        print(PICS / f"parts_{name}_exploded.png", PICS / f"parts_{name}_pieces.png")


if __name__ == "__main__":
    main()
