"""Print-colour variants for crab-hd1910-hang (2026-10-21, the user: the colours were never settled; full red, the
current two colours with the head in either, and other pairings). The printed parts fall into groups printed in one
colour each; every variant gives each group a Bambu PLA Basic colour (names from Bambu's range; the swatches here are
approximations of their colours, not measured), the visor and the TPU parts (toes, claw caps, grip strips) black, the
bought parts as they are. Each variant is rendered standing, from the front-left and from the side.

    .venv/bin/python robots/crab-hd1910-hang/analysis/colour_variants.py [more]  -> out/pictures/colours[_more]_*.png
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
from hang_compare import colour, glb_items  # noqa: E402

OUT = HERE / "out"
GROUPS = {                           # printed parts by the colour they print in
    "head": ["shell_dome"],
    "brackets": ["coxa_bracket", "calf_blade", "shoulder_bracket", "upper_arm_bracket", "battery_stop_front",
                 "battery_stop_rear"],
    "face frame": ["face_bracket"],
    "claws": ["palm_shell", "finger_jaw", "palm_rear"],
    "side plates": ["thigh_plates", "forearm_plates"],
    "rear covers": ["thigh_rear", "forearm_rear"],
    "body plates": ["plate_top", "plate_bottom"],
}
FALLBACK = {"face frame": "brackets", "claws": "brackets"}   # a variant that names neither: as its brackets
FIXED = {"shell_face": "Black", "foot": "TPU Black", "claw_pad": "TPU Black", "finger_cap": "TPU Black",
         "grip_strip": "TPU Black"}
HEX = {                              # Bambu PLA Basic: names as Bambu sells them; swatch codes as Bambu publishes them, from
    "Jade White": "FFFFFF",          # memory and approximate (Brown 9D432C, code 10800, confirmed on Bambu's forum,
    "Light Gray": "D1D3D5",          # 2026-10-21); real prints differ in sheen and shade
    "Gray": "8E9089", "Dark Gray": "545454", "Silver": "A6A9AA", "Black": "1A1A1A", "TPU Black": "171718",
    "Red": "C12E1F", "Maroon Red": "9D2235", "Orange": "FF6A13", "Pumpkin Orange": "FF9016",
    "Yellow": "F4EE2A", "Sunflower Yellow": "FEC600", "Gold": "E4BD68", "Bronze": "847D48",
    "Bambu Green": "00AE42", "Mistletoe Green": "3F8E43", "Bright Green": "BECF00",
    "Cyan": "0086D6", "Turquoise": "00B1B7", "Blue": "0A2989", "Cobalt Blue": "0056B8", "Blue Grey": "5B6579",
    "Purple": "5E43B7", "Indigo Purple": "482960", "Magenta": "EC008C", "Pink": "F55A74", "Hot Pink": "F5547C",
    "Beige": "F7E6DE", "Brown": "9D432C", "Cocoa Brown": "6F5034",
}
PLA = {k: tuple(int(v[i:i + 2], 16) / 255 for i in (0, 2, 4)) for k, v in HEX.items()}
PLA["Jade White"] = (0.94, 0.94, 0.92)   # (drawn a shade off pure white so the shading reads)
NOW = {"head": "Jade White", "brackets": "Red", "side plates": "Jade White", "rear covers": "Red",
       "body plates": "Dark Gray"}
VARIANTS = [
    ("1. Full red", {g: "Red" for g in GROUPS}),
    ("2. Until 2026-10-21: red and white, white head", NOW),
    ("3. Red and white, red head", dict(NOW, head="Red")),
    ("4. Red and black, red head (chosen 2026-10-21)", {"head": "Red", "brackets": "Red", "side plates": "Black", "rear covers": "Red",
                                    "body plates": "Black"}),
    ("5. Red and black, black head", {"head": "Black", "brackets": "Red", "side plates": "Black", "rear covers": "Red",
                                      "body plates": "Black"}),
    ("6. Black and red, red head", {"head": "Red", "brackets": "Black", "side plates": "Red", "rear covers": "Black",
                                    "body plates": "Black"}),
    ("7. Red and grey, red head", {"head": "Red", "brackets": "Red", "side plates": "Gray", "rear covers": "Red",
                                   "body plates": "Dark Gray"}),
    ("8. Red and grey, grey head", {"head": "Gray", "brackets": "Red", "side plates": "Gray", "rear covers": "Red",
                                    "body plates": "Dark Gray"}),
    ("9. Orange and white, orange head", {"head": "Orange", "brackets": "Orange", "side plates": "Jade White",
                                          "rear covers": "Orange", "body plates": "Dark Gray"}),
    ("10. Orange and black, black head", {"head": "Black", "brackets": "Orange", "side plates": "Black",
                                          "rear covers": "Orange", "body plates": "Black"}),
    ("11. Maroon and beige, maroon head", {"head": "Maroon Red", "brackets": "Maroon Red", "side plates": "Beige",
                                           "rear covers": "Maroon Red", "body plates": "Cocoa Brown"}),
    ("12. Red, black and white: white head", {"head": "Jade White", "brackets": "Red", "side plates": "Black",
                                              "rear covers": "Red", "body plates": "Black"}),
]

def two(head, brackets, plates, covers=None, body="Dark Gray"):
    return {"head": head, "brackets": brackets, "side plates": plates, "rear covers": covers or brackets,
            "body plates": body}


MORE = [                             # beyond red, black, orange and white
    ("13. Cobalt Blue and white, blue head", two("Cobalt Blue", "Cobalt Blue", "Jade White")),
    ("14. Cobalt Blue and Sunflower Yellow", two("Cobalt Blue", "Cobalt Blue", "Sunflower Yellow")),
    ("15. Turquoise and Light Gray", two("Turquoise", "Turquoise", "Light Gray")),
    ("16. Bambu Green and black, green head", two("Bambu Green", "Bambu Green", "Black", body="Black")),
    ("17. Mistletoe Green and Beige", two("Mistletoe Green", "Mistletoe Green", "Beige", body="Cocoa Brown")),
    ("18. Sunflower Yellow and black, yellow head", two("Sunflower Yellow", "Sunflower Yellow", "Black", body="Black")),
    ("19. Sunflower Yellow and Dark Gray, grey head", two("Dark Gray", "Sunflower Yellow", "Dark Gray")),
    ("20. Purple and Silver, purple head", two("Purple", "Purple", "Silver")),
    ("21. Indigo Purple and Gold, gold head", two("Gold", "Indigo Purple", "Gold")),
    ("22. Magenta and Light Gray, magenta head", two("Magenta", "Magenta", "Light Gray")),
    ("23. Blue Grey and Pumpkin Orange, blue-grey head", two("Blue Grey", "Pumpkin Orange", "Blue Grey")),
    ("24. Cyan and Dark Gray, cyan head", two("Cyan", "Cyan", "Dark Gray")),
    ("25. Cocoa Brown and Beige: coconut crab", two("Cocoa Brown", "Cocoa Brown", "Beige", body="Cocoa Brown")),
    ("26. Silver and Cobalt Blue, silver head", two("Silver", "Cobalt Blue", "Silver")),
    ("27. Gold and black, gold head", two("Gold", "Black", "Gold", body="Black")),
]
RG = {"head": "Red", "brackets": "Red", "claws": "Gold", "side plates": "Gold", "rear covers": "Red",
      "body plates": "Dark Gray"}
RED_GOLD = [                         # the user, 2026-10-21: red and gold, the claws gold
    ("28. Red, gold plates and claws, red head", RG),
    ("29. Red, gold claws only", dict(RG, **{"side plates": "Red"})),
    ("30. Red, gold plates, claws and face frame", dict(RG, **{"face frame": "Gold"})),
    ("31. Gold head, red limbs, gold claws", dict(RG, head="Gold", **{"side plates": "Red"})),
    ("32. Red, gold plates and claws, black body plates", dict(RG, **{"body plates": "Black"})),
    ("33. Maroon Red, gold plates and claws", dict(RG, head="Maroon Red", brackets="Maroon Red",
                                                  **{"rear covers": "Maroon Red"})),
]
SETS = {"first": VARIANTS, "more": MORE, "redgold": RED_GOLD}



def main():
    import matplotlib
    import mujoco
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tree = json.loads((OUT / "tree.json").read_text())
    links = [l["name"] for l in tree["links"]]
    info = {(it["link"], it["name"]): it for it in tree["items"]}
    m0 = mujoco.MjModel.from_xml_path(str(OUT / "mjcf" / "crab_hd1910.xml"))
    d0 = mujoco.MjData(m0)
    d0.qpos[3] = 1.0
    for j, v in tree["home"].items():
        jid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, j)
        if jid >= 0:
            d0.qpos[m0.jnt_qposadr[jid]] = v
    mujoco.mj_kinematics(m0, d0)
    feet = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("LM_foot", "LR_foot", "RM_foot", "RR_foot")]
    zf = min(d0.geom_xpos[g][2] for g in feet) - 0.004
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = spec.visual.global_.offheight = 1400
    spec.visual.headlight.ambient = [0.38] * 3
    spec.visual.headlight.diffuse = [0.55] * 3
    spec.worldbody.add_light(pos=[0.3, 0.4, 0.8], dir=[-0.35, -0.45, -1.0], diffuse=[0.45] * 3, castshadow=True)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01], pos=[0, 0, zf],
                            rgba=[0.80, 0.80, 0.80, 1])
    group_of = {n: g for g, names in GROUPS.items() for n in names}
    geoms = []                                  # (geom name, item name, bought colour)
    k = 0
    for n in links:
        b = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, n)
        R, t = d0.xmat[b].reshape(3, 3), d0.xpos[b]
        for name, mesh in glb_items(OUT, n).items():
            if name.startswith("wiring_body"):
                continue
            it = info.get((n, name)) or {"name": name, "printable": False}
            v = (mesh.vertices / 1000) @ R.T + t
            spec.add_mesh(name=f"m{k}", uservert=v.ravel(), userface=np.asarray(mesh.faces, np.int32).ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            spec.worldbody.add_geom(name=f"g{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", contype=0,
                                    conaffinity=0, rgba=list(colour(n, it)))
            geoms.append((f"g{k}", name, colour(n, it)))
            k += 1
    unknown = sorted({nm for _, nm, _ in geoms if (info.get(("", nm)) or {}).get("printable")} - set(group_of))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g, _, _ in geoms]
    printable = {nm for (ln, nm), it in info.items() if it["printable"]}
    missing = sorted(printable - set(group_of) - set(FIXED))
    if missing:
        raise SystemExit(f"printed parts in no group: {missing}")
    r = mujoco.Renderer(model, 620, 760)
    which = sys.argv[1] if len(sys.argv) > 1 else "first"
    variants = SETS[which]
    views = {"front-left": (150, -24, 0.50), "side": (100, -12, 0.55)}
    if which == "more":
        views = {"front-left": views["front-left"]}
    if which == "redgold":               # and the claw close up
        views["claw"] = (165, -28, 0.30)
    for vname, (az, el, dist) in views.items():
        cols = 3
        rows = (len(variants) + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(6.2 * cols, 6.3 * rows))
        for ax in axs.ravel():
            ax.set_axis_off()
        for ax, (title, scheme) in zip(axs.ravel(), variants):
            for i, (_, nm, bought) in zip(gid, geoms):
                if nm in FIXED:
                    rgb = PLA[FIXED[nm]]
                elif nm in group_of and nm in printable:
                    g = group_of[nm]
                    if g not in scheme:
                        g = "rear covers" if nm == "palm_rear" and "claws" not in scheme else FALLBACK.get(g, g)
                    rgb = PLA[scheme[g]]
                else:
                    rgb = bought[:3]
                model.geom_rgba[i] = [*rgb, 1.0]
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.15, 0.07, zf + 0.045] if vname == "claw" else [0.02, 0.0, zf + 0.075]
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            r.update_scene(data, cam)
            ax.imshow(r.render())
            short = {"head": "head", "brackets": "brackets", "side plates": "plates", "rear covers": "covers",
                     "body plates": "body", "claws": "claws", "face frame": "face frame"}
            legend = " · ".join(f"{short[g]} {c}" for g, c in scheme.items())
            ax.set_title(f"{title}\n{legend}", fontsize=8.5)
        fig.suptitle(f"Print colours ({vname}): Bambu PLA Basic names, swatches approximate; visor and TPU parts black",
                     fontsize=12, y=0.998)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        p = OUT / "pictures" / f"colours{'' if which == 'first' else '_' + which}_{vname.replace('-', '_')}.png"
        fig.savefig(p, dpi=85)
        print(p)


if __name__ == "__main__":
    main()
