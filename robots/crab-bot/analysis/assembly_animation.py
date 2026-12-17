"""Animate how the Mini's servos are mounted, with every screw highlighted, to show where the screw count comes from.

    cd robots/crab-bot && ../../.venv/bin/python analysis/assembly_animation.py   -> out_mini/animations/servo_mounting.mp4

Four scenes, one per way a servo is held, then a count of the whole robot:
1. a body servo between the two plates, by both flanges;
2. two servos in a printed sleeve, by their front flanges;
3. a yoke bolted to both of a servo's discs (horn and idler);
4. a plate under a single horn (hip yaw), which carries the whole limb.
Geometry, screws and counts are read from the CAD (cad/crab_mini.py), not drawn by hand.
"""

from __future__ import annotations

import collections
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "cad"))
sys.path.insert(0, str(HERE.parents[1]))
import crab_mini as cad  # noqa: E402
from checks.common import to_mesh  # noqa: E402

W, H, FPS = 1280, 720, 30
SCREW_RGBA = (1.0, 0.78, 0.05, 1.0)
GHOST = 0.18                        # opacity of parts that are only context


def font(size):
    for f in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


F_TITLE, F_TEXT, F_COUNT = font(34), font(24), font(30)


def part(link, name):
    return next(it for it in cad.links[link].items if it.name == name)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Scene:
    """Parts as mocap bodies, so that each frame only moves them. Positions are mm in the scene's frame."""

    def __init__(self, items):
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
        spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
        spec.visual.headlight.diffuse = [0.62, 0.62, 0.62]
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.94, 0.94, 0.93], rgb2=[0.80, 0.80, 0.79], width=64, height=64)
        spec.worldbody.add_light(pos=[0.2, -0.2, 0.5], dir=[-0.4, 0.4, -1], diffuse=[0.35, 0.35, 0.35])
        self.names, self.base_rgba = [], []
        for k, (name, mesh, rgba) in enumerate(items):
            spec.add_mesh(name=f"m{k}", uservert=(mesh.vertices / 1000).ravel(),
                          userface=np.asarray(mesh.faces, np.int32).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            b = spec.worldbody.add_body(name=f"b{k}", mocap=True)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=list(rgba), contype=0, conaffinity=0)
            self.names.append(name)
            self.base_rgba.append(np.array(rgba, float))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.ren = mujoco.Renderer(self.model, H, W)
        self.cam = mujoco.MjvCamera()

    def frame(self, offsets: dict, alpha: dict, cam) -> np.ndarray:
        for k, n in enumerate(self.names):
            self.data.mocap_pos[k] = np.asarray(offsets.get(n, (0, 0, 0)), float) / 1000
            rgba = self.base_rgba[k].copy()
            rgba[3] = alpha.get(n, rgba[3])
            self.model.geom_rgba[k] = rgba
        mujoco.mj_forward(self.model, self.data)
        self.cam.lookat[:] = np.asarray(cam["lookat"]) / 1000
        self.cam.distance, self.cam.azimuth, self.cam.elevation = cam["distance"], cam["azimuth"], cam["elevation"]
        self.ren.update_scene(self.data, camera=self.cam)
        return self.ren.render()


def caption(img, title, text, count=None, total=None):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 96], fill=(24, 24, 24))
    d.text((28, 16), title, font=F_TITLE, fill=(255, 255, 255))
    d.text((28, 58), text, font=F_TEXT, fill=(205, 205, 200))
    if count is not None:
        d.rectangle([W - 330, H - 74, W - 20, H - 20], fill=(24, 24, 24))
        d.ellipse([W - 316, H - 60, W - 292, H - 36], fill=tuple(int(255 * c) for c in SCREW_RGBA[:3]))
        d.text((W - 280, H - 66), f"screws: {count} of {total}", font=F_COUNT, fill=(255, 255, 255))
    return np.asarray(im)


def screw_plan(names, axes, t0, t1, travel=14.0):
    """Screws arrive one after another between t0 and t1 seconds, each sliding in along its own axis."""
    n = len(names)
    slot = (t1 - t0) / max(n, 1)
    def at(t):
        off, done = {}, 0
        for i, nm in enumerate(names):
            f = ease((t - (t0 + i * slot)) / (slot * 0.9))
            off[nm] = -np.asarray(axes[nm]) * travel * (1 - f)
            done += f >= 1.0
        return off, done
    return at


def axes_of(link, names):
    """Screw axes from the fastener records. Names repeat across links (every sleeve has a J1_servo), so match the link."""
    fast = {f.name: f for f in cad.hw.FASTENERS if f.link == link}
    return {n: np.asarray(fast[n].axis) for n in names}


def camera(keys, t):
    """Camera at time t, eased between keyframes [(t, dict(lookat, distance, azimuth, elevation)), ...]."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t <= t1:
            f = ease((t - t0) / (t1 - t0))
            return {k: np.asarray(a[k], float) * (1 - f) + np.asarray(b[k], float) * f for k in a}
    return keys[-1][1]


def mesh_in(frame_link, link, item, T):
    m = to_mesh(part(link, item).solid, 0.05, 0.25)
    if link != frame_link:
        m.apply_transform(T)
    return m


def body_servo_scene():
    tag = "LM"
    screws = sorted(it.name for it in cad.links["base_link"].items if it.name.startswith(f"servo_{tag}_J0_") and "screw" in it.name)
    axes = axes_of("base_link", screws)
    Tw = cad.world_transforms(cad.HOME)
    horn = to_mesh(part(f"{tag}_hip_link", "J0_horn").solid, 0.05, 0.25)
    horn.apply_transform(Tw[f"{tag}_hip_link"])
    items = [("plate_bottom", to_mesh(part("base_link", "plate_bottom").solid, 0.08, 0.3), (0.32, 0.33, 0.36, 1)),
             ("plate_top", to_mesh(part("base_link", "plate_top").solid, 0.08, 0.3), (0.32, 0.33, 0.36, 1)),
             ("servo", to_mesh(part("base_link", f"servo_{tag}_J0").solid, 0.05, 0.25), (0.13, 0.13, 0.14, 1)),
             ("idler", to_mesh(part("base_link", f"servo_{tag}_J0_idler").solid, 0.05, 0.25), (0.75, 0.76, 0.78, 1)),
             ("horn", horn, (0.75, 0.76, 0.78, 1))]
    items += [(n, to_mesh(part("base_link", n).solid, 0.03, 0.2), SCREW_RGBA) for n in screws]
    sc = Scene(items)
    bottom = [n for n in screws if "_bottom_" in n]
    top = [n for n in screws if "_top_" in n]
    plan_b, plan_t = screw_plan(bottom, axes, 2.6, 4.6), screw_plan(top, axes, 6.0, 8.0)
    x, y = cad.P["LM"]
    above = dict(lookat=(x - 6, y, 4), distance=0.105, azimuth=125, elevation=-28)
    below = dict(lookat=(x - 6, y, -2), distance=0.105, azimuth=125, elevation=24)
    keys = [(0, above), (2.2, above), (2.9, below), (4.7, below), (5.4, above), (8.4, above),
            (10.5, dict(above, distance=0.16, elevation=-34))]
    frames = []
    for i in range(int(10.5 * FPS)):
        t = i / FPS
        off = {"servo": (0, 0, 45 * (1 - ease((t - 0.8) / 1.4))), "idler": (0, 0, 45 * (1 - ease((t - 0.8) / 1.4))),
               "horn": (0, 0, 45 * (1 - ease((t - 0.8) / 1.4))), "plate_top": (0, 0, 40 * (1 - ease((t - 4.9) / 0.9)))}
        ob, nb = plan_b(t)
        ot, nt = plan_t(t)
        off.update(ob)
        off.update(ot)
        alpha = {n: (1.0 if t > 2.6 else 0.0) for n in bottom} | {n: (1.0 if t > 6.0 else 0.0) for n in top}
        alpha["plate_top"] = 0.0 if t < 4.85 else 0.55
        alpha["plate_bottom"] = 0.7
        step = ("The servo drops into the bottom plate; its front flange rests on the plate" if t < 2.6 else
                f"{len(bottom)} screws up through the bottom plate into the front flange, on opposite corners" if t < 4.9 else
                "The top plate goes on over the rear flange" if t < 6.0 else
                f"{len(top)} down through the top plate into the rear flange, on the other diagonal")
        if t > 8.3:
            step = f"6 body servos x {len(screws)} = {6 * len(screws)} screws: the servos are the body's frame"
        frames.append(caption(sc.frame(off, alpha, camera(keys, t)), "1  A body servo (hip yaw) between the two plates", step,
                              nb + nt, len(screws)))
    return frames


def sleeve_scene():
    lk = "LM_thigh_link"
    screws = sorted(it.name for it in cad.links[lk].items if "flange_screw" in it.name)
    axes = axes_of(lk, screws)
    items = [("sleeve", to_mesh(part(lk, "thigh_shell").solid, 0.05, 0.25), (0.88, 0.86, 0.82, 1)),
             ("J1_servo", to_mesh(part(lk, "J1_servo").solid, 0.05, 0.25), (0.13, 0.13, 0.14, 1)),
             ("J2_servo", to_mesh(part(lk, "J2_servo").solid, 0.05, 0.25), (0.13, 0.13, 0.14, 1))]
    items += [(n, to_mesh(part(lk, n).solid, 0.03, 0.2), SCREW_RGBA) for n in screws]
    sc = Scene(items)
    s1 = [n for n in screws if n.startswith("J1")]
    s2 = [n for n in screws if n.startswith("J2")]
    p1, p2 = screw_plan(s1, axes, 3.0, 5.0, 18), screw_plan(s2, axes, 5.2, 7.2, 18)
    idler_side = dict(lookat=(-20, 18, 0), distance=0.13, azimuth=320, elevation=-24)   # camera at -x: servos come in
    rib_side = dict(lookat=(-10, 18, 0), distance=0.11, azimuth=205, elevation=-22)     # camera at +x: screws go in
    keys = [(0, idler_side), (2.4, idler_side), (3.1, rib_side), (9.5, dict(rib_side, distance=0.13))]
    frames = []
    for i in range(int(9.5 * FPS)):
        t = i / FPS
        off = {"J1_servo": (-48 * (1 - ease((t - 0.6) / 1.1)), 0, 0), "J2_servo": (-48 * (1 - ease((t - 1.6) / 1.1)), 0, 0)}
        o1, n1 = p1(t)
        o2, n2 = p2(t)
        off.update(o1)
        off.update(o2)
        alpha = {n: (1.0 if t > 3.0 else 0.0) for n in s1} | {n: (1.0 if t > 5.2 else 0.0) for n in s2}
        alpha["sleeve"] = 0.35
        step = ("Both servos slide in from the idler side until their front flanges meet the ribs" if t < 3.0 else
                f"{len(s1)} screws through the ribs into each servo's front flange, on opposite corners" if t < 7.4 else
                f"{len(screws)} per sleeve; with the shoulder and claw sleeves, {COUNTS['sleeve']} flange screws in the limbs")
        frames.append(caption(sc.frame(off, alpha, camera(keys, t)), "2  Two servos in a printed sleeve (thigh)", step, n1 + n2, len(screws)))
    return frames


def yoke_scene():
    lk = "LM_calf_link"
    screws = sorted(it.name for it in cad.links[lk].items if it.name.startswith("J2_") and "screw" in it.name)
    axes = axes_of(lk, screws)
    Tw = cad.world_transforms(cad.HOME)
    T = np.linalg.inv(Tw[lk]) @ Tw["LM_thigh_link"]
    items = [("sleeve", mesh_in(lk, "LM_thigh_link", "thigh_shell", T), (0.88, 0.86, 0.82, 1)),
             ("knee servo", mesh_in(lk, "LM_thigh_link", "J2_servo", T), (0.13, 0.13, 0.14, 1)),
             ("horn", to_mesh(part(lk, "J2_horn").solid, 0.05, 0.25), (0.75, 0.76, 0.78, 1)),
             ("idler", to_mesh(part(lk, "J2_idler").solid, 0.05, 0.25), (0.75, 0.76, 0.78, 1)),
             ("calf", to_mesh(part(lk, "calf_blade").solid, 0.05, 0.25), (0.86, 0.33, 0.24, 1)),
             ("foot", to_mesh(part(lk, "foot").solid, 0.05, 0.25), (0.14, 0.14, 0.15, 1))]
    items += [(n, to_mesh(part(lk, n).solid, 0.03, 0.2), SCREW_RGBA) for n in screws]
    sc = Scene(items)
    horn_s = [n for n in screws if "_horn_" in n]
    idl_s = [n for n in screws if "_idler_" in n]
    ph, pi = screw_plan(horn_s, axes, 3.4, 5.6, 16), screw_plan(idl_s, axes, 5.8, 6.9, 16)
    over = dict(lookat=(-16, 8, 0), distance=0.13, azimuth=70, elevation=-24)
    horn_end = dict(lookat=(-8, 2, 0), distance=0.10, azimuth=160, elevation=-16)    # camera at +x
    idler_end = dict(lookat=(-24, 2, 0), distance=0.10, azimuth=20, elevation=-16)   # camera at -x
    keys = [(0, over), (3.0, over), (3.6, horn_end), (5.5, horn_end), (6.0, idler_end), (7.2, idler_end),
            (8.0, dict(over, distance=0.15))]
    frames = []
    for i in range(int(10.0 * FPS)):
        t = i / FPS
        f_disc = ease((t - 0.4) / 1.0)
        f_calf = ease((t - 1.8) / 1.2)
        off = {"horn": (14 * (1 - f_disc), 0, 0), "idler": (-14 * (1 - f_disc), 0, 0),
               "calf": (0, 60 * (1 - f_calf), 0), "foot": (0, 60 * (1 - f_calf), 0)}
        oh, nh = ph(t)
        oi, ni = pi(t)
        off.update(oh)
        off.update(oi)
        alpha = {n: (1.0 if t > 3.4 else 0.0) for n in horn_s} | {n: (1.0 if t > 5.8 else 0.0) for n in idl_s}
        alpha["sleeve"] = GHOST
        step = ("The servo's own discs go on its two shafts (each with its centre screw, supplied with the servo)" if t < 1.8 else
                "The yoke straddles the servo: its arms spread about 2 mm to pass the hubs (here they pass through)" if t < 3.4 else
                f"{len(horn_s)} screws into the horn, which carries the joint's torque; its hub centres the arm" if t < 5.8 else
                f"{len(idl_s)} into the idler disc, which turns freely; its hub keeps the arm on the axis" if t < 7.2 else
                f"{len(screws)} per two-disc joint, {COUNTS['two']} such joints: {COUNTS['two_screws']} screws")
        frames.append(caption(sc.frame(off, alpha, camera(keys, t)), "3  A yoke on both discs of a servo (knee)", step, nh + ni, len(screws)))
    return frames


def single_horn_scene():
    lk = "LM_hip_link"
    screws = sorted(it.name for it in cad.links[lk].items if it.name.startswith("J0_horn_screw"))
    axes = axes_of(lk, screws)
    Tw = cad.world_transforms(cad.HOME)
    T = np.linalg.inv(Tw[lk]) @ Tw["base_link"]
    items = [("servo", mesh_in(lk, "base_link", "servo_LM_J0", T), (0.13, 0.13, 0.14, 1)),
             ("plate", mesh_in(lk, "base_link", "plate_bottom", T), (0.32, 0.33, 0.36, 1)),
             ("horn", to_mesh(part(lk, "J0_horn").solid, 0.05, 0.25), (0.75, 0.76, 0.78, 1)),
             ("coxa", to_mesh(part(lk, "coxa_bracket").solid, 0.05, 0.25), (0.88, 0.86, 0.82, 1))]
    items += [(n, to_mesh(part(lk, n).solid, 0.03, 0.2), SCREW_RGBA) for n in screws]
    sc = Scene(items)
    plan = screw_plan(screws, axes, 3.0, 5.4, 14)
    below = dict(lookat=(0, 6, -3), distance=0.11, azimuth=115, elevation=28)
    keys = [(0, below), (6.0, below), (8.0, dict(below, distance=0.15, elevation=20))]
    frames = []
    for i in range(int(8.0 * FPS)):
        t = i / FPS
        off = {"horn": (0, 0, -15 * (1 - ease((t - 0.3) / 0.9))), "coxa": (0, 0, -40 * (1 - ease((t - 1.5) / 1.2)))}
        o, n = plan(t)
        off.update(o)
        alpha = {k: (1.0 if t > 3.0 else 0.0) for k in screws} | {"plate": GHOST, "servo": 0.6}
        step = ("The horn goes on the hip-yaw servo's shaft (with its centre screw, supplied with the servo)" if t < 1.3 else
                "The coxa's plate goes under the horn; the hub fits its keyhole" if t < 3.0 else
                f"{len(screws)} screws up into the horn: it alone carries the leg's bending as well as the torque" if t < 5.8 else
                f"{COUNTS['one']} joints hang on a single horn (hip yaw, shoulder yaw, arm roll): {COUNTS['one_screws']} screws")
        frames.append(caption(sc.frame(off, alpha, camera(keys, t)), "4  A plate under a single horn (hip yaw)", step,
                              n, len(screws)))
    return frames


def table_card(title, rows, foot, seconds, widths=(60, 470, 590)):
    frames = []
    for i in range(int(seconds * FPS)):
        im = Image.new("RGB", (W, H), (34, 34, 33))
        d = ImageDraw.Draw(im)
        d.text((60, 50), title, font=F_TITLE, fill=(255, 255, 255))
        for r, row in enumerate(rows):
            yy = 140 + 64 * r
            head = r == 0
            for c, cell in enumerate(row):
                d.text((widths[c], yy + (4 if c == len(row) - 1 and not head else 0)), cell,
                       font=F_TEXT if head or c == len(row) - 1 else F_COUNT,
                       fill=(170, 170, 165) if head else (255, 255, 255) if c < len(row) - 1 else (205, 205, 200))
        for k, line in enumerate(foot):
            d.text((60, 520 + 36 * k), line, font=F_TEXT, fill=(225, 225, 220))
        frames.append(np.asarray(im))
    return frames


def screw_counts():
    """Screws per kind of mounting, from the CAD's items."""
    import re
    joints = collections.defaultdict(collections.Counter)
    sleeve = body = 0
    for n in cad.order:
        for it in cad.links[n].items:
            if not it.bom.startswith("screw"):
                continue
            m = re.match(r"(J\d)_(horn|idler)_screw", it.name)
            if m:
                joints[(n, m.group(1))][m.group(2)] += 1
            elif it.name.startswith("servo_"):
                body += 1
            else:
                sleeve += 1
    two = [v for v in joints.values() if v["idler"]]
    one = [v for v in joints.values() if not v["idler"]]
    return dict(two=len(two), two_screws=sum(sum(v.values()) for v in two), one=len(one),
                one_screws=sum(sum(v.values()) for v in one), sleeve=sleeve, body=body)


BEFORE = {"two_screws": 84, "one_screws": 32, "sleeve": 64, "body": 48}      # the first layout, 2026-10-14


def summary_frames():
    c = COUNTS
    total = c["two_screws"] + c["one_screws"] + c["sleeve"] + c["body"]
    now = [("Where", "Screws", "What they do"),
           (f"{c['two']} two-disc joints", str(c["two_screws"]),
            f"{cad.HORN_PAIRED} on the horn carry the torque, {cad.IDLER_N} on the idler holds the far arm"),
           (f"{c['one']} one-disc joints", str(c["one_screws"]), f"{cad.HORN_ALONE} on the horn carry torque and the limb's bending"),
           ("16 servos in sleeves", str(c["sleeve"]), "2 per front flange, opposite corners; the sleeve takes the torque"),
           ("6 body servos", str(c["body"]), "2 per flange, on opposite diagonals: they are the body's frame"),
           ("Servos in total", str(total), f"{total / 22:.1f} per servo; boards and shell add about 20")]
    old = sum(BEFORE.values())
    diff = [("Where", "Before", "Now", "Why it still holds"),
            ("Two-disc joints", str(BEFORE["two_screws"]), str(c["two_screws"]), "both yoke arms share the bending"),
            ("One-disc joints", str(BEFORE["one_screws"]), str(c["one_screws"]), "unchanged: one horn takes the limb"),
            ("Sleeves", str(BEFORE["sleeve"]), str(c["sleeve"]), "the sleeve walls take the case's torque"),
            ("Body servos", str(BEFORE["body"]), str(c["body"]), "both plates still held at every servo"),
            ("Total, servos", str(old), str(total), "")]
    return (table_card("Where the screws go", now,
                       ["Every servo is both a joint and a piece of the frame, so each is held twice:",
                        "its case by flange screws, and the part it moves by disc screws."], 6.5)
            + table_card("Before and after the lean layout", diff,
                         [f"About {total + 20} screws in all instead of about {old + 20}.",
                          "Stall torque 0.44 N.m on 2 horn screws at 5 mm radius: 44 N each, about 9 MPa on the PLA."],
                         7.0, widths=(60, 390, 520, 640)))


COUNTS = screw_counts()


def main():
    out = HERE / "out_mini" / "animations"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("scene_*.png"):
        old.unlink()
    scenes = [body_servo_scene(), sleeve_scene(), yoke_scene(), single_horn_scene(), summary_frames()]
    path = out / "servo_mounting.mp4"
    ff = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264",
                           "-crf", "20", str(path)], stdin=subprocess.PIPE)
    for frames in scenes:
        for f in frames:
            ff.stdin.write(np.ascontiguousarray(f).tobytes())
    ff.stdin.close()
    ff.wait()
    for k, frames in enumerate(scenes, 1):          # stills for the picture check
        for share in (0.45, 0.85):
            Image.fromarray(frames[int(share * (len(frames) - 1))]).save(out / f"scene_{k}_{int(share * 100)}.png")
    print(path, f"{sum(map(len, scenes)) / FPS:.0f} s", COUNTS)


if __name__ == "__main__":
    main()
