"""The README's opening picture: Snappy v1 and Harambot v1.1 in one MuJoCo world, greeting each other.

    .venv/bin/python -m tools.readme_picture            # writes docs/images/snappy-and-harambot.gif
    .venv/bin/python -m tools.readme_picture --still 3.2 --out pose.png
    .venv/bin/python -m tools.readme_picture --robots   # one still per robot for the README's table

Both models are the ones their CAD generates (rebuild the robots first). The motion is scripted joint targets
followed by the models' own position actuators under MuJoCo's physics: no trained policy is involved. Snappy's eyes
are drawn on its two round screens, which are plain parts in the design: what a real screen would show is not
modelled anywhere else.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gym"))
from robogym.visuals import read_glb, read_glb_parts  # noqa: E402

SNAPPY = ROOT / "robots/crab-hd1910-hang/out"
HARAMBOT = ROOT / "robots/harambot-v1.1/mico-mujoco/mico/assets/mico.xml"
OUT = ROOT / "docs/images/snappy-and-harambot.gif"
G = mujoco.mjtGeom

GAP = 0.40                      # m between the two robots' origins
YAW = 0.6                       # rad each robot is turned towards the camera
LENGTH, FPS = 7.0, 20           # the loop, s and frames per s
SIZE = (800, 480)
EYE = (0.20, 0.95, 1.0, 1.0)


def _frame_quat(x, y, z) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).ravel())
    return q


def skin(spec: mujoco.MjSpec, folder: Path) -> None:
    """Draw each body with its coloured parts from the design's glTF export in place of its one plain mesh."""
    for body in spec.bodies:
        file = folder / f"{body.name}.glb"
        if not file.is_file():
            continue
        for geom in body.geoms:
            if geom.type == G.mjGEOM_MESH:
                geom.group = 4                                          # the plain mesh: simulated, not drawn
        for k, (rgba, verts, faces) in enumerate(read_glb(file)):
            name = f"skin_{body.name}_{k}"
            spec.add_mesh(name=name, uservert=verts.ravel(), userface=faces.ravel().astype(np.int32),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            body.add_geom(name=name, type=G.mjGEOM_MESH, meshname=name, rgba=rgba, contype=0, conaffinity=0,
                          group=2, mass=0.0)


def snappy_spec() -> tuple[mujoco.MjSpec, list[dict]]:
    """Snappy in its design's colours, with an eye drawn on each screen. Returns the eyes' frames too."""
    spec = mujoco.MjSpec.from_file(str(SNAPPY / "mjcf/crab_hd1910.xml"))
    skin(spec, SNAPPY / "glb")

    spec.add_material(name="screen", rgba=[0.02, 0.02, 0.03, 1], specular=0.6, shininess=0.9)
    spec.add_material(name="glow", rgba=EYE, emission=1.0, specular=0.0)
    spec.add_material(name="glint", rgba=[1, 1, 1, 1], emission=1.0, specular=0.0)
    base = spec.body("base_link")
    parts, eyes = read_glb_parts(SNAPPY / "glb/base_link.glb"), []
    for i in (0, 1):
        verts = parts[f"eye_display_{i}"][0]
        centre = (verts.min(0) + verts.max(0)) / 2
        normal = np.linalg.svd(verts - verts.mean(0))[2][-1]            # a disc's thin direction
        normal *= np.sign(normal[0])                                    # out of the face
        right = np.cross([0, 0, 1.0], normal)
        right /= np.linalg.norm(right)
        up = np.cross(normal, right)
        radius = np.abs((verts - centre) @ right).max()
        front = centre + normal * (np.abs((verts - centre) @ normal).max() + 0.0002)
        quat = _frame_quat(right, up, normal)
        base.add_geom(name=f"screen_{i}", type=G.mjGEOM_CYLINDER, size=[radius, 0.0002, 0], pos=front, quat=quat,
                      material="screen", contype=0, conaffinity=0, group=2, mass=0.0)
        for name, material in (("eye", "glow"), ("glint", "glint")):
            base.add_geom(name=f"{name}_{i}", type=G.mjGEOM_ELLIPSOID, size=[0.004, 0.004, 0.0002], pos=front,
                          quat=quat, material=material, contype=0, conaffinity=0, group=2, mass=0.0)
        eyes.append({"front": front, "right": right, "up": up, "normal": normal, "radius": radius})
    return spec, eyes


def stage(spec: mujoco.MjSpec, size: tuple[int, int] = SIZE) -> None:
    """One look for every picture: soft light with a shadow, a pale sky, a pale floor if the model has one."""
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth, spec.visual.global_.offheight = size[0] * 2, size[1] * 2
    spec.visual.map.znear = 0.02
    spec.visual.rgba.haze = [0.93, 0.94, 0.96, 1]
    for light in spec.lights:
        spec.delete(light)
    spec.worldbody.add_light(pos=[0.4, -0.9, 1.4], dir=[-0.15, 0.5, -0.85], diffuse=[0.75, 0.74, 0.70],
                             specular=[0.25, 0.25, 0.25], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.96, 0.97, 0.99], rgb2=[0.80, 0.86, 0.94], width=256, height=1536)
    for geom in spec.worldbody.geoms:
        if geom.type == G.mjGEOM_PLANE:
            geom.size = [0, 0, 0.01]                                    # no edge in sight
    for texture in spec.textures:
        if texture.name == "grid":
            texture.rgb1, texture.rgb2 = [0.93, 0.93, 0.92], [0.87, 0.88, 0.88]
    for material in spec.materials:
        if material.name == "grid":
            material.reflectance, material.texuniform, material.texrepeat = 0.12, True, [2.5, 2.5]


def build() -> tuple[mujoco.MjModel, list[dict]]:
    spec, eyes = snappy_spec()
    monkey = mujoco.MjSpec.from_file(str(HARAMBOT))
    # Snappy faces +x; Harambot's forward is -y, so a quarter turn puts them face to face
    spec.attach(monkey, prefix="h_", frame=spec.worldbody.add_frame())

    stage(spec)
    spec.worldbody.add_body(name="aim", pos=[GAP / 2 - 0.02, 0.03, 0.150], mocap=True)
    spec.worldbody.add_camera(name="shot", pos=[GAP / 2 - 0.02, -0.78, 0.23], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                              targetbody="aim", fovy=30)
    return spec.compile(), eyes


# ---------------------------------------------------------------- the script
def smooth(t: float, t0: float, t1: float) -> float:
    """0 before t0, 1 after t1, eased between."""
    x = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
    return x * x * (3 - 2 * x)


def pulse(t: float, t0: float, t1: float, ramp: float = 0.5) -> float:
    """1 between t0 and t1, eased in and out over `ramp`."""
    return smooth(t, t0, t0 + ramp) * (1 - smooth(t, t1 - ramp, t1))


def snappy_targets(t: float, home: dict) -> dict:
    """Snappy looks up at Harambot, lifts its left claw, waves it and snaps the finger."""
    q = dict(home)
    up = pulse(t, 0.6, 5.6, 1.0)
    wave = np.sin(2 * np.pi * 1.6 * (t - 1.6)) * pulse(t, 1.6, 4.8, 0.5)
    for joint, raised in (("LF_J0_joint", -0.40), ("LF_J1_joint", -3.03), ("LF_J2_joint", -1.20), ("LF_J3_joint", 0.30)):
        q[joint] = home[joint] * (1 - up) + raised * up
    q["LF_J0_joint"] -= 0.28 * wave
    q["LF_J3_joint"] -= 0.30 * wave
    q["LF_J4_joint"] = -0.9 * pulse(t, 1.6, 4.8, 0.4) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.2 * t))
    return q


def harambot_targets(t: float, sit: dict) -> dict:
    """Harambot, sitting, tilts its head at Snappy and waves its left hand back."""
    q = dict(sit)
    look = pulse(t, 0.3, 6.6, 0.8)
    q["h_neck_pitch"] = sit["h_neck_pitch"] + 0.38 * look
    q["h_neck_roll"] = 0.22 * pulse(t, 0.6, 2.4, 0.6) - 0.22 * pulse(t, 3.6, 5.6, 0.6)
    up = pulse(t, 2.2, 6.2, 0.7)
    wave = np.sin(2 * np.pi * 1.5 * (t - 2.9)) * pulse(t, 2.9, 5.9, 0.5)
    q["h_left_shoulder_pitch"] = sit["h_left_shoulder_pitch"] * (1 - up) + (-1.9) * up
    q["h_left_shoulder_roll"] = sit["h_left_shoulder_roll"] * (1 - up) + 0.55 * up + 0.30 * wave
    q["h_left_elbow"] = sit["h_left_elbow"] * (1 - up) + (-0.7) * up + 0.35 * wave
    return q


def eye_state(t: float) -> tuple[float, float, float, float]:
    """(openness 0..1, look right, look up, happy 0..1): blinks, a glance at the camera, a happy squint."""
    blink = max(np.exp(-((t - b) / 0.055) ** 2) for b in (0.45, 2.55, 2.85, 5.6))
    happy = pulse(t, 3.3, 5.0, 0.3)
    side = 0.0018 * (pulse(t, 5.5, 6.6, 0.3) - 0.6 * pulse(t, 0.0, 0.6, 0.3))
    lift = 0.0022 * pulse(t, 0.7, 5.3, 0.5)
    return 1 - blink, side, lift, happy


def set_eyes(model: mujoco.MjModel, eyes: list[dict], t: float) -> None:
    openness, side, lift, happy = eye_state(t)
    for i, e in enumerate(eyes):
        half_w = 0.0048 + 0.0006 * happy
        half_h = max(0.0005, (0.0062 - 0.0030 * happy) * openness)
        centre = e["front"] + e["normal"] * 0.0004 + e["right"] * side + e["up"] * (lift + 0.0012 * happy)
        gid = model.geom(f"eye_{i}").id
        model.geom_size[gid] = [half_w, half_h, 0.0002]
        model.geom_pos[gid] = centre
        gid = model.geom(f"glint_{i}").id
        show = 1.0 if openness > 0.6 and happy < 0.5 else 0.0
        model.geom_size[gid] = [0.0013 * show + 1e-6, 0.0013 * show + 1e-6, 0.0002]
        model.geom_pos[gid] = centre + e["normal"] * 0.0003 + e["right"] * 0.0017 + e["up"] * 0.0026


def simulate(still: float | None = None) -> list[np.ndarray]:
    model, eyes = build()
    data = mujoco.MjData(model)
    home = json.loads((SNAPPY / "tree.json").read_text())["home"]
    key = model.key("h_stand")
    sit = {model.joint(j).name: float(key.qpos[model.jnt_qposadr[j]]) for j in range(model.njnt)
           if model.joint(j).name.startswith("h_") and model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}

    def command(t: float) -> None:
        for name, value in {**snappy_targets(t, home), **harambot_targets(t, sit)}.items():
            act = model.actuator(name)
            data.ctrl[act.id] = np.clip(value, *act.ctrlrange)

    # start: Snappy at its home pose, Harambot in its sitting keyframe (the key holds the attached model's pose only)
    mujoco.mj_resetDataKeyframe(model, data, key.id)
    for name, value in home.items():
        data.qpos[model.joint(name).qposadr[0]] = value
    root = model.joint("root").qposadr[0]
    data.qpos[root:root + 7] = [0, 0, 0.0968, np.cos(-YAW / 2), 0, 0, np.sin(-YAW / 2)]
    # Harambot's forward is -y: a quarter turn faces it at Snappy, and both turn a little to the camera
    root, angle, was = model.joint("h_root").qposadr[0], -np.pi / 2 + YAW, np.zeros(4)
    mujoco.mju_mulQuat(was, np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]), data.qpos[root + 3:root + 7].copy())
    data.qpos[root:root + 2], data.qpos[root + 3:root + 7] = [GAP, 0.10], was
    command(0.0)
    while data.time < 1.5:                                              # let both settle on the floor
        mujoco.mj_step(model, data)
    start = data.time

    renderer = mujoco.Renderer(model, SIZE[1] * 2, SIZE[0] * 2)         # drawn at twice the size, then reduced
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    frames, times = [], ([still] if still is not None else [k / FPS for k in range(int(LENGTH * FPS))])
    for t in times:
        while data.time - start < t:
            command(data.time - start)
            mujoco.mj_step(model, data)
        set_eyes(model, eyes, t)
        mujoco.mj_kinematics(model, data)                               # the eyes' new places on the screens
        renderer.update_scene(data, camera="shot", scene_option=option)
        frames.append(np.asarray(Image.fromarray(renderer.render()).resize(SIZE, Image.LANCZOS)))
    renderer.close()
    return frames


def portraits() -> None:
    """One still of each robot for the README's table: docs/images/robot-<name>.png."""
    size = (480, 360)
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]

    def shoot(spec, name, pose, lookat, distance, azimuth, elevation, prepare=None):
        stage(spec, size)
        model = spec.compile()
        data = mujoco.MjData(model)
        pose(model, data)
        if prepare:
            prepare(model)
        mujoco.mj_forward(model, data)
        camera = mujoco.MjvCamera()
        camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = lookat, distance, azimuth, elevation
        with mujoco.Renderer(model, size[1] * 2, size[0] * 2) as renderer:
            renderer.update_scene(data, camera=camera, scene_option=option)
            out = OUT.with_name(f"robot-{name}.png")
            Image.fromarray(renderer.render()).resize(size, Image.LANCZOS).save(out, optimize=True)
        print(f"{out}  {out.stat().st_size / 1e3:.0f} kB")

    spec, eyes = snappy_spec()
    home = json.loads((SNAPPY / "tree.json").read_text())["home"]

    def snappy_home(model, data):
        for name, value in home.items():
            data.qpos[model.joint(name).qposadr[0]] = value
        data.qpos[:3] = [0, 0, 0.0968]
    shoot(spec, "snappy", snappy_home, [0.03, 0, 0.06], 0.52, 140, -18, prepare=lambda model: set_eyes(model, eyes, 1.2))

    spec = mujoco.MjSpec.from_file(str(HARAMBOT))
    spec.worldbody.add_geom(type=G.mjGEOM_PLANE, size=[3, 3, 0.01], rgba=[0.91, 0.91, 0.90, 1])
    shoot(spec, "harambot", lambda model, data: mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id),
          [0, 0, 0.150], 0.60, 60, -10)                                  # its forward is -y

    glasses = ROOT / "robots/agent-eyes/out"
    spec = mujoco.MjSpec.from_file(str(glasses / "v2/mjcf/agent_eyes_v2.xml"))     # the layout Studio shows
    shoot(spec, "agent-eyes", lambda model, data: None, [-0.054, 0, 0.243], 0.34, 150, -18)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--still", type=float, help="write one frame at this time (s) as a PNG instead of the loop")
    ap.add_argument("--robots", action="store_true", help="write the table's stills, one per robot, instead")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.robots:
        return portraits()
    frames = simulate(args.still)
    if args.still is not None:
        out = args.out or OUT.with_suffix(".png")
        Image.fromarray(frames[0]).save(out)
    else:
        out = args.out or OUT
        with tempfile.TemporaryDirectory() as tmp:
            for k, frame in enumerate(frames):
                Image.fromarray(frame).save(f"{tmp}/{k:04d}.png")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png",
                            "-filter_complex", "split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];"
                            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", str(out)],
                           check=True)
    print(f"{out}  {out.stat().st_size / 1e6:.2f} MB, {len(frames)} frame(s)")


if __name__ == "__main__":
    main()
