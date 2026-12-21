"""Blender 5.0 in background mode. Renderer and scrub-friendly camera timeline."""

import argparse
import sys
import time
from math import cos, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fruit import banana
from workshop import OUT, robot, scene, workshop


def ease(t):
    x = min(max(t, 0), 1)
    return x * x * (3 - 2 * x)


def setup(size, samples, cpu):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.render.engine = "CYCLES"
    if not cpu:
        opts = bpy.context.preferences.addons["cycles"].preferences
        opts.compute_device_type = "METAL"
        opts.get_devices()
        for d in opts.devices:
            d.use = d.type == "METAL"
        if any(d.use for d in opts.devices):
            scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.sample_clamp_indirect = 4
    scene.cycles.use_adaptive_sampling = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 12
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.18
    scene.world.use_nodes = False


def framing(n, fruit):
    # Centre, azimuth from -Y, elevation, horizontal field width at centre, lens,
    # f-stop and displacement of the focal plane relative to the centre.
    if n < 90:
        t = ease((n + 8) / 98)
        u = n / 89
        advance = max(0, (69 - n) / 69)
        return (
            [-0.069 * advance + 0.020 + 0.018 * t, 0.335 * advance - 0.013, 0.186 + 0.018 * t],
            -28 + 19 * t,
            5 - 2 * t,
            0.645 - 0.14 * u,
            48,
            4,
            -0.022,
        )
    if n < 120:
        t = (n - 90) / 29
        return ([0.016, -0.031, 0.305], 35 + 3 * t, -7, 0.241 - 0.031 * t, 64, 8, -0.054)
    if n < 147:
        t = (n - 120) / 26
        return (fruit + [0, 0, 0.046], 25 - 6 * t, 16, 0.362 - 0.063 * t, 59, 7.1, -0.008)
    if n < 164:
        t = (n - 147) / 16
        return ([0.059, -0.06, 0.297 - 0.006 * ease(t * 2)], 49, -10, 0.145 - 0.028 * t, 85, 11, -0.002)
    if n < 176:
        t = ease((n - 164) / 11)
        return (fruit + [0, 0, 0.04], 12, 9, 0.254 - 0.031 * t, 70, 9.0, -0.009)
    if n < 271:
        # Track the rush without feeding the camera the 50 Hz head oscillation.
        push = ease((n - 185) / 25)
        end = ease((n - 237) / 33)
        dist = float(
            np.interp(n, [176, 192, 201, 211, 247, 261, 270], [0.088, 0.122, 0.17, 0.262, 0.652, 0.817, 0.86])
        )
        return (
            fruit * (dist / np.linalg.norm(fruit)) + [0, 0, 0.184 - 0.04 * push - 0.019 * end],
            -7 + 13 * push + 5 * end,
            4 - 2 * push + 6 * end,
            0.63 + 0.054 * push - 0.17 * end,
            46,
            5.6,
            -0.02,
        )
    return (fruit + [0, 0, 0.074], 23, 24, 0.315, 62, 10, 0)


def camera(take):
    data = bpy.data.cameras.new("Storyboard")
    cam = bpy.data.objects.new("Camera", data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    data.clip_start = 0.012
    data.dof.use_dof = True
    data.dof.aperture_blades = 8
    data.sensor_fit = "HORIZONTAL"
    records = []
    for n in range(scene.frame_end + 1):
        center, az, el, width, lens, aperture, bias = framing(n, take["fruit"])
        a, b = radians(az), radians(el)
        vec = Vector((sin(a) * cos(b), -cos(a) * cos(b), sin(b)))
        distance = width * lens / 36
        cam.location = Vector(center) + vec * distance
        cam.rotation_euler = (-vec).to_track_quat("-Z", "Y").to_euler()
        data.lens = lens
        data.dof.focus_distance = distance + bias
        data.dof.aperture_fstop = aperture
        for key in ("location", "rotation_euler"):
            cam.keyframe_insert(data_path=key, frame=n)
        for key in ("lens", "dof.focus_distance", "dof.aperture_fstop"):
            data.keyframe_insert(data_path=key, frame=n)
        records.append([n, *cam.location, *center, az, el, width, lens, aperture, distance + bias])
    np.savetxt(
        OUT / "camera.csv",
        records,
        fmt="%.6f",
        delimiter=",",
        comments="",
        header="frame,x,y,z,aim_x,aim_y,aim_z,az_deg,el_deg,width_m,lens_mm,f_stop,focus_m",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    setup(args.size, args.samples, args.cpu)
    with np.load(OUT / "motion.npz") as f:
        take = dict(f)
    scene.frame_start = 0
    scene.frame_end = len(take["xyz"]) - 1
    scene.render.fps = int(take["fps"])
    for n, label in zip(take["cuts"], take["titles"]):
        scene.timeline_markers.new(str(label), frame=int(n))
    robot(take)
    workshop()
    camera(take)
    banana(take["fruit"])
    scene.frame_set(0)
    scene.render.filepath = "//frames/"
    if args.save:
        for screen in bpy.data.screens:
            for a in screen.areas:
                if a.type == "VIEW_3D":
                    a.spaces.active.region_3d.view_perspective = "CAMERA"
                    a.spaces.active.overlay.show_overlays = False
                    a.spaces.active.shading.color_type = "MATERIAL"
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "Harambot-Banana.blend"), compress=True)
    folder = OUT / ("proof" if args.frames else "frames")
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    for i, n in enumerate(
        args.frames or range(args.start, (scene.frame_end if args.end is None else args.end) + 1)
    ):
        scene.frame_set(n)
        scene.render.filepath = str(folder / f"{n:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {n}: {time.monotonic() - start:.1f} s for {i + 1} frames", flush=True)


if __name__ == "__main__":
    main()
