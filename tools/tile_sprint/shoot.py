"""Render the simulation in Blender. Full height 9:16 with a centred 1:1 extraction."""

import argparse
import json
import sys
import time
from math import cos, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "out/tile-sprint"
sys.path[:0] = [str(HERE), str(ROOT / "robots/harambot-v1.1/social/banana")]
from circuit import ball, paint, room
from workshop import material, mesh, robot, scene


def snappy(take, extra=0, pickup=0):
    folder = ROOT / "robots/crab-hd1910-hang/out/studio"
    parts = json.loads((folder / "parts.json").read_text())["parts"]
    binary = (folder / "parts.bin").read_bytes()
    red = material("Vermilion PLA", "f12e20", 0.36)
    face = material("Face glass", "0a1424", 0.42, 0.08)
    face.node_tree.nodes["Principled BSDF"].inputs[
        "Specular IOR Level"
    ].default_value = 0.095
    black = material("Graphite", "1f2431", 0.40)
    steel = material("Fasteners", "97a1ae", 0.29, 0.78)
    ivory = material("Pale ABS", "eee5cd", 0.48)
    colors = [red, face, black, steel, ivory]
    for b, name in enumerate(take["bodies"]):
        if b == 0:
            continue
        vs, fs, ms = [], [], []
        offset = 0
        for p in parts:
            if p["body"] != name:
                continue
            label = p["name"].split("/")[-1]
            # Enclosed boards are invisible through the opaque crab shell.
            if (
                name == "base_link"
                and label not in ("plate_bottom", "shell_face", "shell_dome")
                and not any(part in label for part in ("servo", "bearing", "_horn"))
            ):
                continue
            v = np.frombuffer(binary, "<f4", p["nvert"] * 3, p["offset"]).reshape(-1, 3)
            f = np.frombuffer(
                binary, "<i4", p["nface"] * 3, p["offset"] + v.size * 4
            ).reshape(-1, 3)
            local = np.einsum(
                "ij,jk->ik", v * 0.001 - take["rest"][b], take["basis"][b]
            )
            assert np.isfinite(local).all()
            tint = p["color"][0]
            key = (
                1
                if label == "shell_face"
                else 0
                if tint == 0.76
                else 3
                if tint == 0.42
                else 4
                if tint > 0.85
                else 2
            )
            vs.append(local)
            fs.append(f + offset)
            ms.append(np.full(len(f), key))
            offset += len(v)
        obj = mesh(str(name), np.vstack(vs), np.vstack(fs), colors, np.concatenate(ms))
        obj.rotation_mode = "QUATERNION"
        last = None
        for i, (loc, rot) in enumerate(zip(take["xyz"][:, b], take["rot"][:, b])):
            obj.location = loc
            quat = Matrix(rot).to_quaternion()
            if last is not None:
                quat.make_compatible(last)
            obj.rotation_quaternion = last = quat
            obj.keyframe_insert(data_path="location", frame=i)
            obj.keyframe_insert(data_path="rotation_quaternion", frame=i)
    parent = bpy.data.objects["base_link"]

    def spot(p, d, m):
        ob = ball((np.array(p) - take["rest"][1]) @ take["basis"][1], d, m, 32)
        ob.parent = parent
        ob.rotation_euler.y = radians(-20)
        return ob

    for side in (-1, 1):
        spot([0.07526, 0.0155 * side, 0.11856], [0.0016, 0.00945, 0.00945], face)
        pupil = spot(
            [0.0764, 0.0155 * side, 0.11896],
            [0.00142, 0.00821, 0.00821],
            paint("45f7ff", 2.4),
        )
        looks = (
            [(231, 1), (235, 0.29), (242, 0.48), (257, 0.48), (264, 1)] if extra else []
        )
        if pickup:
            looks = [
                (237, 1),
                (240, 0.10),
                (242, 1),
                (250, 1),
                (254, 0.53),
                (259, 1),
                *((i + pickup, s) for i, s in looks),
            ]
        for index, scale in [
            (0, 1),
            (29, 1),
            (31, 0.06),
            (33, 1),
            *looks,
            (367 + extra, 1),
            (369 + extra, 0.065),
            (371 + extra, 1),
        ]:
            if side == 1 and index > 360:
                scale = 1
            pupil.scale.z = 0.00821 * scale
            pupil.keyframe_insert(data_path="scale", frame=index)
    spot([0.08055, 0, 0.10444], [0.0014, 0.0047, 0.0047], steel)
    spot([0.0813, 0, 0.10478], [0.0013, 0.0037, 0.0037], face)
    spot([0.0825, -0.001, 0.10567], [0.00025, 0.00072, 0.00072], paint("a0eafa", 0.6))


def prize(data, pickup=0):
    """Whole banana from the previous short. Keep the bent stem and dark blossom."""
    from fruit import skin, whole

    ob = whole(
        skin(), material("Stalk", "acb134", 0.52), material("Tip", "542611", 0.54)
    )
    ob.name = "Race banana"
    ob.animation_data_clear()
    ob.hide_viewport = ob.hide_render = False
    ob.data.transform(Matrix.Translation((0, 0, -0.0215)))
    verts = np.array([v.co[:] for v in ob.data.vertices])
    ob.rotation_mode = "QUATERNION"
    last = None
    for i, (p, r, scale) in enumerate(zip(data["xyz"], data["rot"], data["scale"])):
        if i < 234 + pickup or i > 350 + pickup:
            continue
        # Settle the actual curved surface on the tiles, even during the bounce.
        height = -np.min(np.einsum("ni,i->n", verts, r[2])) * scale
        ob.location = (
            *p[:2],
            height + max(0, p[2] - 0.020) if i >= 289 + pickup else max(p[2], height),
        )
        q = Matrix(r).to_quaternion()
        if last is not None:
            q.make_compatible(last)
        ob.rotation_quaternion = last = q
        ob.scale = (scale,) * 3
        for key in ("location", "scale", "rotation_quaternion"):
            ob.keyframe_insert(data_path=key, frame=i)


def camera(data):
    lens = bpy.data.cameras.new("Race lens")
    cam = bpy.data.objects.new("Race camera", lens)
    scene.collection.objects.link(cam)
    scene.camera = cam
    lens.clip_start = 0.012
    lens.clip_end = 160
    lens.dof.use_dof = True
    lens.dof.aperture_blades = 7
    lens.sensor_fit = "HORIZONTAL"
    for i, rec in enumerate(data):
        x, y, z, a, b, w, f, ap, bias = rec
        a, b = radians(a), radians(b)
        vec = Vector((cos(a) * cos(b), sin(a) * cos(b), sin(b)))
        dist = w * f / 36
        cam.location = Vector((x, y, z)) + vec * dist
        cam.rotation_euler = (-vec).to_track_quat("-Z", "Y").to_euler()
        lens.lens = f
        lens.dof.focus_distance = dist + bias
        lens.dof.aperture_fstop = ap
        for key in ("location", "rotation_euler"):
            cam.keyframe_insert(data_path=key, frame=i)
        for key in ("lens", "dof.focus_distance", "dof.aperture_fstop"):
            lens.keyframe_insert(data_path=key, frame=i)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--test", type=int, nargs="+")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--banana", action="store_true")
    parser.add_argument("--fable", action="store_true")
    parser.add_argument("--pickup", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    if args.pickup:
        args.fable = True
    if args.fable:
        args.banana = True
        OUT = OUT / "banana" / "fable"
        if args.pickup:
            OUT = OUT / "arcade"
    elif args.banana:
        OUT = OUT / "banana"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.render.engine = "CYCLES"
    if not args.cpu:
        opts = bpy.context.preferences.addons["cycles"].preferences
        opts.compute_device_type = "METAL"
        opts.get_devices()
        for d in opts.devices:
            d.use = d.type == "METAL"
        if any(d.use for d in opts.devices):
            scene.cycles.device = "GPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.sample_clamp_indirect = 3
    scene.cycles.use_adaptive_sampling = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x = args.width
    scene.render.resolution_y = round(args.width * 16 / 9)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 8
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.08
    race = dict(np.load(OUT / "race.npz"))
    scene.render.fps = int(race["fps"])
    scene.frame_start = 0
    scene.frame_end = len(race["frame"]) - 1
    for i, label in zip(
        race["cuts"],
        race["labels"]
        if args.banana
        else [
            "Grid",
            "Snappy",
            "Harambot",
            "Go",
            "Breakaway",
            "Blue boost",
            "Pass",
            "Orange boost",
            "Neck and neck",
            "Run in",
            "Photo finish",
            "Victory",
        ],
    ):
        scene.timeline_markers.new(label, frame=int(i))
    robot(dict(np.load(OUT / "monkey.npz")))
    pickup = scene.frame_end - 539 if args.pickup else 0
    snappy(dict(np.load(OUT / "crab.npz")), scene.frame_end - 407, pickup)
    if args.banana:
        prize(dict(np.load(OUT / "banana.npz")), pickup)
    room()
    if args.pickup:
        # Reverse the physical lanes and the camera together, before adding any graphics.
        rig = bpy.data.objects.new("Opposite lanes", None)
        scene.collection.objects.link(rig)
        for obj in list(scene.objects):
            if obj != rig and obj.parent is None:
                obj.parent = rig
        rig.scale.y = -1
    camera(race["camera"])
    folder = OUT / ("proof" if args.test else "frames")
    folder.mkdir(exist_ok=True, parents=True)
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
        bpy.ops.wm.save_as_mainfile(
            filepath=str(OUT / "Tile-Sprint.blend"), compress=True
        )
    then = time.monotonic()
    end = scene.frame_end if args.end is None else args.end
    for i, n in enumerate(args.test or range(args.start, end + 1)):
        scene.frame_set(n)
        scene.render.filepath = str(folder / f"{n:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(
            f"Frame {n} in {time.monotonic() - then:.1f}s for {i + 1} frames",
            flush=True,
        )


if __name__ == "__main__":
    main()
