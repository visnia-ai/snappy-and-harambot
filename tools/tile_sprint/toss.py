"""An unoccluded, fixed-camera version of the throw for compositing over a live take."""

import sys
from math import cos, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

out = Path(bpy.data.filepath).parent
side = "--side" in sys.argv
scene = bpy.context.scene
scene.frame_set(259)
cam = scene.camera
cam.animation_data_clear()
cam.data.animation_data_clear()
az, el = (radians(-64), radians(20)) if side else (radians(-5), radians(10))
direction = Vector((cos(az) * cos(el), sin(az) * cos(el), sin(el)))
aim = Vector((1.398, -0.069, 0.186))
cam.location = aim + direction * 1.52
cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = 64.0
cam.data.dof.use_dof = False
for ob in scene.objects:
    if ob.type == "MESH" and ob.name != "Race banana":
        # Keep the room in indirect and reflection rays to match the colour of the race.
        ob.visible_camera = False
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.compression = 28
scene.frame_start = 249 if side else 259
scene.frame_end = scene.frame_start + 59
scene.render.resolution_x = scene.render.resolution_y = 1080
scene.cycles.samples = 4 if side else 6
folder = out / "toss"
folder.mkdir(exist_ok=True)
scene.render.filepath = str(folder) + "/"
# Check the entire geometry against the fixed camera before spending time rendering.
fruit = scene.objects["Race banana"]
verts = np.array([v.co[:] for v in fruit.data.vertices])
bounds = {}
for n in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(n)
    local = np.array(cam.matrix_world.inverted() @ fruit.matrix_world)
    eye = np.einsum("ij,kj->ki", local[:3, :3], verts) + local[:3, 3]
    coords = eye[:, :2] * (64.0 / 36.0) / -eye[:, 2:] + 0.5
    assert min(coords.min(), 1.0 - coords.max()) > 0.047, (
        n,
        coords.min(),
        coords.max(),
    )
    if side:
        # Render only the region occupied by the prop, retaining a fixed, full-size frame.
        scene.render.use_border = True
        scene.render.use_crop_to_border = False
        bounds[n] = [*coords.min(0) - 0.034, *coords.max(0) + 0.034]
if side or "--test" in sys.argv:
    scene.render.use_persistent_data = True
    for n in (260, 276, 289, 302) if "--test" in sys.argv else bounds:
        scene.frame_set(n)
        if side:
            for key, value in zip(
                ("border_min_x", "border_min_y", "border_max_x", "border_max_y"),
                bounds[n],
                strict=True,
            ):
                setattr(scene.render, key, float(value))
        scene.render.filepath = str(folder / f"{n:04d}.png")
        bpy.ops.render.render(write_still=True)
else:
    bpy.ops.render.render(animation=True)
