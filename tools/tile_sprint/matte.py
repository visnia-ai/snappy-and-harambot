"""Visible robot mattes for the separate floor graphics pass. Never saves over the scene."""

from pathlib import Path

import bpy
import numpy as np

OUT = Path(bpy.data.filepath).parent
scene = bpy.context.scene
crab = set(np.load(OUT / "crab.npz")["bodies"][1:])
monkey = set(np.load(OUT / "monkey.npz")["bodies"][1:])
assert all(bpy.data.objects.get(str(name)) is not None for name in crab | monkey)
for ob in scene.objects:
    if ob.type == "MESH":
        ident = ob.parent.name if ob.parent and ob.parent.type == "MESH" else ob.name
        ob.color = (
            int(ident in crab),
            int(ident in monkey),
            int(ident == "Race banana"),
            1,
        )
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.render_aa = "OFF"
style = scene.display.shading
style.light = "FLAT"
style.color_type = "OBJECT"
style.show_cavity = style.show_shadows = style.show_object_outline = False
style.show_specular_highlight = style.show_backface_culling = style.show_xray = False
scene.render.film_transparent = True
scene.world.color = (0, 0, 0)
scene.camera.data.dof.use_dof = False
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0
scene.render.dither_intensity = 0
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.compression = 55
(OUT / "masks").mkdir(exist_ok=True)
scene.render.filepath = str(OUT / "masks") + "/"
bpy.ops.render.render(animation=True)
