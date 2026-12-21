"""Render unlit object labels through the actual animation camera without changing the saved .blend."""

from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parents[2]
out = root / "out_ios/film/banana/masks"
out.mkdir(exist_ok=True, parents=True)
scene = bpy.context.scene
take = np.load(root / "out_social/banana/motion.npz")
assert scene.frame_start == 0 and scene.frame_end + 1 == len(take["xyz"]) == 342
assert scene.render.resolution_x == scene.render.resolution_y == 1080

# The eyes have two printed colours. Keep their black rims and pupils separate
# from the whites. The pulp and skin also need distinct outlines in the last cut.
body = set(take["bodies"])
for ob in scene.objects:
    if ob.type != "MESH":
        continue
    if ob.name in body:
        for slot in ob.material_slots:
            mat = slot.material
            if mat.get("film_label"):
                continue
            r, g, b, _ = mat.diffuse_color
            if mat.name.startswith("Eyes"):
                label = (0, 1, 0) if r > 0.5 else (1, 1, 0)
            elif ob.name == "head" and r <= 0.0021 and g <= 0.0021 and b <= 0.0021:
                label = (1, 0, 1)
            else:
                label = (1, 0, 0)
            mat.diffuse_color = (*label, 1)
            mat["film_label"] = True
    elif ob.name.startswith(("Whole banana", "Loose peel", "Stem", "Fruit")):
        for slot in ob.material_slots:
            slot.material.diffuse_color = (0, int(ob.name.startswith("Fruit")), 1, 1)
    elif ob.name == "Mat":
        ob.data.materials[0].diffuse_color = (0, 0, 0, 1)
    else:
        # Remove animated visibility on crumbs as well as hiding the static set.
        ob.animation_data_clear()
        ob.hide_render = True

scene.render.engine = "BLENDER_WORKBENCH"
scene.display.render_aa = "OFF"
shade = scene.display.shading
shade.light = "FLAT"
shade.color_type = "MATERIAL"
shade.show_cavity = shade.show_shadows = shade.show_object_outline = False
shade.show_specular_highlight = False
shade.show_backface_culling = False
shade.show_xray = False
scene.camera.data.dof.use_dof = False
scene.world.color = (0, 0, 0)
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0
scene.render.film_transparent = True
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.compression = 12
scene.render.filepath = str(out / "mask")
bpy.ops.render.render(animation=True)
