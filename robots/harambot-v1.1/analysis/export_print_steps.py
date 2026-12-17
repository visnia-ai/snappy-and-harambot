"""Export every printed part of Harambot v1.1 as its own STEP file, in millimetres.

    robots/harambot-v1.1/.venv/bin/python robots/harambot-v1.1/analysis/export_print_steps.py

Run from the repository root using Harambot's existing OCP 7.8 runtime; its occ.py is not yet compatible with
the root environment's OCP 8. Each written STEP is read back to reject lost solids or material;
multipart eyes, ears and parts with a colour inlay (the torso shell's belly) also round-trip their named components' CAD RGB colors.

Writes out_print/step/ (gitignored, robots/*/out_*/): one STEP per printed part of the robot (everything not in
BOUGHT_PREFIXES). Each eye and ear, and each part with a colour inlay (the torso shell and its cream belly), includes its body and
colour inlays as separate, coloured solids in one multipart file.
Also exports the printed parts of one detachable skate (rollerblades.py; print each twice), plus manifest.json.
Parts keep the CAD's axes and are
centred on x/y and set on z=0; choose the print orientation and supports in the slicer.
"""
from pathlib import Path
import json
import math
import re
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
OUT = BASE/'out_print'/'step'


def stem(name):
    return re.sub(r'[^A-Za-z0-9_-]+', '_', name).strip('_')


def on_bed(shape):
    import mico_robot as mr
    shape = shape.copy()
    box = shape.optimalBoundingBox(False, False)
    shape.translate(mr.v(-(box.XMin+box.XMax)/2, -(box.YMin+box.YMax)/2, -box.ZMin))
    return shape, (box.XLength, box.YLength, box.ZLength)


def write_step(path, shape, components=None):
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.Interface import Interface_Static
    from OCP.IFSelect import IFSelect_RetDone
    Interface_Static.SetCVal_s('write.step.unit', 'MM')
    if components:
        from OCP.STEPCAFControl import STEPCAFControl_Writer
        from OCP.TDocStd import TDocStd_Document
        from OCP.TCollection import TCollection_ExtendedString
        from OCP.TDataStd import TDataStd_Name
        from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorGen, XCAFDoc_ColorSurf
        from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
        from OCP.TopLoc import TopLoc_Location
        doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
        shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
        root = shapes.NewShape()
        TDataStd_Name.Set_s(root, TCollection_ExtendedString(path.stem))
        if len(shape.Solids) != len(components):
            raise RuntimeError(f'Component/solid count mismatch: {path}')
        for solid, component in zip(shape.Solids, components):
            # Color the unlocated part definition; keep its placement on the assembly instance.
            # Styling a located shape label can silently drop its colors in STEPCAF.
            label = shapes.AddShape(solid.wrapped.Located(TopLoc_Location()), False)
            shapes.AddComponent(root, label, solid.wrapped.Location())
            TDataStd_Name.Set_s(label, TCollection_ExtendedString(component['name']))
            color = Quantity_Color(*component['color_rgb'], Quantity_TOC_RGB)
            colors.SetColor(label, color, XCAFDoc_ColorGen)
            colors.SetColor(label, color, XCAFDoc_ColorSurf)
        shapes.UpdateAssemblies()
        writer = STEPCAFControl_Writer()
        writer.SetColorMode(True)
        writer.SetNameMode(True)
        if not writer.Transfer(doc, STEPControl_AsIs):
            raise RuntimeError(f'Colored STEP transfer failed: {path}')
    else:
        writer = STEPControl_Writer()
        writer.Transfer(shape.wrapped, STEPControl_AsIs)
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f'STEP write failed: {path}')


def same_material(expected, restored):
    """Volume integration can vary on trimmed splines; compare material in both directions when it does."""
    if not restored.isValid() or len(restored.Solids) != len(expected.Solids):
        return False
    if len(expected.Solids) > 1:
        # Boolean differences of touching compounds can misclassify entire colour regions.
        # Compare constituent solids one-to-one instead (STEP may reorder them).
        remaining = list(restored.Solids)
        for solid in expected.Solids:
            match = next((i for i, other in enumerate(remaining) if same_material(solid, other)), None)
            if match is None:
                return False
            remaining.pop(match)
        return True
    if math.isclose(expected.Volume, restored.Volume, rel_tol=1e-7, abs_tol=1e-3):
        return True
    return abs(expected.cut(restored).Volume) < 1e-3 and abs(restored.cut(expected).Volume) < 1e-3


def verify_step_colors(path, shape, components):
    """Read XCAF styles back and associate each RGB value with its original solid."""
    import mico_robot as mr
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_ChildIterator, TDF_Label
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorGen, XCAFDoc_ColorSurf
    from OCP.Quantity import Quantity_Color
    from OCP.IFSelect import IFSelect_RetDone
    doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise RuntimeError(f'Colored STEP read failed: {path}')
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colored = []
    labels = TDF_ChildIterator(doc.Main(), True)
    while labels.More():
        label = labels.Value()
        style_label = label
        if shapes.IsReference_s(label):
            style_label = TDF_Label()
            shapes.GetReferredShape_s(label, style_label)
        color = Quantity_Color()
        if (colors.GetColor_s(style_label, XCAFDoc_ColorSurf, color)
                or colors.GetColor_s(style_label, XCAFDoc_ColorGen, color)):
            restored = shapes.GetShape_s(label)
            if not restored.IsNull():
                colored.append((mr.Part.Shape(restored), (color.Red(), color.Green(), color.Blue())))
        labels.Next()
    for solid, component in zip(shape.Solids, components):
        if not any(all(abs(a-b) < 1e-6 for a, b in zip(rgb, component['color_rgb']))
                   and same_material(solid, restored) for restored, rgb in colored):
            raise RuntimeError(f'STEP lost component color: {path}: {component["name"]}')


def write_print_step(path, shape, components=None):
    """Reject lossy STEP translation; splitting/rejoining a seam can repair mirrored trimmed surfaces."""
    import mico_robot as mr

    write_step(path, shape, components)
    restored = mr.Part.Shape(); restored.read(str(path))
    repaired = False
    if not same_material(shape, restored):
        # Repair each solid separately so touching colour regions stay multipart.
        pieces = []
        for solid in shape.Solids:
            box = solid.optimalBoundingBox(False, False)
            halfspace = mr.mk_box(box.XMin - 1, box.XMax + 1, box.YMin - 1, box.YMax + 1,
                                 box.ZMin - 1, (box.ZMin + box.ZMax) / 2).shape
            pieces.append(solid.common(halfspace).fuse(solid.cut(halfspace)))
        candidate = pieces[0] if len(pieces) == 1 else mr.Part.makeCompound(pieces)
        if not same_material(shape, candidate):
            raise RuntimeError(f'STEP seam repair changed the CAD material: {path}')
        write_step(path, candidate, components)
        restored = mr.Part.Shape(); restored.read(str(path))
        if not same_material(shape, restored):
            raise RuntimeError(f'STEP round trip changed the CAD material: {path}')
        repaired = True
        print(f'STEP seam repair, material preserved: {path.name}', flush=True)
    if components:
        verify_step_colors(path, shape, components)
    return restored, repaired


def inlay_components(part):
    """One coloured component per solid of a part with a colour inlay (meta["inlay"]: label, colour, how many
    solids at the end of the compound; mico_robot.visual_parts), e.g. the torso shell's cream belly."""
    inlay = part.get('meta', {}).get('inlay')
    if inlay is None:
        return None
    label, color, n = inlay
    solids = part['body'].shape.Solids
    body, extra = len(solids) - n, n
    def named(base, i, count):
        return base if count == 1 else f'{base} {i + 1}'
    return ([dict(name=named(part['name'], i, body), color_rgb=list(part['color'])) for i in range(body)]
            + [dict(name=named(f"{part['name']} ({label})", i, extra), color_rgb=list(color)) for i in range(extra)])


def export():
    import mico_robot as mr
    import rollerblades
    robot = mr.build()
    mr.delete_parts(robot, mr.PART_STUDIO_DELETED)
    printed = [p for p in robot.parts
               if not p['body'].deleted and not p['name'].startswith(mr.BOUGHT_PREFIXES)]
    multipart_components = {
        f'Eye {side}': [f'Eye {side}', f'Eye white {side}', f'Eye pupil {side}', f'Eye catch-light {side}']
        for side in ('L', 'R')
    }
    multipart_components.update({
        'Ear L (microphone)': ['Ear L (microphone)', 'Ear inner L'],
        'Ear R': ['Ear R', 'Ear inner R'],
    })
    by_name = {p['name']: p for p in printed}
    inlays = {name for names in multipart_components.values() for name in names[1:]}
    items = []
    for p in printed:
        name = p['name']
        if name in inlays:
            continue
        if name in multipart_components:
            shape = mr.Part.makeCompound([by_name[n]['body'].shape for n in multipart_components[name]])
            components = [dict(name=n, color_rgb=list(by_name[n]['color'])) for n in multipart_components[name]]
        else:
            shape, components = p['body'].shape, inlay_components(p)
        items.append((name, shape, 1, 'robot', components))
    items += [(p['name'], p['shape'], 2, 'rollerblade (one skate; print for both)', None) for p in rollerblades.parts()
              if p['kind'] == 'printed']
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob('*.step'):  # (a part renamed or removed leaves no stale file)
        old.unlink()
    manifest, files = [], set()
    for name, shape, qty, source, components in items:
        prefix = 'Rollerblade_' if source != 'robot' else ''
        file = f'{prefix}{stem(name)}.step'
        if file in files:
            raise ValueError(f'two parts export to {file}')
        files.add(file)
        shape, size = on_bed(shape)
        restored, repaired = write_print_step(OUT/file, shape, components)
        box = restored.optimalBoundingBox(False, False)
        manifest.append(dict(part=name, step=file, quantity=qty, source=source, solids=len(shape.Solids),
                             size_mm=[round(s, 2) for s in (box.XLength, box.YLength, box.ZLength)],
                             source_size_mm=[round(s, 2) for s in size],
                             volume_cm3=round(shape.Volume/1000, 3),
                             step_volume_cm3=round(restored.Volume/1000, 6),
                             step_round_trip_material_match=True, step_seam_repaired=repaired))
        if components:
            manifest[-1]['components'] = [c['name'] for c in components]
            manifest[-1]['component_colors'] = components
            manifest[-1]['step_round_trip_colors_match'] = True
    (OUT/'manifest.json').write_text(json.dumps(dict(
        source_build_key=mr.build_key(), units='mm',
        orientation='CAD axes, centred on x/y, on z=0; choose orientation and supports in the slicer',
        note='Print heat-set insert regions solid; TPU 95A parts (soles, palm pads, treads) from the external spool.',
        parts=manifest), indent=2))
    print(f'{len(manifest)} printed parts ({sum(m["quantity"] for m in manifest)} to print) -> {OUT}', flush=True)


if __name__ == '__main__':
    export()
