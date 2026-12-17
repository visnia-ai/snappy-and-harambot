"""Harambot v1.1 clip-on skate. CAD coordinates are relative to the stock sole."""
from pathlib import Path
import json
import runpy

import numpy as np

import mico_robot as mr
from kernel import Part
import part_data
from rollerblade_hardware import models

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE/'mico-mujoco/mico/rollerblade_spec.py'))
OUT = HERE/'mico-mujoco/cad/rollerblades'
PRINT_OUT = HERE/'out_rollerblades/unibody'
WHEEL_RADIUS, AXLE_Z = D['WHEEL_RADIUS'], D['AXLE_Z']
BEARING = D['BEARING_NAME']
PIN_R, PIN_HALF, PIN_FLAT = 1.95, 8.5, 1.63
SLOT_HALF, PIN_STOP = 2.10, 8.8
SLOT_TOP = AXLE_Z + PIN_FLAT + .12
FORK_X, FORK_OUT, FORK_BOTTOM = 5.75, 10.2, -21.3
FORK_RIGID_WALL = 3.2
FINGER_T, FINGER_ROOT_Z, FINGER_SLIT = 1.7, -9.5, .7
BUMP_H = .55
BUMP_Z = (AXLE_Z-.75, AXLE_Z-1.4, AXLE_Z-1.7, AXLE_Z-2.6)
SKIRT_BOTTOM = -14.5
SKIRT_TOP = -D['DECK_T']  # the skirt starts on the deck's lower edge, leaving one plain seam
COLLAR_X, COLLAR_NOSE_R, COLLAR_R, COLLAR_BORE = (2.1, 5.65), 2.8, 4.55, 2.05
HUB_R, HUB_GROOVE_X, HUB_END_X = 12.2, 4.05, 4.8
WHEEL_COLOR, TREAD_COLOR = (.18, .19, .21), (.065, .075, .085)
STEEL_COLOR, STEEL_RHO = (.67, .69, .72), 7.85e-6
PLA_RHO, TPU_RHO = 1.24e-6, 1.22e-6

TRAY_EDGE_R = .8
RIM_SCOOP_R = 75.0
RIM_MID_HEIGHT = 6.5
BOOT_TOP = 11.7
BOOT_OPEN_TOE_Y = -30.0
FAIRING_BOTTOM = -18.0
FAIRING_HALF_WIDTH = 10.8
FAIRING_WALL = 2.8
HEEL_BASE_Z = FAIRING_BOTTOM
HEEL_REAR_Y = 42.6
HEEL_HALF_WIDTH = 8.0
HEEL_GUARD_TOP = (47.55, 8.2)  # rear y and height of the guard's top edge

HOLE_REASONS = {
    'axle slots': 'Each fork wall has a flat-topped slot, open below and closed at its outer end. '
                  'The axle pushes up into it; wheel load presses the axle flat against the slot top.',
    'finger slits': 'A slit frees the snap finger behind each axle slot so it can bend as the axle passes its bump.',
    'heel clearance': 'A pocket behind the integral heel spring leaves it room to bend inside the heel shell.',
    'bearing seat': 'A chamfer guides the press-in bearing to the outer-ring stop.',
    'collar bore': 'The collar slides on the axle and spaces the bearing inner ring from the fork wall.',
}


def x_cyl(x1, x2, y, z, r):
    return mr.mk_cyl(mr.v(x1,y,z), mr.v(x2,y,z), r)


def x_cone(x1, x2, y, z, r1, r2):
    return mr.Body(Part.makeCone(r1, r2, x2-x1, mr.v(x1,y,z), mr.v(1,0,0)))


def along_x(x1, x2, outline):
    points = [mr.v(x1,y,z) for y,z in outline]
    return mr.Body(Part.Face(Part.makePolygon(points + points[:1])).extrude(mr.v(x2-x1,0,0)))


def mirror(body):
    return mr.Body(body.shape.mirror(mr.v(0,0,0), mr.v(1,0,0)))


def axle(y):
    """Continuous PLA pin. Its flat is the print-bed face and seats on the slot top; the bearing runs on the round."""
    body = mr.fuse([
        x_cone(-PIN_HALF, -PIN_HALF+.25, y, AXLE_Z, PIN_R-.22, PIN_R),
        x_cyl(-PIN_HALF+.25, PIN_HALF-.25, y, AXLE_Z, PIN_R),
        x_cone(PIN_HALF-.25, PIN_HALF, y, AXLE_Z, PIN_R, PIN_R-.22),
    ])
    mr.cut(body, mr.mk_box(-PIN_HALF-1,PIN_HALF+1,y-3,y+3,AXLE_Z+PIN_FLAT,AXLE_Z+3))
    return body


def collar(y):
    """Loose spacer between the bearing inner ring and the fork wall, nose toward the bearing (+x side)."""
    x0, x1 = COLLAR_X
    body = mr.fuse([x_cone(x0, 4.05, y, AXLE_Z, COLLAR_NOSE_R, COLLAR_R),
                    x_cyl(4.05, x1, y, AXLE_Z, COLLAR_R)])
    mr.cut(body, x_cyl(x0-.1, x1+.1, y, AXLE_Z, COLLAR_BORE))
    return body


def fork_wall(y):
    """Plain slab under the deck beside the wheel (+x side), before its slot is cut."""
    # The rigid wall is toward the toe and the snap finger toward the heel, clear of the boot's nose.
    return mr.rounded_box(FORK_X, FORK_OUT, y-SLOT_HALF-FORK_RIGID_WALL, y+SLOT_HALF+FINGER_T,
                          FORK_BOTTOM, -1.4, 'x', .8)


def fork_cuts(y):
    """Axle slot, closed at its outer end, and the slit that frees the heel-side wall as a snap finger."""
    x0, x1 = FORK_X-.1, FORK_OUT+.1
    slit = (y+SLOT_HALF-FINGER_SLIT, y+SLOT_HALF)
    return [mr.mk_box(x0, PIN_STOP, y-SLOT_HALF, y+SLOT_HALF, FORK_BOTTOM-1, SLOT_TOP),
            mr.mk_box(x0, x1, *slit, FORK_BOTTOM-1, FINGER_ROOT_Z),
            x_cyl(x0, x1, sum(slit)/2, FINGER_ROOT_Z, FINGER_SLIT/2)]


def snap_bump(y):
    """Ramp on the finger just under the seated axle. The axle clicks past it on the way in or out."""
    wall = y+SLOT_HALF
    return along_x(FORK_X, PIN_STOP-.3, [(wall+.3,BUMP_Z[0]+.33), (wall,BUMP_Z[0]), (wall-BUMP_H,BUMP_Z[1]),
                                          (wall-BUMP_H,BUMP_Z[2]), (wall,BUMP_Z[3]), (wall+.3,BUMP_Z[3]-.49)])


def fairing_outline(hw, front, back, z, r):
    section = mr.rounded_box(-hw, hw, front, back, z, z+.1, 'z', r).shape
    return next(f.OuterWire for f in section.Faces if f.BoundBox.ZMax < z+.001)


def boot_fairing():
    """Hollow, sloping yellow shoe sides around the fixed wheel fork."""
    outer = mr.Body(Part.makeLoft([
        fairing_outline(FAIRING_HALF_WIDTH, -40.0, HEEL_REAR_Y, FAIRING_BOTTOM, 4.2),
        fairing_outline(24.55, -40.6, HEEL_REAR_Y, SKIRT_TOP, 15.8)], True, True))
    inner = mr.Body(Part.makeLoft([
        fairing_outline(FAIRING_HALF_WIDTH-FAIRING_WALL, -37.7, 39.6, FAIRING_BOTTOM-1, 3.0),
        fairing_outline(21.55, -37.6, 39.6, 0, 12.8)], True, True))
    mr.cut(outer, inner)
    # Open the nose and tail round the rotating wheels. The existing deck still
    # clears the tread by 0.8 mm; the fairing has the same radial allowance.
    for y in D['WHEEL_Y']:
        mr.cut(outer, mr.mk_cyl(mr.v(-6, y, AXLE_Z), mr.v(6, y, AXLE_Z), WHEEL_RADIUS+.8))
    # The skirt ends at one height all round, above the axles and clear of the snap fingers.
    mr.cut(outer, mr.mk_box(-27, 27, -43, 50, FAIRING_BOTTOM-1, SKIRT_BOTTOM))
    return outer


def heel_guard():
    """One plain wedge behind the heel: the spring's rigid root at the bottom, and a raked wall
    over a pocket the spring bends into. Its back starts flush on the boot's rear face."""
    back, top = HEEL_GUARD_TOP
    guard = along_x(-HEEL_HALF_WIDTH, HEEL_HALF_WIDTH,
                    [(40.6,HEEL_BASE_Z), (HEEL_REAR_Y,HEEL_BASE_Z), (back,top), (40.6,top)])
    rear = [edge for edge in guard.shape.Edges if edge.BoundBox.XLength < .01
            and edge.BoundBox.YMin > HEEL_REAR_Y-.01 and edge.BoundBox.YLength > 1]
    guard.shape = guard.shape.makeFillet(1.5, rear)
    top_edges = [edge for edge in guard.shape.Edges if edge.BoundBox.ZMin > top-.01
                 and edge.BoundBox.YMax > 40.5]
    guard.shape = guard.shape.makeFillet(.45, top_edges)
    clamp = D['LATCH_ROOT_Z']
    # The pocket's rear wall rakes back with the deflected spring. It opens at the top
    # for the release paddle and access to remove printing supports.
    pocket = along_x(-5.1,5.1,[(35,clamp),(42.25,clamp),(46.57,12),(35,12)])
    mr.cut(guard,pocket)
    return guard


def boot_tray():
    """Original rounded foot pocket, full toe cap and scooped sides."""
    cyl, v = mr.mk_cyl, mr.v
    half_w, half_l, yc = D['DECK_HALF_WIDTH'], D['DECK_HALF_LENGTH'], D['DECK_CENTER_Y']
    deck = mr.rounded_box(-half_w, half_w, yc-half_l, yc+half_l, -D['DECK_T'], 0, 'z', 15.8)
    rim = mr.rounded_box(-half_w, half_w, yc-half_l, yc+half_l, -1, BOOT_TOP, 'z', 15.8)
    # The toe is a continuous cap across the shoe, rather than a small square
    # hook. Its underside remains 0.6 mm above the foot's 8.1 mm top face.
    mr.cut(rim, mr.rounded_box(-21.55, 21.55, -36.6, 38.6, -2, D['HOOK_BOTTOM'], 'z', 14.6))
    mr.cut(rim, mr.rounded_box(-21.55, 21.55, BOOT_OPEN_TOE_Y, 38.6,
                              D['HOOK_BOTTOM']-.01, BOOT_TOP+2, 'z', 8.0))
    # A broad circular scoop lowers the sides at the ankle, with a continuous
    # curved rise to the toe and heel; the foot pocket stays the same size.
    mr.cut(rim, cyl(v(-30, 0, RIM_SCOOP_R + RIM_MID_HEIGHT),
                    v(30, 0, RIM_SCOOP_R + RIM_MID_HEIGHT), RIM_SCOOP_R))
    tray = mr.fuse([deck, rim])
    def outer_top(edge):
        if edge.BoundBox.ZMin < RIM_MID_HEIGHT-.01:
            return False
        p = edge.valueAt(sum(edge.ParameterRange)/2)
        q = np.array([abs(p.x)-8.75, abs(p.y-1)-25.8])
        return abs(np.linalg.norm(np.maximum(q, 0)) + min(max(q), 0) - 15.8) < .01
    tray.shape = tray.shape.makeFillet(TRAY_EDGE_R,
                    [e for e in tray.shape.Edges if outer_top(e)])
    return tray


def heel_release():
    """Original integral 1 mm spring, retaining hook and finger paddle."""
    heel_hook = mr.rounded_box(-4, 4, 35.2, 40.6+D['LATCH_T'], D['HOOK_BOTTOM'], 11.1, 'z', 1.2)
    heel_hook.shape = heel_hook.shape.makeFillet(.5,
                    [e for e in heel_hook.shape.Edges if e.BoundBox.ZMin > 11.09])
    paddle = mr.rounded_box(-6, 6, 40.6, 44.8, 17.5, 20, 'z', 2.1)
    mr.fillet_all(paddle, .55)
    return mr.fuse([mr.mk_box(-4, 4, 40.6, 40.6+D['LATCH_T'], HEEL_BASE_Z, 18.5), heel_hook, paddle])


def frame():
    pieces = [boot_tray(), boot_fairing()]
    for side in (mirror, lambda body: body):
        pieces.extend(side(fork_wall(y)) for y in D['WHEEL_Y'])
    body = mr.fuse(pieces)
    # Match the relief slots and spring clamp plane of the original boot.
    mr.cut(body, mr.mk_box(-5, 5, 39.4, 44, D['LATCH_ROOT_Z'], 7))
    mr.cut(body, mr.mk_box(-5, 5, 35, 44, 7, BOOT_TOP+2))
    mr.add_to(body, heel_guard())
    mr.add_to(body, heel_release())
    for y in D['WHEEL_Y']:
        for side in (mirror, lambda body: body):
            for tool in fork_cuts(y):
                mr.cut(body, side(tool))
            mr.add_to(body, side(snap_bump(y)))
    return body


def wheel_hub(y):
    """Single 604-Z pressed from the removable rail side."""
    flange_r, flange_root = 13.0, HUB_R + .25
    body = mr.fuse([
        x_cone(-HUB_END_X,-HUB_GROOVE_X,y,AXLE_Z,flange_r,flange_root),
        x_cyl(-HUB_GROOVE_X,HUB_GROOVE_X,y,AXLE_Z,HUB_R),
        x_cone(HUB_GROOVE_X,HUB_END_X,y,AXLE_Z,flange_root,flange_r),
    ])
    mr.cut(body,x_cyl(-HUB_END_X-.1,HUB_END_X+.1,y,AXLE_Z,5.0))
    mr.cut(body,x_cyl(-2.0,HUB_END_X+.1,y,AXLE_Z,6.0))
    mr.cut(body,x_cone(HUB_END_X-.3,HUB_END_X,y,AXLE_Z,6.0,6.3))
    return body


def wheel_tread(y):
    hw = D['WHEEL_WIDTH']/2
    body = x_cyl(-hw,hw,y,AXLE_Z,WHEEL_RADIUS)
    mr.cut(body,x_cyl(-hw-.1,hw+.1,y,AXLE_Z,HUB_R))
    return body


def part(name, body, color, moving=None, material='PLA Basic', rho=PLA_RHO, kind='printed'):
    shape = body.shape if isinstance(body, mr.Body) else body
    return dict(name=name, shape=shape, color=color, kind=kind, material=material, rho=rho, moving=moving)


def placed(shape, x, y, z, direction):
    body = mr.Body(shape.copy())
    mr.transform(body,mr.cs_matrix(mr.v(x,y,z),mr.v(0,1,0),direction))
    return body.shape


def parts():
    catalogue = models()
    hardware = {name:mr.step_shape(catalogue[name]) for name in ('bearing_outer','bearing_inner')}
    races = ('bearing_outer','bearing_inner')
    race_rho = D['BEARING_MASS_KG']/sum(hardware[name].Volume for name in races)
    result = [part('Unibody boot frame', frame(), mr.C_FUR)]
    for i,y in enumerate(D['WHEEL_Y']):
        label = f'Wheel {i+1}'
        result.extend([
            part(f'{label} hub', wheel_hub(y), WHEEL_COLOR, i),
            part(f'{label} tread', wheel_tread(y), TREAD_COLOR, i, 'TPU 95A', TPU_RHO),
            part(f'{label} PLA axle', axle(y), WHEEL_COLOR),
            part(f'{label} collar A', mirror(collar(y)), WHEEL_COLOR),
            part(f'{label} collar B', collar(y), WHEEL_COLOR),
        ])
        for name, label_suffix, moving in (('bearing_outer','outer',i),('bearing_inner','inner',None)):
            result.append(part(f'{label} {BEARING} {label_suffix} race',
                               placed(hardware[name],0,y,AXLE_Z,mr.v(1,0,0)),
                               STEEL_COLOR,moving,'steel',race_rho,'component'))
    return result


def write_stl(path, pts, tris):
    # STL stores float32 corners. Round first, then drop pole/fillet triangles
    # that collapse at that precision, rather than writing zero-area faces.
    triangles=pts[tris].astype('<f4')
    edges=triangles.astype(np.float64)
    normals=np.cross(edges[:,1]-edges[:,0],edges[:,2]-edges[:,0])
    lengths=np.linalg.norm(normals,axis=1)
    keep=lengths>0
    triangles,normals=triangles[keep],normals[keep]/lengths[keep,None]
    records=np.zeros(len(triangles),dtype=[('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')])
    records['n'],records['v']=normals,triangles
    part_data.write_if_changed(str(path), b'Harambot v1.1 rollerblade'.ljust(80,b' ')+np.uint32(len(records)).tobytes()+records.tobytes())


PRINT_PARTS = {
    'Unibody boot frame': ('unibody_boot_frame_x2', 2, 'side_down'),
    'Wheel 1 hub': ('hub_x6', 6, 'axial'),
    'Wheel 1 tread': ('tread_TPU95A_x6', 6, 'axial'),
    'Wheel 1 PLA axle': ('pla_axle_x6', 6, 'flat_down'),
    'Wheel 1 collar A': ('collar_x12', 12, 'axial'),
}


def print_shape(shape, orientation):
    shape = shape.copy()
    if orientation in ('axial', 'side_down'):
        shape.rotate(mr.v(0, 0, 0), mr.v(0, 1, 0), -90)
    elif orientation == 'flat_down':
        shape.rotate(mr.v(0, 0, 0), mr.v(1, 0, 0), 180)
    b = shape.optimalBoundingBox(False, False)
    shape.translate(mr.v(-(b.XMin+b.XMax)/2, -(b.YMin+b.YMax)/2, -b.ZMin))
    return shape


def print_exports(ps):
    # Separate millimetre print files from the metre simulation STL assets.
    from analysis.export_print_steps import write_print_step, write_step
    target = PRINT_OUT
    target.mkdir(parents=True, exist_ok=True)
    selected=[p for p in ps if p['name'] in PRINT_PARTS]
    shapes=[print_shape(p['shape'],PRINT_PARTS[p['name']][2]) for p in selected]
    fine=part_data.part_data(shapes,.02,ang=.2)
    manifest=[]
    for p,shape,d in zip(selected,shapes,fine):
        filename,quantity,orientation=PRINT_PARTS[p['name']]
        pts=d['pts'].copy()
        # A curved surface's exact low point need not be a tessellation vertex.
        # Put the actual STL on the bed as well as the exact STEP.
        pts[:,2]-=pts[:,2].min()
        write_stl(target/f'{filename}.stl',pts,d['tris'])
        restored,_=write_print_step(target/f'{filename}.step',shape)
        manifest.append(dict(part=p['name'],file=filename,quantity=quantity,orientation=orientation,
                             volume_mm3=shape.Volume,step_volume_mm3=restored.Volume))
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2))
    assembly = Part.makeCompound([p['shape'] for p in ps])
    write_step(target/'rollerblade_assembly_mm.step', assembly)
    # Keep the downloadable kit current when the accessory is re-exported.
    import zipfile
    bearing_size = ' x '.join(f'{size:g}' for size in D['BEARING_SIZE_MM'])
    with zipfile.ZipFile(target/'harambot-v1.1-rollerblades-print-kit.zip', 'w', zipfile.ZIP_DEFLATED) as kit:
        for name in [f'{stem}.{ext}' for stem,_,_ in PRINT_PARTS.values() for ext in ('stl','step')] + [
                'manifest.json', 'rollerblade_assembly_mm.step']:
            kit.write(target/name, name)
        for stale in ('axle_rail_x2.stl', 'axle_rail_x2.step'):
            (target/stale).unlink(missing_ok=True)
        kit.write(HERE/'docs/rollerblades.md', 'hardware-and-assembly.md')
        if (target/'joint-section.png').exists():
            kit.write(target/'joint-section.png', 'joint-section.png')
        kit.writestr('README.txt', 'Harambot v1.1 unibody inline skates. Units: millimetres.\n'
                     'Filename quantities are for a pair. Print the treads in TPU 95A. '
                     'The remaining parts are PLA.\n'
                     f'Reuse six {BEARING} bearings ({bearing_size} mm). There are no screws: each wheel, '
                     'its axle and two collars push up into the boot until the axle clicks in. '
                     'The foot clips are integral to the boot.\n'
                     'Read hardware-and-assembly.md for print orientation, fitting and assembly.\n')


def collision_exports(ps):
    # One hull per side leaves the wheel channel open.
    fixed = Part.makeCompound([p['shape'] for p in ps if p['name'] == 'Unibody boot frame'])
    hl = D['DECK_HALF_LENGTH']+2
    rear = max(hl,fixed.BoundBox.YMax+.01)
    ranges = ((-D['DECK_HALF_WIDTH'], -FORK_X), (FORK_X, D['DECK_HALF_WIDTH']))
    shapes = [fixed.common(mr.mk_box(x1, x2, -hl, rear, FORK_BOTTOM - 3, -D['DECK_T']).shape)
              for x1, x2 in ranges]
    data = part_data.part_data(shapes, .15)
    entries = []
    for i, d in enumerate(data):
        name = f'frame_collision_{i}.stl'
        write_stl(OUT/name, d['pts']*.001, d['tris'])
        entries.append({'file': name})
    part_data.write_if_changed(str(OUT/'collisions.json'), json.dumps(entries, indent=2).encode())


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    ps = parts()
    measured = part_data.part_data([p['shape'] for p in ps], .15, props=True)
    meta = []
    for i, (p,d) in enumerate(zip(ps,measured)):
        write_stl(OUT/f'part_{i}.stl', d['pts']*.001, d['tris'])
        shape, rho = p['shape'], p['rho']
        _, center, matrix = d['solids'][0]
        com = np.array(tuple(center))*.001
        inertia = np.array([[getattr(matrix,f'A{r}{c}') for c in (1,2,3)] for r in (1,2,3)])*rho*1e-6
        meta.append({k:p[k] for k in ('name','color','kind','material','moving')} |
                    {'file':f'part_{i}.stl','mass':d['volume']*rho,'com':com.tolist(),
                     'inertia':inertia.tolist(),'bbox_mm': [d['bbox'].XMin,d['bbox'].XMax,
                      d['bbox'].YMin,d['bbox'].YMax,d['bbox'].ZMin,d['bbox'].ZMax]})
    part_data.write_if_changed(str(OUT/'parts.json'), json.dumps(meta,indent=2).encode())
    collision_exports(ps)
    print_exports(ps)
    print(f'Rollerblades: {len(ps)} parts/skate, {sum(p["mass"] for p in meta)*1000:.1f} g/skate (solid print estimate)')
    return ps, measured


def append_assembly(entries, blob):
    ps, data = export()
    for side, x in zip(('left', 'right'), D['DISPLAY_X']):
        origin = np.array([x, 0, D['SOLE_LIFT']])
        for p,d in zip(ps,data):
            pts = d['pts'] + origin
            entries.append({'name':f'Rollerblade {side}: {p["name"]}', 'group':'Detached rollerblades',
                            'body': f'{side}_rollerblade_display', 'kind':p['kind'],
                            'category':'printed' if p['kind']=='printed' else 'bought',
                            'color':p['color'],'center':(np.array(tuple(d['bbox'].Center))+origin).tolist(),
                            'host':None, 'dir':None,'length':None,'offset':len(blob),
                            'nvert':len(pts),'nface':len(d['tris'])})
            blob += pts.astype('<f4').tobytes()+d['tris'].astype('<u4').tobytes()


if __name__ == '__main__':
    export()
