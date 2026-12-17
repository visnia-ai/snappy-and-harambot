"""Targeted fit and assembly measurements for the clip-on Harambot v1.1 skates."""
import json
from itertools import combinations
from math import asin, degrees
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import numpy as np

import mico_robot as mr
import rollerblades as rb

VOLUME_TOL = 1e-4


def moved(shape, x=0, y=0, z=0):
    result = shape.copy()
    result.translate(mr.v(x, y, z))
    return result


def rotated(shape, y, z, angle):
    result = shape.copy()
    result.rotate(mr.v(0,y,z),mr.v(1,0,0),angle)
    return result


def overlap(a, b):
    return a.common(b).Volume if a.BoundBox.intersect(b.BoundBox) else 0.0


def clear(a, b, label):
    volume = overlap(a, b)
    assert volume < VOLUME_TOL, f'{label} overlap {volume:.6f} mm³'


def contact_travel(foot, stop, direction, limit=1.):
    """Nominal free movement of the rigid CAD foot before it meets a stop."""
    direction = np.array(direction)
    lo, hi = 0., limit
    assert overlap(moved(foot,*(hi*direction)),stop) >= VOLUME_TOL
    for _ in range(9):
        middle = (lo+hi)/2
        if overlap(moved(foot,*(middle*direction)),stop) >= VOLUME_TOL:
            hi = middle
        else:
            lo = middle
    return round(hi,3)


def measure_clips(robot, shapes):
    frame = shapes['Unibody boot frame']
    latch = rb.heel_release().shape
    toe = frame.common(mr.mk_box(-26,26,-43,-29.9,6.6,13).shape)
    body = {p['name']:p['body'].shape for p in robot.parts if not p['body'].deleted}
    # Release the heel by bending the original leaf. Approximate the open
    # position by rotating the free arm about its effective clamp plane.
    root_z = rb.D['LATCH_ROOT_Z']
    free_arm = latch.common(mr.mk_box(-7,7,34,46,root_z,21).shape)
    latch_travel = 3.5
    hook_span = rb.D['HOOK_BOTTOM'] - root_z
    angle = -degrees(asin(latch_travel/hook_span))
    open_arm = rotated(free_arm,40.6,root_z,angle)
    guard = rb.heel_guard().shape.common(mr.mk_box(-8,8,39,50,root_z+.05,10).shape)
    guard_clearance = min(rotated(free_arm,40.6,root_z,step).distToShape(guard)[0]
                          for step in np.linspace(0,angle,15))
    assert guard_clearance >= .45, f'heel guard clearance {guard_clearance:.3f} mm'
    cradle = frame.cut(free_arm)
    obstacles = [(name,shape) for name,shape in shapes.items() if name!='Unibody boot frame']
    obstacles += [('open boot',cradle),('flexed heel release',open_arm)]

    # Raise the heel, withdraw the toe and then lift clear of the deck.
    waypoints = [(0,0,0),(6,.8,0),(10,1.9,0),(14,3.0,0),(16,3.35,0),
                 (18,4,0),(20,5,0),(22,7,0),(24,10.5,0),(24,10.5,8),(24,10.5,32)]
    poses = np.concatenate([np.linspace(a,b,5,endpoint=False)
                            for a,b in zip(waypoints,waypoints[1:])] + [np.array(waypoints[-1:])])
    rows = []
    for side, sign in (('L',1),('R',-1)):
        foot, sole, cheek = [
            moved(body[name],x=-sign*rb.D['FOOT_CENTER_X'])
            for name in (f'Foot {side}',f'Sole {side} (TPU 95A)',f'Ankle cheek {side}')
        ]
        for label, shape in shapes.items():
            for piece in (foot, sole, cheek):
                clear(piece,shape,f'{side} foot at rest and {label}')
        assert abs(sole.distToShape(frame)[0]) < 1e-6

        fit = {
            'left': contact_travel(sole,frame,(-1,0,0)),
            'right': contact_travel(sole,frame,(1,0,0)),
            'toe': contact_travel(sole,frame,(0,-1,0)),
            'heel': contact_travel(sole,frame,(0,1,0)),
            'toe_lift': contact_travel(foot,toe,(0,0,1),2),
            'heel_lift': contact_travel(foot,latch,(0,0,1),2),
        }
        assert max(fit[key] for key in ('left','right','toe','heel')) <= .7, fit
        assert fit['toe_lift'] <= .9 and fit['heel_lift'] <= 2., fit
        for tilt,y,z in poses:
            for piece in (foot, sole, cheek):
                pose = moved(rotated(piece,-34.,0,tilt),y=y,z=z)
                for label, obstacle in obstacles:
                    clear(pose,obstacle,f'{side} foot transfer at {tilt:g}°, y={y:g}, z={z:g} past {label}')
        rows.append(dict(side=side, insertion_and_release_samples=len(poses), free_travel_mm=fit,
                         heel_guard_clearance_mm=guard_clearance))
    return rows


def finger_boxes(y):
    """Both snap fingers of one wheel, from their roots to their tips."""
    front, back = y+rb.SLOT_HALF-rb.BUMP_H-.05, y+rb.SLOT_HALF+rb.FINGER_T+.05
    return [mr.mk_box(sign*(rb.FORK_X-.05),sign*(rb.FORK_OUT+.05),front,back,
                      rb.FORK_BOTTOM-.1,rb.FINGER_ROOT_Z).shape for sign in (-1,1)]


def measure_snap(frame, axle, y):
    """Seat, closed slot ends, and the bump the axle has to click past."""
    pin_float_x = rb.PIN_STOP-rb.PIN_HALF
    side = rb.SLOT_HALF-rb.PIN_R
    clear(frame,axle,f'seated axle at {y:g}')
    for label,(dx,dy,dz) in (('seat',(0,0,.4)),('rigid wall',(0,-side-.2,0)),('finger',(0,side+.2,0)),
                             ('left end',(-pin_float_x-.1,0,0)),('right end',(pin_float_x+.1,0,0))):
        assert overlap(frame,moved(axle,dx,dy,dz)) > .02, f'axle at {y:g} is not held by the {label}'
    drops = np.linspace(0,3.4,35)
    held = [overlap(frame,moved(axle,z=-dz)) for dz in drops]
    hang = next(float(dz) for dz,volume in zip(drops,held) if volume >= VOLUME_TOL)
    assert hang <= .35 and max(held) > .15, (hang,max(held))

    fingers = [frame.common(box) for box in finger_boxes(y)]
    rigid = frame
    for box in finger_boxes(y):
        rigid = rigid.cut(box)
    interference = 2*rb.PIN_R-(2*rb.SLOT_HALF-rb.BUMP_H)
    length = rb.FINGER_ROOT_Z-rb.BUMP_Z[1]
    root_y = y+rb.SLOT_HALF+rb.FINGER_T/2
    opened = [rotated(finger,root_y,rb.FINGER_ROOT_Z,degrees(np.arctan((interference+.03)/length)))
              for finger in fingers]
    assert all(o.BoundBox.YMax > f.BoundBox.YMax for o,f in zip(opened,fingers))
    # A rigid turn about the root stands in for bending, so leave the root itself out.
    below_root = mr.mk_box(-30,30,y-20,y+20,rb.FORK_BOTTOM-5,rb.FINGER_ROOT_Z-1.5).shape
    opened = [finger.common(below_root) for finger in opened]
    for finger in opened:
        clear(finger,rigid,f'bent snap finger at {y:g}')
    # With the fingers bent by the interference, the axle passes along the rigid wall.
    for dz in np.linspace(0,12,49):
        pin = moved(axle,y=-side,z=-dz)
        clear(pin,rigid,f'axle path at {y:g}, {dz:g} mm down')
        for finger in opened:
            clear(pin,finger,f'axle past the bent finger at {y:g}, {dz:g} mm down')
    strain = 1.5*rb.FINGER_T*interference/length**2
    stiffness = 3*2750*(rb.FORK_OUT-rb.FORK_X)*rb.FINGER_T**3/12/length**3
    assert strain < .01, strain
    return rigid, dict(axle_hang_before_bump_mm=round(hang,3), snap_interference_mm=round(interference,3),
                       finger_length_mm=round(length,2), finger_strain_estimate_pct=round(100*strain,2),
                       finger_force_estimate_n=round(stiffness*interference,2))


def measure_wheels(shapes):
    frame = shapes['Unibody boot frame']
    ring_gap, wall_gap = rb.COLLAR_X[0]-2, rb.FORK_X-rb.COLLAR_X[1]
    float_x = ring_gap+wall_gap
    rows = []
    for i, y in enumerate(rb.D['WHEEL_Y'],1):
        label = f'Wheel {i}'
        hub, tread, axle, outer, inner, left, right = [shapes[f'{label} {name}'] for name in
            ('hub','tread','PLA axle',f'{rb.BEARING} outer race',f'{rb.BEARING} inner race','collar A','collar B')]
        assert hub.distToShape(outer)[0] < 1e-6, 'outer ring seats in hub'
        assert np.isclose(tread.BoundBox.ZMin,-rb.D['SOLE_LIFT'])
        for collar in (left,right):
            assert np.isclose(collar.distToShape(inner)[0],ring_gap)
            assert np.isclose(collar.distToShape(frame)[0],wall_gap)
            assert collar.distToShape(axle)[0] <= rb.COLLAR_BORE-rb.PIN_R+1e-6
        minimum = min(fixed.distToShape(moved(part,x=sign*float_x))[0]
                      for fixed in (frame,left,right) for sign in (-1,1) for part in (hub,tread,outer))
        assert minimum >= .4, (label,minimum)
        rigid, snap = measure_snap(frame,axle,y)
        others = [shape for name,shape in shapes.items()
                  if name != 'Unibody boot frame' and not name.startswith(label)]
        # The wheel, its axle and both collars leave straight down as one unit.
        drop = 2*rb.WHEEL_RADIUS+6
        for dx in (-.08,0,.08):
            for dz in np.linspace(0,drop,35):
                for part in (hub,tread,outer,inner,left,right):
                    now = moved(part,x=dx,z=-dz)
                    clear(frame,now,f'{label} unit {dz:g} mm down, x={dx:g}')
                    for other in others:
                        clear(other,now,f'{label} unit {dz:g} mm down past another wheel')
                clear(rigid,moved(axle,x=dx,y=rb.PIN_R-rb.SLOT_HALF,z=-dz),f'{label} axle {dz:g} mm down')
        rows.append(dict(wheel=i, min_rolling_to_fixed_mm=minimum, wheel_side_play_mm=2*float_x,
                         axle_side_play_mm=2*(rb.PIN_STOP-rb.PIN_HALF), snap=snap))
    return rows


def measure_geometry(robot=None):
    skate = rb.parts()
    for part in skate:
        assert part['shape'].isValid() and len(part['shape'].Solids)==1, part['name']
    for p,q in combinations(skate,2):
        clear(p['shape'],q['shape'],f'{p["name"]} / {q["name"]}')
    shapes = {p['name']:p['shape'] for p in skate}
    wheels = measure_wheels(shapes)
    clips = measure_clips(mr.build() if robot is None else robot, shapes)
    tread_gap = min(shapes[f'Wheel {n} tread'].distToShape(shapes[f'Wheel {n+1} tread'])[0]
                   for n in (1,2))
    lowest_fixed = min(p['shape'].optimalBoundingBox(False,False).ZMin
                       for p in skate if p['moving'] is None)
    floor_gap = lowest_fixed + rb.D['SOLE_LIFT']
    assert np.isclose(tread_gap,1.6) and floor_gap >= 8.9

    # Static comparison for a single printed pin with a concentrated load.
    # This neither models printed-layer strength nor qualifies the assembly.
    mass = sum(p['rho']*p['shape'].Volume for p in skate)
    reference_load = 3*(1.21+2*mass)*9.81
    z = np.linspace(-rb.PIN_FLAT,rb.PIN_R,3001)
    width = 2*np.sqrt(np.maximum(0,rb.PIN_R**2-z**2))
    center = np.trapezoid(width*z,z)/np.trapezoid(width,z)
    moment = np.trapezoid(width*(z-center)**2,z)
    lever = max(z[-1]-center,center-z[0])
    # The collars are loose, so the pin spans from fork wall to fork wall.
    support_span = 2*(rb.FORK_X+.8)
    stress = (reference_load*support_span/4)*lever/moment
    return dict(valid_solids_per_skate=len(skate), clips=clips, wheels=wheels,
                min_tread_gap_mm=tread_gap, floor_to_frame_mm=floor_gap, mass_g=1000*mass,
                assumed_pin_support_span_mm=support_span, reference_pin_load_n=reference_load,
                pla_pin_bending_estimate_mpa=stress)


def measure_prints():
    manifest = json.loads((rb.PRINT_OUT/'manifest.json').read_text())
    dtype = [('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('flags', '<u2')]
    for part in manifest:
        stl = rb.PRINT_OUT/f'{part["file"]}.stl'
        triangles = np.fromfile(stl, dtype=dtype, offset=84)['vertices'].astype(float)
        _, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        faces = inverse.reshape(-1, 3)
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, edge_ids, counts = np.unique(np.sort(edges, axis=1), return_inverse=True, return_counts=True, axis=0)
        assert np.all(counts == 2), f'{stl.name} has an open or non-manifold edge'
        assert np.all(np.bincount(edge_ids, weights=np.sign(edges[:, 1] - edges[:, 0])) == 0), stl.name
        assert triangles[:, :, 2].min() == 0, stl.name
        volume = np.einsum('ij,ij->i', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
        error = abs(volume / part['volume_mm3'] - 1)
        assert error < .005, (stl.name, error)
        part['stl_volume_error_pct'] = 100 * error
    return manifest


if __name__ == '__main__':
    report = measure_geometry()
    report['prints'] = measure_prints()
    path = rb.PRINT_OUT/'measurements.json'
    path.write_text(json.dumps(report, indent=2))
    print(f'PASS: both feet, clip retention and release, snap-in wheels, {len(report["prints"])} print meshes.')
    print(f'{report["mass_g"]:.1f} g/skate, {report["floor_to_frame_mm"]:.1f} mm floor clearance.')
    print(path)
