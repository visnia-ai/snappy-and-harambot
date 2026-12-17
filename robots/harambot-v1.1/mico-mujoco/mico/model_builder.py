"""Build the Harambot MJCF model from the same parametric geometry as the Onshape FeatureScript.

All CAD numbers below are in millimetres in the CAD world frame:
+X = robot's left, -Y = forward, +Z = up, ground at z = 0 (zero / standing pose).

Body frames are world-aligned and sit on their parent joint, so every geom, joint and
mass element can be written with world coordinates and shifted into its body.

Joint angle convention (servo semantics): a positive angle turns the servo horn positively
about the horn axis relative to the servo case, i.e. the same sign as the servo command.
When the case sits on the child link, the joint axis is flipped so this still holds (no joint does now).

Inertia: each body gets an explicit <inertial> computed from mass elements (servo cases,
printed plates, shells, battery, ...). Geoms are for looks and collisions only.

Onshape: when an onshape-to-robot export exists (onshape/robot.xml, see mico/onshape_import.py),
the visual meshes, joint anchors/axes and link masses/inertias come from the CAD instead of the
primitives below; the primitives then only provide collisions, sites and the joint sign convention.
Build with `--primitives` to ignore the export.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MM = 0.001
ASSET_DIR = Path(__file__).parent / "assets"
CAD = None  # onshape_import.CadModel while building from the Onshape export
FILE_MESHES: dict[str, tuple[str, tuple]] = {}  # name -> (file relative to ASSET_DIR, rgba), CAD meshes

# Colours (same as the FeatureScript).
C_SERVO = (0.12, 0.12, 0.14, 1)
C_HORN = (0.72, 0.72, 0.75, 1)
C_FRAME = (0.26, 0.27, 0.30, 1)
C_FUR = (0.98, 0.80, 0.06, 1)  # Marsupilami yellow
C_FUR_DARK = (0.45, 0.27, 0.12, 1)
C_FOOT = (0.05, 0.05, 0.05, 1)
C_CREAM = (0.96, 0.89, 0.77, 1)
C_EYE = (0.05, 0.05, 0.07, 1)
C_RUBBER = (0.18, 0.16, 0.15, 1)
C_BATT = (0.20, 0.22, 0.28, 1)
C_PCB = (0.07, 0.35, 0.22, 1)
C_TPU = (0.30, 0.30, 0.32, 1)
C_WHITE = (1, 1, 1, 1)
C_NOSE = (0.30, 0.17, 0.10, 1)
C_BLUSH = (0.98, 0.62, 0.62, 1)

C_VISOR = (0.035, 0.03, 0.04, 1)
C_GLOW = (1.0, 0.95, 0.86, 1)

# Face layout (same as the FeatureScript): one curved visor screen; ToF hidden in the nose.
VISOR_DIR = (0, -0.98, -0.2)
EYE_SCREEN_D, EYE_SCREEN_X = 32.0, 18.0  # mm: one round screen per eye, centres 18 mm (arc) either side (as the CAD)
VISOR_FRONT, VISOR_BACK = 59.6, 55.0  # mm from the head centre
NOSE_DIR = (0, -0.835, -0.550)
MOUTH_DIR = (0, -0.70, -0.71)
CHEEK_DIR = (0.70, -0.62, -0.36)

MESHES: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # name -> (vertices m, faces), filled by build_tree
COLLISION_MESHES: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # retained when CAD replaces primitive visuals

# Effective densities in kg/mm^3 (printed parts are not solid).
# Rigid printed parts are PLA Basic; separate TPU 95A soles are printed solid.
RHO_PLA = 1.26e-6
RHO_PLATE = RHO_PLA * 0.85  # thin plates and shells (2-3 mm walls) are mostly perimeters
RHO_BLOCK = RHO_PLA * 0.45  # chunky printed blocks (~20 % infill): neck post, ears, palms
RHO_TPU = 1.22e-6  # kg/mm^3, same TPU 95A HF density as mico_robot.RHO_TPU

SERVO_MASS = 0.019  # Feetech HD-1910-C001: 21 g with its two horns (HORN_MASS each)
HORN_MASS = 0.002
BEARING_ID, BEARING_OD, BEARING_W = 17.0, 23.0, 4.0  # mm, same bearing interfaces as mico_robot.py

ARM_UPPER_EXT = 18
ARM_FORE_EXT = 18
LEG_OUT = 22  # each leg this much further out than the original layout (mico_robot.LEG_OUT)
HIP_YAW_BOSS = 5.0  # the hip-yaw bracket's boss through the yaw bearing (mico_robot.HIP_YAW_BOSS)
HIP_X = 17  # hip-yaw and hip-roll axes x (mico_robot.HIP_X)
HIP_YAW_Y = 5.3  # hip-yaw axis y (mico_robot.HIP_YAW_Y)
THIGH_X = 20  # hip-pitch and knee drive horn faces, leg x (mico_robot.THIGH_X)
THIGH_GAP = 1.0  # between the hip-pitch and knee cases' far ends (mico_robot.THIGH_GAP)
THIGH_PLATE_T = 2.0  # the thigh's bearing plate (mico_robot.THIGH_PLATE_T)
ANKLE_Z = 33  # ankle axis z (mico_robot.ANKLE_Z)
SHANK = 44.0  # knee axis straight over the ankle axis (mico_robot.SHANK)
THIGH_ALONG = 24.5 + THIGH_GAP + 24.5  # hip-pitch axis straight over the knee axis (mico_robot.THIGH_ALONG)
KNEE_Y, KNEE_Z = 0.0, ANKLE_Z + SHANK  # knee axis (mico_robot.KNEE_Y, KNEE_Z)
HIP_PITCH_Z = KNEE_Z + THIGH_ALONG  # hip-pitch axis z (mico_robot.HIP_PITCH_Z)
HIP_ROLL_Z = HIP_PITCH_Z  # hip-roll axis z, level with the hip-pitch axis (mico_robot.HIP_ROLL_Z)
HIP_YAW_LIFT = 19.5 + HIP_YAW_BOSS + HIP_ROLL_Z - 140  # mm the upper body sits higher on the hip-yaw servos (mico_robot.HIP_YAW_LIFT)
THIGH_HP_DIR = (0.0, 1.0)  # hip-pitch case's top end (y, z): up, the case below its horn (mico_robot.THIGH_HP_DIR)
THIGH_KN_DIR = (0.0, -1.0)  # knee case's top end: down, the case above its horn (mico_robot.THIGH_KN_DIR)
SOLE_T = 4.2  # separate TPU 95A sole below the rigid foot's floor (mico_robot.SOLE_T)
PALM_PAD_T = 3.0  # TPU 95A palm contact layer, within the original hand envelope (mico_robot.PALM_PAD_T)
HIP_ROLL_FWD = -6.8  # hip-roll servo along its axis, centred under the hip-yaw axis (mico_robot.HIP_ROLL_FWD)
NECK_PITCH_Z = 243.5  # neck-pitch axis height (mico_robot.NECK_PITCH_Z)
NECK_YAW_Z = 290  # neck-yaw horn face (mico_robot.NECK_YAW_Z)
HEAD_Z = 318  # head centre (mico_robot.HEAD_Z)
HEAD_R = 60.0  # head shell's outer radius (mico_robot.HEAD_R)
HEAD_DR = HEAD_R - 56.0  # how far the face features and ears moved out with it (mico_robot.HEAD_DR)
NECK_PITCH_RANGE = (-0.96, 1.065)  # 61 deg forward / 55 back, >= 0.5 mm to the torso over every yaw x roll (mico_robot.JOINT_LIMITS, 2026-11-04)
ARM_OUT = 34  # each arm, outside the shoulder-pitch servo (mico_robot.ARM_OUT)


def v(*xyz) -> np.ndarray:
    return np.array(xyz, dtype=float)


def unit(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a / np.linalg.norm(a)


def fmt(values) -> str:
    return " ".join(f"{x:.6g}" for x in values)


def torso_envelope_mesh(radii, rear_radius_y, nlat=48, nlon=96):
    """Convex collision envelope of the two tangent CAD ellipsoid halves, centred at their join."""
    theta = np.arange(1, nlat) * math.pi / nlat
    phi = np.arange(nlon) * 2 * math.pi / nlon
    x = np.sin(theta[:, None]) * np.cos(phi)[None, :]
    y = np.sin(theta[:, None]) * np.sin(phi)[None, :]
    z = np.broadcast_to(np.cos(theta)[:, None], x.shape)
    V = np.vstack(([0, 0, radii[2]],
                   np.stack((x * radii[0], y * np.where(y < 0, radii[1], rear_radius_y), z * radii[2]), -1).reshape(-1, 3),
                   [0, 0, -radii[2]])) * MM
    a = np.arange((nlat - 2) * nlon).reshape(nlat - 2, nlon) + 1
    b, c = np.roll(a, -1, axis=1), a + nlon
    d = np.roll(c, -1, axis=1)
    ring = np.arange(nlon) + 1
    last = ring + (nlat - 2) * nlon
    F = np.vstack((np.stack((a, b, d), -1).reshape(-1, 3),
                   np.stack((a, d, c), -1).reshape(-1, 3),
                   np.stack((np.zeros(nlon, int), np.roll(ring, -1), ring), -1),
                   np.stack((np.full(nlon, len(V) - 1), last, np.roll(last, -1)), -1)))
    if np.sum(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]]))) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


# ---------------------------------------------------------------------------------------------
# Mass elements -> inertia
# ---------------------------------------------------------------------------------------------


@dataclass
class MassElement:
    mass: float  # kg
    com: np.ndarray  # mm, world
    inertia: np.ndarray  # kg mm^2 about own CoM, world axes


def box_element(c, half, R, mass) -> MassElement:
    a, b, cc = half
    i_local = mass / 3.0 * np.diag([b * b + cc * cc, a * a + cc * cc, a * a + b * b])
    return MassElement(mass, np.asarray(c, float), R @ i_local @ R.T)


def cylinder_element(p1, p2, r, mass, hollow=False) -> MassElement:
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    axis = p2 - p1
    h = np.linalg.norm(axis)
    z = axis / h
    x = unit(np.cross(z, [1, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1, 0]))
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    rr = r * r * (1.0 if hollow else 0.5)
    i_local = np.diag([mass * (3 * r * r + h * h) / 12, mass * (3 * r * r + h * h) / 12, mass * rr])
    return MassElement(mass, (p1 + p2) / 2, R @ i_local @ R.T)


def sphere_element(c, r, mass, shell=False) -> MassElement:
    k = 2.0 / 3.0 if shell else 2.0 / 5.0
    return MassElement(mass, np.asarray(c, float), np.eye(3) * k * mass * r * r)


def ellipsoid_element(c, radii, mass, shell=False) -> MassElement:
    a, b, cc = radii
    k = 1.0 / 3.0 if shell else 1.0 / 5.0
    return MassElement(mass, np.asarray(c, float), k * mass * np.diag([b * b + cc * cc, a * a + cc * cc, a * a + b * b]))


def combine(elements: list[MassElement]) -> tuple[float, np.ndarray, np.ndarray]:
    m = sum(e.mass for e in elements)
    com = sum(e.mass * e.com for e in elements) / m
    inertia = np.zeros((3, 3))
    for e in elements:
        d = e.com - com
        inertia += e.inertia + e.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, inertia


# ---------------------------------------------------------------------------------------------
# Bodies
# ---------------------------------------------------------------------------------------------


@dataclass
class Joint:
    name: str
    axis: np.ndarray
    servo: str  # "hd1910" or "passive"
    range: tuple[float, float]


@dataclass
class Body:
    name: str
    origin: np.ndarray  # mm, world
    joint: Joint | None = None
    geoms: list[dict] = field(default_factory=list)
    elements: list[MassElement] = field(default_factory=list)
    sites: list[dict] = field(default_factory=list)
    children: list["Body"] = field(default_factory=list)
    lift: float = 0.0  # mm added to every z given to this body (the upper body is written before HIP_YAW_LIFT)

    def __post_init__(self):
        self.origin = self.at(self.origin)
        if CAD is not None and self.joint is not None:  # joint anchor + axis (and limits) from the CAD
            self.origin, self.joint.axis = CAD.joint_frame(self.joint.name, self.origin, self.joint.axis)
            if hasattr(CAD, "joint_range"):
                self.joint.range = CAD.joint_range(self.joint.name, self.joint.range)

    def add(self, child: "Body") -> "Body":
        self.children.append(child)
        return child

    def _rel(self, p) -> np.ndarray:
        return (np.asarray(p, float) - self.origin) * MM

    def at(self, p) -> np.ndarray:
        """A point given in this body's coordinates (see `lift`) in the world."""
        return np.asarray(p, float) + v(0, 0, self.lift)

    # Geometry helpers (all inputs in world mm). `mass=None` -> computed from volume and density.
    def box(self, x1, x2, y1, y2, z1, z2, rgba, mass=None, rho=RHO_PLATE, collide=False, visual=True, name=None):
        if collide and name and CAD is not None and hasattr(CAD, "collision_box") and CAD.collision_box(name):
            x1, x2, y1, y2, z1, z2 = CAD.collision_box(name)  # the CAD parts' design-pose bounding box
        else:
            z1, z2 = z1 + self.lift, z2 + self.lift
        lo = v(min(x1, x2), min(y1, y2), min(z1, z2))
        hi = v(max(x1, x2), max(y1, y2), max(z1, z2))
        c, half = (lo + hi) / 2, (hi - lo) / 2
        if mass is None:
            mass = float(np.prod(hi - lo)) * rho
        if mass > 0:
            self.elements.append(box_element(c, half, np.eye(3), mass))
        attrs = {"type": "box", "pos": fmt(self._rel(c)), "size": fmt(half * MM)}
        self._geom(attrs, rgba, collide, visual, name)

    def obox(self, c, half, R, rgba, mass, collide=False, visual=True, name=None):
        """Oriented box: R columns are the box axes (world)."""
        c = self.at(c)
        self.elements.append(box_element(c, half, R, mass))
        attrs = {
            "type": "box",
            "pos": fmt(self._rel(c)),
            "size": fmt(np.asarray(half) * MM),
            "xyaxes": fmt(list(R[:, 0]) + list(R[:, 1])),
        }
        self._geom(attrs, rgba, collide, visual, name)

    def cyl(self, p1, p2, r, rgba, mass=None, rho=RHO_PLATE, collide=False, visual=True, name=None):
        p1, p2 = self.at(p1), self.at(p2)
        if mass is None:
            mass = math.pi * r * r * np.linalg.norm(p2 - p1) * rho
        if mass > 0:
            self.elements.append(cylinder_element(p1, p2, r, mass))
        attrs = {"type": "cylinder", "fromto": fmt(list(self._rel(p1)) + list(self._rel(p2))), "size": f"{r * MM:.6g}"}
        self._geom(attrs, rgba, collide, visual, name)

    def sphere(self, c, r, rgba, mass=None, rho=RHO_PLATE, collide=False, visual=True, shell=False, name=None):
        c = self.at(c)
        if mass is None:
            mass = 4 / 3 * math.pi * r**3 * rho
        if mass > 0:
            self.elements.append(sphere_element(c, r, mass, shell))
        attrs = {"type": "sphere", "pos": fmt(self._rel(c)), "size": f"{r * MM:.6g}"}
        self._geom(attrs, rgba, collide, visual, name)

    def ellipsoid(self, c, radii, rgba, mass, collide=False, visual=True, shell=False, name=None):
        c = self.at(c)
        if mass > 0:
            self.elements.append(ellipsoid_element(c, radii, mass, shell))
        attrs = {"type": "ellipsoid", "pos": fmt(self._rel(c)), "size": fmt(np.asarray(radii) * MM)}
        self._geom(attrs, rgba, collide, visual, name)

    def point_mass(self, c, mass, radius=5.0):
        self.elements.append(sphere_element(self.at(c), radius, mass))

    def _geom(self, attrs, rgba, collide, visual, name):
        if visual:
            g = dict(attrs, rgba=fmt(rgba))
            g["class"] = "visual"
            if name and not collide:
                g["name"] = name
            self.geoms.append(g)
        if collide:
            g = dict(attrs)
            g["class"] = "collision"
            if name:
                g["name"] = name
            self.geoms.append(g)

    def site(self, name, p, size=4.0):
        self.sites.append({"name": name, "pos": fmt(self._rel(self.at(p))), "size": f"{size * MM:.6g}"})


def _patch_mesh(surf, origin, outline, r_front, r_back):
    """Closed mesh of a convex 2D outline (visor-frame x, z) lying on the face between two radii."""
    outline = np.asarray(outline, float)
    centre = outline.mean(axis=0)
    n = len(outline)
    verts = []
    for rad in (r_front, r_back):
        verts.append(surf(*centre, rad))
        verts += [surf(*(centre + 0.5 * (p - centre)), rad) for p in outline]  # inner ring
        verts += [surf(*p, rad) for p in outline]  # outer ring
    per = 1 + 2 * n
    faces = []
    for side, base in ((0, 0), (1, per)):
        c, inner, outer = base, base + 1, base + 1 + n
        for k in range(n):
            k1 = (k + 1) % n
            tris = [(c, inner + k, inner + k1), (inner + k, outer + k, outer + k1), (inner + k, outer + k1, inner + k1)]
            faces += [t if side == 0 else (t[0], t[2], t[1]) for t in tris]
    for k in range(n):  # side wall
        k1 = (k + 1) % n
        a, b = 1 + n + k, 1 + n + k1
        faces += [(a, per + a, per + b), (a, per + b, b)]
    V = (np.array(verts) - origin) * MM
    F = np.array(faces)
    vol = np.sum(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]]))) / 6
    if vol < 0:  # consistent outward winding
        F = F[:, [0, 2, 1]]
    return V, F


def _circle(cx, cz, r, n=40, rz=None):
    rz = r if rz is None else rz
    return [(cx + r * math.cos(2 * math.pi * i / n), cz + rz * math.sin(2 * math.pi * i / n)) for i in range(n)]


def add_visor(head: "Body", Hc: np.ndarray):
    """One round screen per eye (closed meshes following the head) + the Marsupilami eye graphic, as the CAD."""
    dV = unit(v(*VISOR_DIR))
    right = v(1, 0, 0)
    up = np.cross(dV, right)

    def surf(x, z, rad):
        th = x / VISOR_FRONT
        return Hc + rad * (math.cos(th) * dV + math.sin(th) * right) + z * up

    for s, side in ((1, "L"), (-1, "R")):
        cx = s * EYE_SCREEN_X
        layers = [  # name, outline, front radius, back radius, colour
            ("screen", _circle(cx, 0, EYE_SCREEN_D / 2), VISOR_FRONT, VISOR_BACK, C_VISOR),
            # Flat decals, 0.4 mm apart so the renderer's depth buffer keeps them in order.
            ("white", _circle(cx, 0, 12.7, 48, rz=14.3), VISOR_FRONT + 0.4, VISOR_FRONT, C_WHITE),
            ("pupil", _circle(cx - s * 2.9, -0.7, 4.7, 32, rz=6.2), VISOR_FRONT + 0.8, VISOR_FRONT + 0.4, C_EYE),
            ("sparkle", _circle(cx - s * 2.9 - 1.65, 1.85, 1.45, 16, rz=1.65), VISOR_FRONT + 1.2, VISOR_FRONT + 0.8, C_WHITE),
        ]
        for name, outline, r_front, r_back, rgba in layers:
            mesh = f"eye_{name}_{side}"
            MESHES[mesh] = _patch_mesh(surf, head.origin, outline, r_front, r_back)
            head.geoms.append({"type": "mesh", "mesh": mesh, "rgba": fmt(rgba), "class": "visual"})
        head.elements.append(box_element(surf(cx, 0, 57.3), v(13, 2.3, 13), np.eye(3), 0.007))  # round IPS module + acrylic


def servo_frame(zA, yA) -> np.ndarray:
    zA, yA = unit(zA), unit(yA)
    xA = np.cross(yA, zA)
    return np.column_stack([xA, yA, zA])


def add_servo_case(body: Body, O, zA, yA, name=None):
    """HD-1910 case: 20 x 34 x 23 mm (26 with the drive horn), horn face at O, horn 10 mm from the top end (as the CAD)."""
    R = servo_frame(zA, yA)
    O = np.asarray(O, float)
    c = O + R @ v(0, -7, -16)
    body.obox(c, v(10, 17, 13), R, C_SERVO, SERVO_MASS, name=name)


def add_horn(body: Body, O, zA):
    O, zA = np.asarray(O, float), unit(zA)
    body.cyl(O - 3 * zA, O, 6.5, C_HORN, mass=HORN_MASS)


# ---------------------------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------------------------


def build_tree() -> tuple[Body, list[tuple[str, str, float]]]:
    """Returns the root body and the joint couplings (joint, master, ratio; none for now)."""
    COLLISION_MESHES.clear()
    # The upper body (torso, arms, neck, head) is written in its place before the hip-yaw servos were added
    # and lifted by HIP_YAW_LIFT (Body.lift); the legs below the hip-yaw horns are written where they are.
    L = HIP_YAW_LIFT
    torso = Body("torso", v(0, 10, 160), lift=L)

    # --- torso -----------------------------------------------------------------------------
    # Shell: 2.5 mm thick ellipsoid shell with the bottom cut away below z = 160.
    envelope = getattr(CAD, "data", {}).get("envelopes", {}).get("torso")
    torso_center = np.asarray(envelope["center"]) - v(0, 0, L) if envelope else v(0, 10, 180)
    torso_radii = envelope["radii"] if envelope else (57.5, 66.5, 50)
    rear_radius_y = envelope.get("rear_radius_y", torso_radii[1]) if envelope else 51.5
    if rear_radius_y == torso_radii[1]:
        torso.ellipsoid(torso_center, torso_radii, C_FUR, mass=0.0, collide=True, name="torso_collision")
    else:
        mesh_name = "collision_torso_envelope"
        COLLISION_MESHES[mesh_name] = torso_envelope_mesh(torso_radii, rear_radius_y)
        torso._geom({"type": "mesh", "mesh": mesh_name, "pos": fmt(torso._rel(torso.at(torso_center)))},
                    C_FUR, True, True, "torso_collision")
    # The backpack (box, lid and the lid's four screw heads): the robot lies on it, not on the envelope, which stops
    # 5-27 mm short of the lid. The CAD parts' box (export_mujoco.COLLISION_PARTS) once exported; else these numbers.
    torso.box(-40.6, 40.6, 37.9, 65.9, 154.0, 223.7, C_FRAME, mass=0.0, visual=False, collide=True,
              name="backpack_collision")
    torso.elements.append(ellipsoid_element(torso.at(v(0, 10, 196)), (52, 46, 36), 0.0511, shell=True))  # CAD volume x PLA
    torso.ellipsoid(v(0, -36.5, 187), (30, 6, 24), C_CREAM, mass=0.0039)  # belly plate (CAD volume x PLA)
    # Pelvis frame.
    torso.cyl(v(0, 10, 160), v(0, 10, 163), 42, C_FRAME)
    torso.box(-15, 15, 33.3, 36.3, 163, 200, C_FRAME)  # battery strap (printed with the pelvis)
    # Chest frame.
    torso.box(-40, 40, 10.5, 13.5, 163, 198, C_FRAME)
    torso.box(14, 40, -10, 10.5, 163, 166, C_FRAME)
    torso.box(-40, -14, -10, 10.5, 163, 166, C_FRAME)
    torso.box(-17, 17, -12, 10, 201, 204, C_FRAME)  # neck mount (U bracket on the shoulder-pitch cases)
    torso.box(14, 17, -12, 10, 176, 204, C_FRAME)
    torso.box(-17, -14, -12, 10, 176, 204, C_FRAME)
    # Electronics.
    torso.box(-35.3, 35.3, 14, 34.5, 164, 202.2, C_BATT, mass=0.100)  # NP-F550 battery
    torso.box(-20, 20, -28, -23, 168, 196, C_PCB, mass=0.015)  # compute board
    torso.box(-26, 26, 45.5, 47.1, 164.5, 196.5, C_PCB, mass=0.025)  # 52 x 32 mm rear power perfboard
    # IMU on the chest wall's front, 90 degrees in its plane, upper QT socket toward the neck.
    torso.box(-11.43, 11.43, 5.93, 7.5, 166, 191.4, C_PCB, mass=0.003)
    imu = getattr(CAD, "data", {}).get("sensors", {}).get("imu")
    imu_pos = np.asarray(imu["pos"]) - v(0, 0, L) if imu else v(-0.77, 5.3, 178.7)
    # The CAD supplies the nominal chip position. Keep outputs in torso axes, as expected by the policy;
    # the real IMU driver must apply the PCB mounting rotation recorded in the CAD export.
    torso.site("imu", imu_pos)
    torso.box(-21, 21, -35, -33.4, 171, 204, C_PCB, mass=0.009)  # Waveshare on belly; CAD uses maker STEP

    # --- legs --------------------------------------------------------------------------------
    for s, side in ((1, "left"), (-1, "right")):
        def X(a, s=s):  # leg x coordinate: original layout + LEG_OUT (same as mico_robot.py)
            return (a + LEG_OUT) * s

        # Hip yaw: case under the pelvis (on the torso, so written before the lift), its length front to back, horn
        # down on the hip-yaw bracket: one U of three plates, a top plate with a boss up through the yaw bearing to the
        # yaw horn and two plates down the front and back faces of the upright hip-roll case.
        zr, hx = HIP_ROLL_Z, HIP_X * s
        x1, x2 = (HIP_X - 10) * s, (HIP_X + 10) * s  # the roll case's sides
        O = v(hx, HIP_YAW_Y, zr + 13.5 + HIP_YAW_BOSS)
        add_servo_case(torso, O - v(0, 0, L), v(0, 0, -1), v(0, -1, 0))
        hyaw = torso.add(Body(f"{side}_hip_yaw", O, Joint(f"{side}_hip_yaw", v(0, 0, -1), "hd1910", (-0.7, 0.7))))
        add_horn(hyaw, O, v(0, 0, -1))
        hyaw.cyl(O, O - v(0, 0, HIP_YAW_BOSS), BEARING_ID / 2, C_FRAME)  # boss through the yaw bearing
        yh = -16 - HIP_ROLL_FWD  # hip-roll drive horn face
        hyaw.box(x1, x2, yh, yh + 29, zr + 9.5, zr + 13.5, C_FRAME)
        hyaw.box(x1, x2, yh - 4, yh + 3, zr - 24.5, zr + 9.5, C_FRAME)  # front plate (holds the roll bearing)
        hyaw.box(x1, x2, yh + 26, yh + 29, zr - 24.5, zr + 9.5, C_FRAME)
        # Contact boxes for the rest of the limbs (2026-12-14): the CAD parts' box (export_mujoco.COLLISION_PARTS) once
        # exported; else these numbers, the same boxes in the design pose (the arms' before the lift).
        hyaw.box(4.0 * s, 30.0 * s, -13.2, 19.8, 102.5, 148.5, C_FRAME, mass=0.0, visual=False, collide=True,
                 name=f"{side}_hip_yaw_collision")

        # Hip roll: case upright in the hip-yaw bracket, drive horn on the L-shaped hip bracket, which runs out to the
        # hip-pitch drive horn beside the roll case (through its bearing, as at the knee).
        xd = THIGH_X
        O = v(hx, yh, zr)
        add_servo_case(hyaw, O, v(0, -1, 0), v(0, 0, 1))
        yoke = hyaw.add(Body(f"{side}_hip_yoke", O, Joint(f"{side}_hip_roll", v(0, -1, 0), "hd1910", (-0.45, 0.45))))
        add_horn(yoke, O, v(0, -1, 0))
        yoke.cyl(O, O - v(0, 5.9, 0), BEARING_ID / 2, C_FRAME)  # boss through the roll bearing
        yoke.box(x1, X(xd - 5.9), yh - 8.9, yh - 5.9, HIP_PITCH_Z - 10, zr + 10, C_FRAME)  # plate A on the hip-roll drive horn
        yoke.box(X(xd - 8.9), X(xd - 5.9), yh - 8.9, 10, HIP_PITCH_Z - 10, zr + 10, C_FRAME)  # plate B over the hip-pitch drive horn
        O = v(X(xd), 0, HIP_PITCH_Z)
        add_horn(yoke, O, v(-s, 0, 0))
        yoke.cyl(O, O - v(5.9 * s, 0, 0), BEARING_ID / 2, C_FRAME)  # boss through the hip-pitch bearing
        yoke.box(7.0 * s, 45.0 * s, -18.1, 20.2, 117.0, 137.0, C_FRAME, mass=0.0, visual=False, collide=True,
                 name=f"{side}_hip_yoke_collision")

        # Hip pitch: horn on the hip bracket, case on the thigh. Thigh: the hip-pitch and knee cases end to end (the
        # hip-pitch case hanging from its horn, the knee case standing on the knee horn under it), between a bearing
        # plate on their drive faces and an outer plate on their idler horns.
        thigh = yoke.add(Body(f"{side}_thigh", O, Joint(f"{side}_hip_pitch", v(s, 0, 0), "hd1910", (-1.5, 1.5))))
        Ok = v(X(xd), KNEE_Y, KNEE_Z)
        for Oc, yc in ((O, v(0, *THIGH_HP_DIR)), (Ok, v(0, *THIGH_KN_DIR))):
            add_servo_case(thigh, Oc, v(-s, 0, 0), yc)
            Rc = servo_frame(v(-s, 0, 0), yc)
            for z1, z2, hw, rgba in ((-3, THIGH_PLATE_T - 3, BEARING_OD / 2 + 1.5, C_FRAME), (-33, -29, 14, C_FUR)):  # the two plates
                half = v(hw, 13.5, (z2 - z1) / 2)
                thigh.obox(Oc + Rc @ v(0, -13.5, (z1 + z2) / 2), half, Rc, rgba, 8 * half.prod() * RHO_PLATE)
        thigh.box(X(xd + 29), X(xd + 33), -14, 14, KNEE_Z - 14, HIP_PITCH_Z + 14, C_FUR, mass=0.0, visual=False, collide=True,
                  name=f"{side}_thigh_collision")
        thigh.box(38.0 * s, 71.4 * s, -13.0, 13.0, 64.0, 140.0, C_FUR, mass=0.0, visual=False, collide=True,
                  name=f"{side}_thigh_servos_collision")  # the hip-pitch and knee cases and the bearing plate
        O = Ok

        # Knee: case on thigh, horn on shin. Flexion (foot moving back) is negative on the left.
        knee_range = (-2.0, 2.0)
        shin = thigh.add(Body(f"{side}_shin", O, Joint(f"{side}_knee", v(-s, 0, 0), "hd1910", knee_range)))
        add_horn(shin, O, v(-s, 0, 0))
        xs = xd - 5.9  # shin plate's outer face, on the ankle case's drive face
        shin.cyl(O, O - v(5.9 * s, 0, 0), BEARING_ID / 2, C_FUR)  # boss through the knee bearing
        shin.box(X(xs - 4), X(xs), -25, 11, ANKLE_Z - 12.5, KNEE_Z + 10, C_FUR, collide=True, name=f"{side}_shin_collision")

        # Ankle as on Mico v2: case upright on the shin (horns at the bottom), horn on the foot's cup, whose inner
        # cheek turns in a bearing in the shin plate and outer cheek sits on the idler horn.
        O = v(X(xs - 3), 0, ANKLE_Z)
        add_servo_case(shin, O, v(-s, 0, 0), v(0, 0, -1))
        foot = shin.add(Body(f"{side}_foot", O, Joint(f"{side}_ankle", v(-s, 0, 0), "hd1910", (-1.0, 1.0))))
        add_horn(foot, O, v(-s, 0, 0))
        ci, co = xs - 11.9, xs + 26  # inner cheek's inner face, outer cheek's horn face
        # Foot: rigid floor and cheeks above a separate TPU 95A sole. Footprint 8 mm
        # back under the ankle and 14 mm longer at the heel: the CoM sits over the middle of the feet.
        x1, x2, zt = ci, co + 4, SOLE_T
        foot.box(X(ci), X(ci + 3), -11, 11, zt + 3.9, ANKLE_Z + 11, C_FOOT)
        foot.box(X(co), X(co + 4), -11, 11, zt + 3.9, ANKLE_Z + 11, C_FOOT)
        foot.box(X(x1), X(x2), -36, 38, zt, zt + 3.9, C_FOOT, rho=RHO_BLOCK)
        foot.box(X(x1), X(x2), -36, 38, 0, zt, C_FOOT, rho=RHO_TPU, collide=True, name=f"{side}_foot_collision")
        foot.site(f"{side}_foot", v(X(xs + 9), 1, 0))  # footprint centre

    # --- arms --------------------------------------------------------------------------------
    dU, dL = ARM_UPPER_EXT, ARM_UPPER_EXT + ARM_FORE_EXT
    for s, side in ((1, "left"), (-1, "right")):
        def X(a, s=s):  # arm x coordinate outside the shoulder-pitch servo: original layout + ARM_OUT
            return (a + ARM_OUT) * s

        O = v(43 * s, 0, 190)
        add_servo_case(torso, O, v(s, 0, 0), v(0, 0, 1))
        shoulder = torso.add(Body(f"{side}_shoulder", O, Joint(f"{side}_shoulder_pitch", v(s, 0, 0), "hd1910", (-3.1, 3.1)), lift=L))
        add_horn(shoulder, O, v(s, 0, 0))
        shoulder.cyl(v(43 * s, 0, 190), v(46 * s, 0, 190), 12, C_FRAME)
        shoulder.cyl(v(46 * s, 0, 190), v(X(41), 0, 190), 9, C_FRAME)
        shoulder.box(X(40.5), X(43.5), -15.5, 12.5, 178, 202, C_FRAME)  # cap over the roll case's far end
        O = v(X(68), -16, 190)
        add_servo_case(shoulder, O, v(0, -1, 0), v(s, 0, 0))  # lying flat along x, horn at the outer end
        # Contact boxes for the arm's links (2026-12-14), as for the legs' (hip yaw, above): CAD box, else these.
        shoulder.box(40.0 * s, 111.5 * s, -15.5, 12.5, 178.0, 202.0, C_FRAME, mass=0.0, visual=False, collide=True,
                     name=f"{side}_shoulder_collision")

        upper = shoulder.add(Body(f"{side}_upper_arm", O, Joint(f"{side}_shoulder_roll", v(0, -1, 0), "hd1910", (-1.6, 1.6)), lift=L))
        add_horn(upper, O, v(0, -1, 0))
        upper.box(X(53.5), X(81.5), -19, -16, 128 - dU, 204, C_FUR)  # (the collar's width all the way up)
        upper.box(X(58), X(78), -16, -10, 128 - dU, 167.5 - dU, C_FUR)
        O = v(X(82), 0, 140 - dU)
        add_servo_case(upper, O, v(s, 0, 0), v(0, 0, -1))
        upper.box(87.5 * s, 115.5 * s, -19.5, 16.5, 112.5, 204.0, C_FUR, mass=0.0, visual=False, collide=True,
                  name=f"{side}_upper_arm_collision")

        fore = upper.add(Body(f"{side}_forearm", O, Joint(f"{side}_elbow", v(s, 0, 0), "hd1910", (-2.0, 2.0)), lift=L))
        add_horn(fore, O, v(s, 0, 0))
        fore.box(X(82), X(85), -12, 12, 93 - dL, 152 - dU, C_FUR)  # (the palm's width all the way up)
        fore.box(X(50), X(53), -12, 12, 93 - dL, 152 - dU, C_FUR)
        # Palm block, one piece with the plates, spans the forearm edge to edge.
        fore.box(X(50), X(85), -12, 12, 72 - dL, 93 - dL, C_FUR, mass=0,
                 collide=True, visual=False, name=f"{side}_hand_collision")
        fore.box(X(50), X(85), -12, 12, 72 - dL + PALM_PAD_T, 93 - dL, C_FUR, rho=RHO_BLOCK)
        fore.box(X(50), X(85), -12, 12, 72 - dL, 72 - dL + PALM_PAD_T, C_FOOT, rho=RHO_TPU)
        fore.box(83.5 * s, 119.5 * s, -12.0, 12.0, 57.0, 134.0, C_FUR, mass=0.0, visual=False, collide=True,
                 name=f"{side}_forearm_collision")  # the forearm above the hand's box

    # --- neck and head -------------------------------------------------------------------------
    # Pitch at the bottom (case on the chest top bar), then yaw on the neck bracket, then roll in the head.
    O = v(14.5, 0, NECK_PITCH_Z)
    add_servo_case(torso, O, v(1, 0, 0), v(0, 0, 1))
    neck1 = torso.add(Body("neck_1", O, Joint("neck_pitch", v(1, 0, 0), "hd1910", NECK_PITCH_RANGE), lift=L))
    add_horn(neck1, O, v(1, 0, 0))
    add_horn(neck1, O - v(29, 0, 0), v(-1, 0, 0))
    for x1, x2 in ((14.5, 17.5), (-17.5, -14.5)):  # neck bracket: an arm on each pitch horn, a plate on top
        neck1.box(x1, x2, -12, 12, NECK_PITCH_Z - 12, NECK_YAW_Z - 26, C_FRAME)
    neck1.box(-17.5, 17.5, -22.5, 12.5, NECK_YAW_Z - 29, NECK_YAW_Z - 26, C_FRAME)
    O = v(0, -12, NECK_YAW_Z)
    add_servo_case(neck1, O, v(0, 0, 1), v(0, -1, 0))

    neck2 = neck1.add(Body("neck_2", O, Joint("neck_yaw", v(0, 0, 1), "hd1910", (-1.2, 1.2)), lift=L))
    add_horn(neck2, O, v(0, 0, 1))
    neck2.box(-12,12,-24,5.5,NECK_YAW_Z,NECK_YAW_Z+3.5,C_FRAME)
    neck2.box(-12,12,.5,4.5,NECK_YAW_Z,HEAD_Z+14.5,C_FRAME)
    neck2.box(-19.5,18,-11.5,5.5,HEAD_Z+11.5,HEAD_Z+14.5,C_FRAME)
    O = v(5, 17, HEAD_Z + 25)  # 29 mm behind the head centre
    add_servo_case(neck2, O, v(0,1,0), v(1,0,0))

    head = neck2.add(Body("head", O, Joint("neck_roll", v(0,1,0), "hd1910", (-0.6,0.6)), lift=L))
    add_horn(head,O,v(0,1,0))
    head.box(-8,18,17,20.5,HEAD_Z+13,HEAD_Z+37,C_FRAME)
    head.box(-30,30,17,20.5,HEAD_Z+29,HEAD_Z+35,C_FRAME)
    Hc = v(0, -12, HEAD_Z)
    head.sphere(Hc, HEAD_R, C_FUR, mass=0.0, collide=True, name="head_collision")
    head.elements.append(sphere_element(head.at(Hc + v(0, 3, 6)), HEAD_R - 1, 0.1027, shell=True))  # shell minus openings (CAD volume x PLA), no face mask
    for s, side in ((1, "left"), (-1, "right")):
        dC = unit(v(CHEEK_DIR[0] * s, CHEEK_DIR[1], CHEEK_DIR[2]))
        head.cyl(Hc + (57.6 + HEAD_DR) * dC, Hc + (58.5 + HEAD_DR) * dC, 6.5, C_BLUSH, mass=0.0)
        head.cyl(v((60 + HEAD_DR) * s, -18, HEAD_Z + 6), v((60 + HEAD_DR) * s, -6, HEAD_Z + 6), 21, C_FUR, mass=0.0054)  # ear (CAD volume x PLA block)
        head.cyl(v((60 + HEAD_DR) * s, -19.5, HEAD_Z + 6), v((60 + HEAD_DR) * s, -18, HEAD_Z + 6), 12, C_CREAM, mass=0.0)
    add_visor(head, head.at(Hc))
    dN = unit(v(*NOSE_DIR))
    # Primitive fallback only: the normal build imports the complete maker camera,
    # printed surround/carriers, FFC and their exact mass/inertia from CAD.
    head.cyl(Hc + 54.65 * dN, Hc + 60.3 * dN, 3.475, C_EYE, mass=0.004)
    dM = unit(v(*MOUTH_DIR))
    for k in range(25):  # thin stitched smile
        t = -1 + k / 12
        head.sphere(Hc + (58.3 + HEAD_DR) * unit(dM + v(10 * t, 0, 3 * t * t) / 58), 0.9, C_NOSE, mass=0.0)

    couplings: list[tuple[str, str, float]] = []
    return torso, couplings


# Feetech HD-1910-C001 on the 7.4 V battery: stall torque and armature from mico/servo.py (BAM-identified 1910),
# kp the firmware's factory P gain as a stiffness (N m/rad).
# Armature = rotor inertia x gear ratio^2 (estimates, identify on hardware before sim-to-real).
SERVO_CLASSES = {
    "hd1910": {"kp": 6.5, "force": 1.09, "armature": 1.6e-3, "damping": 0.05, "frictionloss": 0.014},
    "passive": {"armature": 1.0e-5, "damping": 0.002, "frictionloss": 0.0},
}


def _write_body(parent_el: ET.Element, body: Body, parent_origin: np.ndarray, free: bool = False):
    el = ET.SubElement(parent_el, "body", name=body.name, pos=fmt((body.origin - parent_origin) * MM))
    m, com, inertia = combine(body.elements)
    I = inertia * MM * MM  # kg mm^2 -> kg m^2
    ET.SubElement(
        el,
        "inertial",
        pos=" ".join(f"{x:.9g}" for x in (com - body.origin) * MM),
        mass=f"{m:.9g}",
        fullinertia=" ".join(f"{x:.9g}" for x in [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]),
    )
    if free:
        ET.SubElement(el, "freejoint", name="root")
    if body.joint is not None:
        j = body.joint
        ET.SubElement(el, "joint", name=j.name, axis=fmt(j.axis), range=fmt(j.range), **{"class": j.servo})
    for g in body.geoms:
        ET.SubElement(el, "geom", **g)
    for s in body.sites:
        ET.SubElement(el, "site", **s)
    for child in body.children:
        _write_body(el, child, body.origin)
    return el


def _iter_bodies(body: Body):
    yield body
    for c in body.children:
        yield from _iter_bodies(c)


def _apply_cad(root: Body, couplings) -> None:
    """Swap the primitive visuals and mass model for the Onshape meshes and mass properties."""
    mesh_dir = ASSET_DIR / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    stale = set(mesh_dir.glob("*.stl"))  # (removed at the end unless written again; unchanged ones aren't rewritten)
    MESHES.clear()
    FILE_MESHES.clear()
    for b in _iter_bodies(root):
        jname = b.joint.name if b.joint is not None else None
        link = CAD.link_for(jname)
        if link is None:
            CAD.report.append(f"  body {b.name}: no CAD link, primitives kept")
            continue
        extra = []
        parts = [link, *extra]
        b.elements = [MassElement(lk.mass, lk.com, lk.inertia) for lk in parts if lk.mass > 0]
        b.geoms = [g for g in b.geoms if g.get("class") != "visual"]
        for name, path, rgba in CAD.write_meshes(link, extra, mesh_dir, b.name):
            stale.discard(path)
            FILE_MESHES[name] = (str(path.relative_to(ASSET_DIR)), rgba)
            b.geoms.append({"type": "mesh", "mesh": name, "pos": fmt(-b.origin * MM), "rgba": fmt(rgba), "class": "visual"})
    for old in stale:
        old.unlink()
    _add_guard_boxes(root)
    for joint, master, ratio in couplings:
        cad = CAD.relations.get(joint)
        if cad is None:
            CAD.report.append(f"  coupling {joint} = {ratio:g} x {master}: no CAD gear relation")
        elif cad[0] != master or abs(abs(cad[1]) - ratio) > 1e-6:
            CAD.report.append(f"  coupling {joint} = {ratio:g} x {master}: CAD says {cad[1]:g} x {cad[0]}  <-- differs")


GUARD_PAIRS: list[tuple[str, str]] = []  # (geom, geom) the clearance policy keeps CLEARANCE apart, filled by _add_guard_boxes
CLEARANCE = {"mm": 0.0}


def _add_guard_boxes(root: Body) -> None:
    """The clearance policy's guard boxes (CAD export, mico_robot.CLEARANCE_LIMBS) as geoms of class "guard", which
    touch nothing but each other through explicit contact pairs: one pair per two boxes on linked bodies, with a
    margin of the clearance, so the simulation keeps the limbs apart as mico/clearance.py does on the robot."""
    GUARD_PAIRS.clear()
    cl = getattr(CAD, "clearance", None)
    if not cl:
        CAD.report.append("  no clearance policy in the CAD export: no guard boxes")
        return
    CLEARANCE["mm"] = cl["mm"]
    bodies = {b.name: b for b in _iter_bodies(root)}
    names = {}
    for body, boxes in cl["boxes"].items():
        b = bodies[body]
        names[body] = []
        for k, bx in enumerate(boxes):
            R = np.array(bx["axes"], float).T  # columns: the box axes
            name = f"{body}_guard_{k}"
            b.geoms.append({"type": "box", "name": name, "class": "guard", "pos": fmt((np.array(bx["center"]) - b.origin) * MM),
                            "size": fmt(np.array(bx["half"]) * MM), "xyaxes": fmt(list(R[:, 0]) + list(R[:, 1]))})
            names[body].append(name)
    for a, b in cl["pairs"]:
        GUARD_PAIRS.extend((ga, gb) for ga in names[a] for gb in names[b])


def build_xml(keyframes: dict[str, list[float]] | None = None) -> str:
    if CAD is not None:
        CAD.report.clear()
    root_body, couplings = build_tree()
    if CAD is not None:
        _apply_cad(root_body, couplings)
    mj = ET.Element("mujoco", model="mico")
    ET.SubElement(mj, "compiler", angle="radian", autolimits="true")
    ET.SubElement(mj, "option", timestep="0.002", integrator="implicitfast")
    if MESHES or FILE_MESHES or COLLISION_MESHES:
        asset = ET.SubElement(mj, "asset")
        for name, (V, F) in (MESHES | COLLISION_MESHES).items():
            ET.SubElement(asset, "mesh", name=name, vertex=fmt(V.flatten()), face=" ".join(str(int(i)) for i in F.flatten()))
        for name, (file, _) in FILE_MESHES.items():
            ET.SubElement(asset, "mesh", name=name, file=file)

    default = ET.SubElement(mj, "default")
    mico = ET.SubElement(default, "default", **{"class": "mico"})
    vis = ET.SubElement(mico, "default", **{"class": "visual"})
    ET.SubElement(vis, "geom", contype="0", conaffinity="0", group="2", mass="0")
    col = ET.SubElement(mico, "default", **{"class": "collision"})
    ET.SubElement(col, "geom", contype="2", conaffinity="1", group="3", mass="0", condim="3",
                  friction="1.0 0.005 0.0001", rgba="0.8 0.2 0.2 0.25")
    guard = ET.SubElement(mico, "default", **{"class": "guard"})  # touch only each other, through GUARD_PAIRS
    ET.SubElement(guard, "geom", contype="0", conaffinity="0", group="4", mass="0", rgba="0.9 0.6 0.1 0.25")
    for name, p in SERVO_CLASSES.items():
        d = ET.SubElement(mico, "default", **{"class": name})
        ET.SubElement(d, "joint", armature=f"{p['armature']:g}", damping=f"{p['damping']:g}",
                      frictionloss=f"{p['frictionloss']:g}")
        if "kp" in p:
            ET.SubElement(d, "position", kp=f"{p['kp']:g}", forcerange=f"{-p['force']:g} {p['force']:g}",
                          inheritrange="1")
    ET.SubElement(mico, "site", group="5", rgba="1 0 0 1")

    world = ET.SubElement(mj, "worldbody")
    top = _write_body(world, root_body, v(0, 0, 0), free=True)
    top.set("childclass", "mico")

    if GUARD_PAIRS:
        contact = ET.SubElement(mj, "contact")
        for ga, gb in GUARD_PAIRS:
            ET.SubElement(contact, "pair", geom1=ga, geom2=gb, condim="1", margin=f"{CLEARANCE['mm'] * MM:g}")

    eq = ET.SubElement(mj, "equality")
    for joint, master, ratio in couplings:
        ET.SubElement(eq, "joint", joint1=joint, joint2=master, polycoef=f"0 {ratio:g} 0 0 0",
                      solref="0.004 1")

    act = ET.SubElement(mj, "actuator")
    for b in _iter_bodies(root_body):
        if b.joint is not None and b.joint.servo != "passive":
            ET.SubElement(act, "position", name=b.joint.name, joint=b.joint.name, **{"class": b.joint.servo})

    sens = ET.SubElement(mj, "sensor")
    ET.SubElement(sens, "gyro", name="imu_gyro", site="imu")
    ET.SubElement(sens, "accelerometer", name="imu_acc", site="imu")
    ET.SubElement(sens, "framequat", name="imu_quat", objtype="site", objname="imu")
    ET.SubElement(sens, "velocimeter", name="imu_vel", site="imu")

    if keyframes:
        kf = ET.SubElement(mj, "keyframe")
        for name, qpos in keyframes.items():
            ET.SubElement(kf, "key", name=name, qpos=fmt(qpos))

    ET.indent(mj, space="  ")
    return '<!-- Generated by mico/model_builder.py - do not edit by hand. -->\n' + ET.tostring(mj, encoding="unicode") + "\n"


SCENE_XML = """<mujoco model="mico scene">
  <include file="mico.xml"/>
  <statistic center="0 0 0.18" extent="0.5"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="140" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" contype="1" conaffinity="2"
      friction="1.0 0.005 0.0001"/>
  </worldbody>
</mujoco>
"""

# Standing (CAD zero pose) and the walking-ready stance, as leg angles (left-side signs; servo signs flip with side).
# Stance (since 2026-10-21): knees pointing back, the thigh (hip to knee axis) 13.5 deg behind the vertical and the
# shin (knee to ankle) 23 deg in front of it, feet flat. From the CAD's zero pose (a straight leg, the thigh at
# THIGH_0 and the shin at SHIN_0 from the vertical, + forward): + hip turns the thigh back, + knee the shin forward
# of the thigh line.
THIGH_0 = math.degrees(math.atan2(-KNEE_Y, HIP_PITCH_Z - KNEE_Z))
SHIN_0 = math.degrees(math.atan2(KNEE_Y, KNEE_Z - ANKLE_Z))
STAND_HIP = math.radians(THIGH_0 + 13.5)
STAND_KNEE = math.radians(23 - SHIN_0) + STAND_HIP
STAND_ANKLE = STAND_HIP - STAND_KNEE  # feet flat: ankle = hip - knee
ELBOW_BEND = 0.5  # rad, keeps the long monkey arms off the floor
ARM_ROLL = 0.12  # rad, shoulder roll outward (left-side sign) in every pose: the hands clear the thighs beside them


def default_joint_targets() -> dict[str, float]:
    q = {}
    for s, side in ((1, "left"), (-1, "right")):
        q[f"{side}_hip_pitch"] = s * STAND_HIP
        q[f"{side}_knee"] = s * STAND_KNEE
        q[f"{side}_ankle"] = s * STAND_ANKLE
        q[f"{side}_shoulder_roll"] = s * ARM_ROLL
        q[f"{side}_elbow"] = -s * ELBOW_BEND
    return q


# All fours: legs reaching forward under the body (thigh and shin both tilted forward) and arms nearly
# straight, the torso pitched forward until hands and feet both reach the floor (the pitch is solved in
# _keyframes), with feet and hands flat and the head looking ahead.
# (Joint angles from the straight-leg zero pose since 2026-10-21: the thigh and shin as before, when the zero pose had the
# thigh 22.8 deg forward and the knee bent 35.3 deg: hip -1.47 -> -1.87, knee -0.35 -> -0.97.)
# (2026-10-27, hip-roll axis level with the hip-pitch axis, the body 4.42 mm lower on the legs: hip -1.87 -> -1.79,
# knee -0.97 -> -0.85, so hands and feet meet the floor together again: torso pitch 0.876 -> 0.898 rad, hands at
# most 1.2 mm under the feet at any pitch, before 1.1.)
FOURS_HIP = -1.79  # rad, hip flexion (left-side sign)
FOURS_KNEE = -0.85  # rad, less than the hip flexion minus the torso pitch, so the shin also tilts forward
FOURS_ELBOW = -0.1  # rad, a slight natural bend
FOURS_NECK_LIFT = 0.7  # rad, most the neck may lift the head back up (mico_robot.JOINT_LIMITS neck_pitch: -0.7)


def all_fours_joint_targets(pitch: float) -> dict[str, float]:
    """Joint angles on all fours with the torso pitched forward by `pitch` (rad, about +X)."""
    q = {"neck_pitch": -min(pitch, FOURS_NECK_LIFT)}
    for s, side in ((1, "left"), (-1, "right")):
        q[f"{side}_hip_pitch"] = s * FOURS_HIP
        q[f"{side}_knee"] = s * FOURS_KNEE
        q[f"{side}_ankle"] = s * (pitch + FOURS_HIP - FOURS_KNEE)  # foot level: pitch + hip - knee - ankle = 0
        q[f"{side}_shoulder_pitch"] = s * (-pitch - FOURS_ELBOW)  # forearm vertical, hand flat
        q[f"{side}_shoulder_roll"] = s * ARM_ROLL
        q[f"{side}_elbow"] = s * FOURS_ELBOW
    return q


# Sitting: bottom down and the torso upright, knees up with the feet flat on the floor in front, hands propped
# lightly on the floor behind and the head level (simulated settling in _keyframes leaves the torso within 1 deg of
# upright, so the ankles and neck are set for an upright torso). The bottom (thigh ends) carries ~60 % of the weight,
# the feet ~20 % and the hands ~20 %.
# (From the straight-leg zero pose since 2026-10-21: the knee folded as before, -0.6 -> -1.22; the hip -2.0 -> -2.1,
# the thighs 17 deg less steep than before: at -2.3 the torso tipped 5.6 deg back in 3 s.)
SIT_HIP = -2.1  # rad, hip flexion (left-side sign): thighs rising forward to the knees
SIT_KNEE = -1.22  # rad
SIT_ANKLE = SIT_HIP - SIT_KNEE  # rad, feet flat: hip - knee - ankle = 0 with the torso upright
SIT_SHOULDER = 1.15  # rad, arms reaching back to the floor behind
SIT_ELBOW = -1.0  # rad, forearms down to the floor
SIT_NECK = 0.0  # rad, head level


def sit_joint_targets() -> dict[str, float]:
    q = {"neck_pitch": SIT_NECK}
    for s, side in ((1, "left"), (-1, "right")):
        q[f"{side}_hip_pitch"] = s * SIT_HIP
        q[f"{side}_knee"] = s * SIT_KNEE
        q[f"{side}_ankle"] = s * SIT_ANKLE
        q[f"{side}_shoulder_pitch"] = s * SIT_SHOULDER
        q[f"{side}_shoulder_roll"] = s * ARM_ROLL
        q[f"{side}_elbow"] = s * SIT_ELBOW
    return q


def _keyframes(xml_without_keys: str) -> dict[str, list[float]]:
    import mujoco

    tmp = ASSET_DIR / "_keyframes_tmp.xml"  # mesh files resolve relative to the assets folder
    tmp.write_text(xml_without_keys)
    try:
        model = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    data = mujoco.MjData(model)

    def lowest(part: str) -> float:
        return min(_geom_min_z(model, data, model.geom(f"{side}_{part}_collision").id) for side in ("left", "right"))

    def pose(targets: dict[str, float], pitch: float = 0.0) -> None:
        mujoco.mj_resetData(model, data)
        data.qpos[3:7] = [math.cos(pitch / 2), math.sin(pitch / 2), 0.0, 0.0]
        for jname, val in targets.items():
            data.qpos[model.joint(jname).qposadr[0]] = val
        mujoco.mj_kinematics(model, data)

    keys = {}
    for key_name, targets in (("stand", {}), ("walk_ready", default_joint_targets())):
        pose(targets)
        data.qpos[2] -= lowest("foot")  # put the lowest foot-collision point on the floor
        keys[key_name] = list(data.qpos)

    # All fours: bisect the torso pitch until the hands reach down exactly as far as the feet.
    lo, hi = 0.0, math.pi / 2
    for _ in range(50):
        pitch = (lo + hi) / 2
        pose(all_fours_joint_targets(pitch), pitch)
        lo, hi = (pitch, hi) if lowest("hand") > lowest("foot") else (lo, pitch)
    if abs(lowest("hand") - lowest("foot")) > 1e-6:
        raise ValueError("all_fours: no torso pitch puts hands and feet on the floor together, change FOURS_*")
    data.qpos[2] -= lowest("foot")
    keys["all_fours"] = list(data.qpos)

    keys["sit"] = _settle_sit(xml_without_keys)
    return keys


def _settle_sit(xml_without_keys: str) -> list[float]:
    """Sit: place the robot upright just above the floor in the sitting pose, then simulate it settling with the
    servos holding the pose (needs the scene's floor)."""
    import mujoco

    robot, scene = ASSET_DIR / "_keyframes_tmp.xml", ASSET_DIR / "_keyframes_scene_tmp.xml"
    robot.write_text(xml_without_keys)
    scene.write_text(SCENE_XML.replace('file="mico.xml"', f'file="{robot.name}"'))
    try:
        model = mujoco.MjModel.from_xml_path(str(scene))
    finally:
        robot.unlink()
        scene.unlink()
    data = mujoco.MjData(model)
    for jname, val in sit_joint_targets().items():
        data.qpos[model.joint(jname).qposadr[0]] = val
    mujoco.mj_kinematics(model, data)
    floor = model.geom("floor").id
    data.qpos[2] -= min(_geom_min_z(model, data, g) for g in range(model.ngeom) if model.geom_contype[g] and g != floor)
    data.qpos[2] += 0.001
    hold = np.array([data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]] for a in range(model.nu)])
    for _ in range(int(3.0 / model.opt.timestep)):
        data.ctrl[:] = hold
        mujoco.mj_step(model, data)
    if np.abs(data.qvel).max() > 0.01 or data.xmat[model.body("torso").id][8] < 0.7:
        raise ValueError("sit: the robot does not come to rest sitting up, change SIT_*")
    return list(data.qpos)


def _geom_min_z(model, data, gid) -> float:
    R = data.geom_xmat[gid].reshape(3, 3)
    aabb = model.geom_aabb[gid]
    c = data.geom_xpos[gid] + R @ aabb[:3]
    return float(c[2] - np.abs(R[2]) @ aabb[3:])


def write_assets(out_dir: Path = ASSET_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    xml = build_xml()
    keys = _keyframes(xml)
    from mico.onshape_import import write_if_changed

    write_if_changed(out_dir / "mico.xml", build_xml(keys).encode())
    write_if_changed(out_dir / "scene.xml", SCENE_XML.encode())
    if out_dir == ASSET_DIR and (ASSET_DIR.parents[1] / "cad/rollerblades/parts.json").exists():
        from mico.rollerblade import write_worlds
        write_worlds()
    return out_dir / "scene.xml"


def use_cad(enable: bool = True) -> bool:
    """Build from the CAD export when it exists (returns whether it is used): the FreeCAD export
    (cad/freecad_export.json, the current design) first, else the older Onshape export."""
    global CAD
    CAD = None
    if enable:
        from mico.freecad_import import EXPORT_JSON, FreeCadModel

        if EXPORT_JSON.exists():
            CAD = FreeCadModel(EXPORT_JSON)
            return True
        from mico.onshape_import import EXPORT_XML, CadModel

        if EXPORT_XML.exists():
            CAD = CadModel(EXPORT_XML)
    return CAD is not None


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--primitives", action="store_true", help="ignore the CAD export, use the primitive shapes")
    args = ap.parse_args()
    if use_cad(not args.primitives):
        print(f"building from the CAD export {CAD.path}")
    else:
        print("building from primitives (no CAD export)")
    print(write_assets())
    if CAD is not None:
        print("CAD vs builder:")
        print("\n".join(CAD.report))
