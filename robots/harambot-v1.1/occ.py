"""FreeCAD's Part / Base API on plain OpenCascade (OCP, the `cadquery-ocp` package): just what the Harambot CAD code uses.

The design code (mico_robot.py, fasteners.py, checks/, the exports) was written against FreeCAD's `Part`,
`Vector` and `Matrix`; this module provides the same names, method names and semantics, so those files only swap
their imports (see kernel.py). Lengths in mm, angles as FreeCAD takes them (degrees for rotate, radians for Matrix).

    from occ import Part, MeshPart, Matrix, Vector
"""
from __future__ import annotations

import io
import math

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_CompCurve, BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BOPAlgo import BOPAlgo_GlueShift
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (BRepBuilderAPI_Copy, BRepBuilderAPI_GTransform, BRepBuilderAPI_MakeEdge,
                                BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeVertex,
                                BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell, BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder,
                             BRepPrimAPI_MakePrism, BRepPrimAPI_MakeSphere)
from OCP.BRepTools import BRepTools
from OCP.Bnd import Bnd_Box
from OCP.GC import GC_MakeArcOfCircle, GC_MakeSegment
from OCP.GCPnts import GCPnts_AbscissaPoint, GCPnts_UniformAbscissa
from OCP.GProp import GProp_GProps
from OCP.Geom import Geom_BSplineCurve
from OCP.GeomAPI import GeomAPI_Interpolate, GeomAPI_ProjectPointOnSurf
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.GeomLProp import GeomLProp_CLProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_Reader
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.TopAbs import (TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON,
                        TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE)
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape, TopTools_ListOfShape
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_GTrsf, gp_Mat, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec, gp_XYZ

# ---------------------------------------------------------------------------------------------
# Base: Vector, Matrix, BoundBox
# ---------------------------------------------------------------------------------------------


class Vector:
    """FreeCAD Base.Vector: mutable 3D vector; v * w is the dot product, normalize() works in place."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        if isinstance(x, (Vector, tuple, list)):
            x, y, z = x[0], x[1], x[2]
        elif isinstance(x, (gp_Pnt, gp_Vec, gp_Dir, gp_XYZ)):
            x, y, z = x.X(), x.Y(), x.Z()
        self.x, self.y, self.z = float(x), float(y), float(z)

    # sequence protocol
    def __getitem__(self, i):
        return (self.x, self.y, self.z)[i]

    def __setitem__(self, i, val):
        setattr(self, "xyz"[i], float(val))

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def __len__(self):
        return 3

    def __repr__(self):
        return "Vector (%r, %r, %r)" % (self.x, self.y, self.z)

    # arithmetic
    def __add__(self, o):
        return Vector(self.x + o[0], self.y + o[1], self.z + o[2])

    __radd__ = __add__

    def __sub__(self, o):
        return Vector(self.x - o[0], self.y - o[1], self.z - o[2])

    def __rsub__(self, o):
        return Vector(o[0] - self.x, o[1] - self.y, o[2] - self.z)

    def __neg__(self):
        return Vector(-self.x, -self.y, -self.z)

    def __mul__(self, k):
        if isinstance(k, Vector):
            return self.dot(k)
        return Vector(self.x * k, self.y * k, self.z * k)

    def __rmul__(self, k):
        return Vector(self.x * k, self.y * k, self.z * k)

    def __truediv__(self, k):
        return Vector(self.x / k, self.y / k, self.z / k)

    def __eq__(self, o):
        try:
            return (self - o).Length < 1e-7
        except Exception:
            return False

    def __hash__(self):
        return hash((self.x, self.y, self.z))

    def __bool__(self):
        return True

    @property
    def Length(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def dot(self, o):
        return self.x * o[0] + self.y * o[1] + self.z * o[2]

    def cross(self, o):
        return Vector(self.y * o[2] - self.z * o[1], self.z * o[0] - self.x * o[2], self.x * o[1] - self.y * o[0])

    def normalize(self):
        n = self.Length
        if n == 0:
            raise ValueError("Cannot normalize null vector")
        self.x, self.y, self.z = self.x / n, self.y / n, self.z / n
        return self

    def multiply(self, k):
        self.x, self.y, self.z = self.x * k, self.y * k, self.z * k
        return self

    def scale(self, a, b, c):
        self.x, self.y, self.z = self.x * a, self.y * b, self.z * c
        return self

    def add(self, o):
        return self + o

    def sub(self, o):
        return self - o

    def getAngle(self, o):
        c = self.dot(o) / (self.Length * Vector(o).Length)
        return math.acos(max(-1.0, min(1.0, c)))

    def distanceToPoint(self, o):
        return (self - o).Length

    def isEqual(self, o, tol):
        return (self - o).Length <= tol

    # OCC conversions
    def pnt(self):
        return gp_Pnt(self.x, self.y, self.z)

    def vec(self):
        return gp_Vec(self.x, self.y, self.z)

    def dir(self):
        return gp_Dir(self.x, self.y, self.z)


def _V(p):
    return p if isinstance(p, Vector) else Vector(p)


class Matrix:
    """FreeCAD Base.Matrix: 4x4, row-major; move / scale / rotateX.. pre-multiply (apply after), multiply = self * m."""

    def __init__(self, *a):
        if len(a) == 1 and isinstance(a[0], Matrix):
            self.m = [row[:] for row in a[0].m]
        elif len(a) == 16:
            self.m = [[float(a[4 * i + j]) for j in range(4)] for i in range(4)]
        elif len(a) == 0:
            self.m = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        else:
            raise TypeError("Matrix() takes 0 or 16 numbers")

    @property
    def A(self):
        return tuple(v for row in self.m for v in row)

    def __getattr__(self, name):  # A11 .. A44
        if len(name) == 3 and name[0] == "A" and name[1:].isdigit():
            return self.m[int(name[1]) - 1][int(name[2]) - 1]
        raise AttributeError(name)

    def _pre(self, o):
        self.m = Matrix._mul(o.m, self.m)

    @staticmethod
    def _mul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    def move(self, x, y=None, z=None):
        if y is None:
            x, y, z = x[0], x[1], x[2]
        self.m[0][3] += x
        self.m[1][3] += y
        self.m[2][3] += z

    def scale(self, x, y=None, z=None):
        if y is None:
            if isinstance(x, (Vector, tuple, list)):
                x, y, z = x[0], x[1], x[2]
            else:
                y = z = x
        s = Matrix()
        s.m[0][0], s.m[1][1], s.m[2][2] = x, y, z
        self._pre(s)

    def _rot(self, axis, a):
        c, s = math.cos(a), math.sin(a)
        r = Matrix()
        i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
        r.m[i][i], r.m[i][j], r.m[j][i], r.m[j][j] = c, -s, s, c
        self._pre(r)

    def rotateX(self, a):
        self._rot("x", a)

    def rotateY(self, a):
        self._rot("y", a)

    def rotateZ(self, a):
        self._rot("z", a)

    def multiply(self, o):
        if isinstance(o, Matrix):
            r = Matrix()
            r.m = Matrix._mul(self.m, o.m)
            return r
        return self.multVec(o)

    __mul__ = multiply

    def multVec(self, v):
        m = self.m
        x, y, z = v[0], v[1], v[2]
        return Vector(m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
                      m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
                      m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3])

    def inverse(self):
        import numpy as np
        r = Matrix()
        r.m = np.linalg.inv(np.array(self.m)).tolist()
        return r

    def __repr__(self):
        return "Matrix (%s)" % ", ".join("(%s)" % ", ".join("%g" % v for v in row) for row in self.m)

    # OCC conversions
    def trsf(self):
        t = gp_Trsf()
        m = self.m
        t.SetValues(m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3],
                    m[2][0], m[2][1], m[2][2], m[2][3])
        return t

    def gtrsf(self):
        m = self.m
        g = gp_GTrsf()
        g.SetVectorialPart(gp_Mat(m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]))
        g.SetTranslationPart(gp_XYZ(m[0][3], m[1][3], m[2][3]))
        return g

    def is_rigid(self):
        import numpy as np
        R = np.array(self.m)[:3, :3]
        return np.allclose(R @ R.T, np.eye(3), atol=1e-9)


class BoundBox:
    """FreeCAD Base.BoundBox (axis aligned)."""

    def __init__(self, xmin=None, ymin=None, zmin=None, xmax=None, ymax=None, zmax=None):
        if xmin is None:
            self.XMin = self.YMin = self.ZMin = math.inf
            self.XMax = self.YMax = self.ZMax = -math.inf
        else:
            self.XMin, self.YMin, self.ZMin, self.XMax, self.YMax, self.ZMax = xmin, ymin, zmin, xmax, ymax, zmax

    @classmethod
    def _of(cls, box):
        if box.IsVoid():
            return cls()
        return cls(*box.Get())

    @property
    def XLength(self):
        return self.XMax - self.XMin

    @property
    def YLength(self):
        return self.YMax - self.YMin

    @property
    def ZLength(self):
        return self.ZMax - self.ZMin

    @property
    def Center(self):
        return Vector((self.XMin + self.XMax) / 2, (self.YMin + self.YMax) / 2, (self.ZMin + self.ZMax) / 2)

    @property
    def DiagonalLength(self):
        return math.sqrt(self.XLength ** 2 + self.YLength ** 2 + self.ZLength ** 2)

    def isValid(self):
        return self.XMin <= self.XMax

    def enlarge(self, d):
        self.XMin -= d
        self.YMin -= d
        self.ZMin -= d
        self.XMax += d
        self.YMax += d
        self.ZMax += d

    def intersect(self, o):
        return (self.XMin <= o.XMax and o.XMin <= self.XMax and self.YMin <= o.YMax and o.YMin <= self.YMax
                and self.ZMin <= o.ZMax and o.ZMin <= self.ZMax)

    def united(self, o):
        return BoundBox(min(self.XMin, o.XMin), min(self.YMin, o.YMin), min(self.ZMin, o.ZMin),
                        max(self.XMax, o.XMax), max(self.YMax, o.YMax), max(self.ZMax, o.ZMax))

    def add(self, o):
        u = self.united(o)
        self.__dict__.update(u.__dict__)

    def isInside(self, p):
        p = _V(p)
        return self.XMin <= p.x <= self.XMax and self.YMin <= p.y <= self.YMax and self.ZMin <= p.z <= self.ZMax

    def __repr__(self):
        return "BoundBox (%g, %g, %g, %g, %g, %g)" % (self.XMin, self.YMin, self.ZMin, self.XMax, self.YMax, self.ZMax)


# ---------------------------------------------------------------------------------------------
# Geometry wrappers (for isinstance checks and the few queries the code makes)
# ---------------------------------------------------------------------------------------------


class Geometry:
    TypeId = "Part::Geometry"


class Line(Geometry):
    TypeId = "Part::GeomLine"

    def __init__(self, base=None, direction=None):
        self.Location = _V(base) if base is not None else Vector()
        self.Direction = _V(direction) if direction is not None else Vector(0, 0, 1)


class OtherCurve(Geometry):
    TypeId = "Part::GeomCurve"


class Surface(Geometry):
    TypeId = "Part::GeomSurface"

    def __init__(self, handle):
        self._s = handle

    def parameter(self, p):
        proj = GeomAPI_ProjectPointOnSurf(_V(p).pnt(), self._s)
        u, v = proj.LowerDistanceParameters()
        return u, v

    def value(self, u, v):
        return Vector(self._s.Value(u, v))


class Plane(Surface):
    TypeId = "Part::GeomPlane"

    def __init__(self, handle, gp):
        super().__init__(handle)
        self._gp = gp  # gp_Pln

    @property
    def Axis(self):
        return Vector(self._gp.Axis().Direction())

    @property
    def Position(self):
        return Vector(self._gp.Location())


class Cylinder(Surface):
    TypeId = "Part::GeomCylinder"

    def __init__(self, handle, gp):
        super().__init__(handle)
        self._gp = gp  # gp_Cylinder

    @property
    def Axis(self):
        return Vector(self._gp.Axis().Direction())

    @property
    def Center(self):
        return Vector(self._gp.Location())

    @property
    def Radius(self):
        return self._gp.Radius()


# ---------------------------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------------------------

def topods_to_brep(s: TopoDS_Shape) -> bytes:
    buf = io.BytesIO()
    BRepTools.Write_s(s, buf)
    return buf.getvalue()


def topods_from_brep(data: bytes) -> TopoDS_Shape:
    """A TopoDS shape read back from BREP text, cast to its own type (TopoDS_Edge, TopoDS_Solid, ...)."""
    s = TopoDS_Shape()
    BRepTools.Read_s(s, io.BytesIO(data), BRep_Builder())
    if s.IsNull():
        return s
    cast = {TopAbs_COMPOUND: TopoDS.Compound_s, TopAbs_COMPSOLID: TopoDS.CompSolid_s, TopAbs_SOLID: TopoDS.Solid_s,
            TopAbs_SHELL: TopoDS.Shell_s, TopAbs_FACE: TopoDS.Face_s, TopAbs_WIRE: TopoDS.Wire_s,
            TopAbs_EDGE: TopoDS.Edge_s, TopAbs_VERTEX: TopoDS.Vertex_s}.get(s.ShapeType())
    return cast(s) if cast else s


_TYPES = {}


def _wrap(s: TopoDS_Shape):
    """Wrap a TopoDS_Shape in the Python class of its type (Solid, Face, Edge, ...)."""
    if s is None or s.IsNull():
        return Shape()
    return _TYPES.get(s.ShapeType(), Shape)(s)


def _sub(shape, typ):
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, typ, m)
    return [_wrap(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def _items(lst):
    """Items of a TopTools_ListOfShape (iterating it from Python is slow: ~2.5 ms per list)."""
    n = lst.Size()
    if n <= 2:
        return [lst.First(), lst.Last()][:n] if n == 2 else ([lst.First()] if n else [])
    c = TopTools_ListOfShape()
    c.Assign(lst)
    out = []
    while c.Size():
        out.append(c.First())
        c.RemoveFirst()
    return out


def _props(shape, kind):
    p = GProp_GProps()
    if kind == "volume":
        BRepGProp.VolumeProperties_s(shape, p)
    elif kind == "surface":
        BRepGProp.SurfaceProperties_s(shape, p)
    else:
        BRepGProp.LinearProperties_s(shape, p)
    return p


def _shapes(x):
    out = []
    for s in (x if isinstance(x, (list, tuple)) else [x]):
        out.append(s.wrapped if isinstance(s, Shape) else s)
    return out


def _listof(shapes):
    lst = TopTools_ListOfShape()
    for s in shapes:
        lst.Append(s)
    return lst


def _boolean(op, a, tools, glue=False, obb=True):
    """Boolean `op` of shape `a` with one or many `tools`; obb pre-filters the interfering pairs with oriented
    bounding boxes (same result). glue=True (BOPAlgo_GlueShift) is for tools that only share coincident faces with
    `a` and cross none (an inlay cut from the shell it was taken from): same result, faster; on tools that do cross
    `a`'s faces it gives a wrong result (GlueFull already does on inlays, so it is not offered)."""
    op.SetArguments(_listof([a]))
    op.SetTools(_listof(tools))
    op.SetRunParallel(True)
    op.SetUseOBB(obb)
    if glue:
        op.SetGlue(BOPAlgo_GlueShift)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("boolean operation failed")
    return _wrap(op.Shape())


class Shape:
    """FreeCAD Part.Shape: wraps a TopoDS_Shape. Methods that FreeCAD applies in place (translate, rotate, scale,
    transformShape) change this object; the others return new shapes."""

    def __init__(self, wrapped: TopoDS_Shape | None = None):
        self.wrapped = wrapped if wrapped is not None else TopoDS_Shape()

    # --- type, sub-shapes -------------------------------------------------------------------
    @property
    def ShapeType(self):
        return {TopAbs_COMPOUND: "Compound", TopAbs_COMPSOLID: "CompSolid", TopAbs_SOLID: "Solid",
                TopAbs_SHELL: "Shell", TopAbs_FACE: "Face", TopAbs_WIRE: "Wire", TopAbs_EDGE: "Edge",
                TopAbs_VERTEX: "Vertex"}.get(self.wrapped.ShapeType(), "Shape") if not self.isNull() else "Shape"

    def isNull(self):
        return self.wrapped.IsNull()

    @property
    def Solids(self):
        return _sub(self.wrapped, TopAbs_SOLID)

    @property
    def Shells(self):
        return _sub(self.wrapped, TopAbs_SHELL)

    @property
    def Faces(self):
        return _sub(self.wrapped, TopAbs_FACE)

    @property
    def Wires(self):
        return _sub(self.wrapped, TopAbs_WIRE)

    @property
    def Edges(self):
        return _sub(self.wrapped, TopAbs_EDGE)

    @property
    def Vertexes(self):
        return _sub(self.wrapped, TopAbs_VERTEX)

    def ancestorsOfType(self, sub, typ):
        """Unique ancestors of type `typ` (a class: Part.Face, ...) of sub-shape `sub` in this shape."""
        tcode = {Face: TopAbs_FACE, Edge: TopAbs_EDGE, Wire: TopAbs_WIRE, Solid: TopAbs_SOLID, Shell: TopAbs_SHELL}[typ]
        # The ancestor map of the whole shape is built once per (shape, sub-shape type, type) and reused: the checks
        # ask for the faces of every edge of a part in turn.
        cache = self.__dict__.setdefault("_anc", {})
        key = (sub.wrapped.ShapeType(), tcode)
        hit = cache.get(key)
        if hit is None or hit[0] is not self.wrapped:
            m = TopTools_IndexedDataMapOfShapeListOfShape()
            TopExp.MapShapesAndAncestors_s(self.wrapped, key[0], tcode, m)
            cache[key] = hit = (self.wrapped, m)
        m = hit[1]
        if not m.Contains(sub.wrapped):
            return []
        out = []
        for a in _items(m.FindFromKey(sub.wrapped)):
            if not any(a.IsSame(b.wrapped) for b in out):
                out.append(_wrap(a))
        return out

    def isSame(self, o):
        return self.wrapped.IsSame(o.wrapped)

    def isEqual(self, o):
        return self.wrapped.IsEqual(o.wrapped)

    # --- measures ---------------------------------------------------------------------------
    @property
    def Volume(self):
        return _props(self.wrapped, "volume").Mass()

    @property
    def Area(self):
        return _props(self.wrapped, "surface").Mass()

    @property
    def Length(self):
        return _props(self.wrapped, "linear").Mass()

    def _main_props(self):
        if _sub(self.wrapped, TopAbs_SOLID):
            return _props(self.wrapped, "volume")
        if _sub(self.wrapped, TopAbs_FACE):
            return _props(self.wrapped, "surface")
        return _props(self.wrapped, "linear")

    @property
    def CenterOfMass(self):
        if self.wrapped.ShapeType() == TopAbs_VERTEX:
            return Vector(BRep_Tool.Pnt_s(TopoDS.Vertex_s(self.wrapped)))
        return Vector(self._main_props().CentreOfMass())

    @property
    def MatrixOfInertia(self):
        g = self._main_props().MatrixOfInertia()
        m = Matrix()
        for i in range(3):
            for j in range(3):
                m.m[i][j] = g.Value(i + 1, j + 1)
        return m

    @property
    def BoundBox(self):
        b = Bnd_Box()  # (as FreeCAD: from a mesh the shape carries if it has one, else loose on spline faces)
        BRepBndLib.Add_s(self.wrapped, b, True)
        b.SetGap(0.0)
        return BoundBox._of(b)

    def optimalBoundingBox(self, useTriangulation=True, useShapeTolerance=False):
        b = Bnd_Box()
        BRepBndLib.AddOptimal_s(self.wrapped, b, useTriangulation, useShapeTolerance)
        return BoundBox._of(b)

    def isValid(self):
        return not self.isNull() and BRepCheck_Analyzer(self.wrapped).IsValid()

    # --- copies and transforms ----------------------------------------------------------------
    def copy(self):
        return _wrap(BRepBuilderAPI_Copy(self.wrapped, True, False).Shape())

    def _apply(self, trsf, copy=False):
        if copy or trsf.ScaleFactor() != 1.0:
            return BRepBuilderAPI_Transform(self.wrapped, trsf, True).Shape()
        return self.wrapped.Moved(TopLoc_Location(trsf))

    def translate(self, v):
        t = gp_Trsf()
        t.SetTranslation(_V(v).vec())
        self.wrapped = self._apply(t)
        return self

    def rotate(self, base, axis, degree):
        t = gp_Trsf()
        t.SetRotation(gp_Ax1(_V(base).pnt(), _V(axis).dir()), math.radians(degree))
        self.wrapped = self._apply(t)
        return self

    def scale(self, factor, base=Vector()):
        t = gp_Trsf()
        t.SetScale(_V(base).pnt(), factor)
        self.wrapped = self._apply(t)
        return self

    def mirror(self, base, normal):
        t = gp_Trsf()
        t.SetMirror(gp_Ax2(_V(base).pnt(), _V(normal).dir()))
        return _wrap(BRepBuilderAPI_Transform(self.wrapped, t, True).Shape())

    def transformShape(self, m, copy=False, checkScale=False):
        if not m.is_rigid():
            self.wrapped = BRepBuilderAPI_GTransform(self.wrapped, m.gtrsf(), True).Shape()
        else:
            self.wrapped = self._apply(m.trsf(), copy)
        return self

    def transformGeometry(self, m):
        if m.is_rigid():
            return _wrap(BRepBuilderAPI_Transform(self.wrapped, m.trsf(), True).Shape())
        return _wrap(BRepBuilderAPI_GTransform(self.wrapped, m.gtrsf(), True).Shape())

    # --- booleans and features ------------------------------------------------------------------
    def fuse(self, other, glue=False):
        return _boolean(BRepAlgoAPI_Fuse(), self.wrapped, _shapes(other), glue)

    def cut(self, other, glue=False):
        return _boolean(BRepAlgoAPI_Cut(), self.wrapped, _shapes(other), glue)

    def common(self, other, glue=False):
        return _boolean(BRepAlgoAPI_Common(), self.wrapped, _shapes(other), glue)

    def removeSplitter(self):
        u = ShapeUpgrade_UnifySameDomain(self.wrapped, True, True, False)
        u.Build()
        return _wrap(u.Shape())

    def extrude(self, v):
        return _wrap(BRepPrimAPI_MakePrism(self.wrapped, _V(v).vec()).Shape())

    def makeFillet(self, r, edges):
        mk = BRepFilletAPI_MakeFillet(self.wrapped)
        for e in edges:
            mk.Add(r, TopoDS.Edge_s(e.wrapped))
        mk.Build()
        if not mk.IsDone():
            raise RuntimeError("fillet failed")
        return _wrap(mk.Shape())

    def makeFilletVarying(self, edges, rad_at):
        """Fillet edges whose radius changes along them: each edge goes linearly from rad_at(its first point) to
        rad_at(its last point) (Vectors, in the fillet contour's direction). Not in FreeCAD's API."""
        mk = BRepFilletAPI_MakeFillet(self.wrapped)
        for e in edges:
            mk.Add(1.0, TopoDS.Edge_s(e.wrapped))
        for ic in range(1, mk.NbContours() + 1):
            for i in range(1, mk.NbEdges(ic) + 1):
                ed = mk.Edge(ic, i)
                p0, p1 = (BRep_Tool.Pnt_s(f(ed, True)) for f in (TopExp.FirstVertex_s, TopExp.LastVertex_s))
                mk.SetRadius(rad_at(Vector(p0.X(), p0.Y(), p0.Z())), rad_at(Vector(p1.X(), p1.Y(), p1.Z())), ic, i)
        mk.Build()
        if not mk.IsDone():
            raise RuntimeError("fillet failed")
        return _wrap(mk.Shape())

    # --- queries ----------------------------------------------------------------------------
    def isInside(self, p, tol, checkFace):
        # One loaded classifier per shape, reused while the shape is unchanged (loading it is most of the cost).
        hit = self.__dict__.get("_cls")
        if hit is None or hit[0] is not self.wrapped:
            self.__dict__["_cls"] = hit = (self.wrapped, BRepClass3d_SolidClassifier(self.wrapped))
        c = hit[1]
        c.Perform(_V(p).pnt(), tol)
        st = c.State()
        return st == TopAbs_IN or (checkFace and st == TopAbs_ON)

    def distToShape(self, other):
        d = BRepExtrema_DistShapeShape()
        d.LoadS1(self.wrapped)
        d.LoadS2(other.wrapped)
        d.SetMultiThread(True)
        d.Perform()
        if not d.IsDone() or d.NbSolution() == 0:
            raise RuntimeError("distToShape failed")
        pairs = [(Vector(d.PointOnShape1(i)), Vector(d.PointOnShape2(i))) for i in range(1, d.NbSolution() + 1)]
        return d.Value(), pairs, []

    def tessellate(self, tol, *_):
        """(points, triangles) like FreeCAD: mesh with linear deflection tol and angular deflection 0.1 rad (FreeCAD's
        tessellate, matched on test parts), outward winding, shared points."""
        BRepMesh_IncrementalMesh(self.wrapped, tol, False, 0.1, True)
        return _triangles(self.wrapped)

    # pickling (mico_robot.build's on-disk cache): the shape as BREP text, which keeps every double exactly (binary
    # BREP through a Python stream does not read back the STEP-made servo models)
    def __getstate__(self):
        state = {k: v for k, v in self.__dict__.items() if k not in ("_anc", "_cls")}  # (memos: ancestor maps, classifier)
        state["wrapped"] = topods_to_brep(self.wrapped)
        return state

    def __setstate__(self, state):
        state = dict(state)
        self.wrapped = topods_from_brep(state.pop("wrapped"))
        self.__dict__.update(state)

    def exportBrepToString(self):
        buf = io.BytesIO()
        BRepTools.Write_s(self.wrapped, buf)
        return buf.getvalue().decode("latin-1")

    def exportBrep(self, path):
        BRepTools.Write_s(self.wrapped, path)

    def read(self, path):
        """Read a STEP file (all its roots, as one compound) into this shape."""
        r = STEPControl_Reader()
        if r.ReadFile(str(path)) != IFSelect_RetDone:
            raise IOError("cannot read %s" % path)
        r.TransferRoots()
        self.wrapped = r.OneShape()
        return self

    def __repr__(self):
        return "<%s object>" % self.ShapeType


class Solid(Shape):
    pass


class CompSolid(Shape):
    pass


class Compound(Shape):
    pass


class Shell(Shape):
    pass


class Vertex(Shape):
    def __init__(self, p=None):
        if isinstance(p, TopoDS_Shape):
            super().__init__(p)
        else:
            super().__init__(BRepBuilderAPI_MakeVertex(_V(p if p is not None else Vector()).pnt()).Vertex())

    @property
    def Point(self):
        return Vector(BRep_Tool.Pnt_s(TopoDS.Vertex_s(self.wrapped)))

    X = property(lambda s: s.Point.x)
    Y = property(lambda s: s.Point.y)
    Z = property(lambda s: s.Point.z)


class Edge(Shape):
    def _curve(self):
        return BRepAdaptor_Curve(TopoDS.Edge_s(self.wrapped))

    @property
    def Length(self):  # (FreeCAD measures an edge along its curve, not with GProp)
        from OCP.Precision import Precision
        return GCPnts_AbscissaPoint.Length_s(self._curve(), Precision.Confusion_s())

    @property
    def Degenerated(self):
        return BRep_Tool.Degenerated_s(TopoDS.Edge_s(self.wrapped))

    @property
    def Curve(self):
        c = self._curve()
        if c.GetType() == GeomAbs_Line:
            ln = c.Line()
            return Line(Vector(ln.Location()), Vector(ln.Direction()))
        return OtherCurve()

    @property
    def ParameterRange(self):
        c = self._curve()
        return c.FirstParameter(), c.LastParameter()

    @property
    def FirstParameter(self):
        return self._curve().FirstParameter()

    @property
    def LastParameter(self):
        return self._curve().LastParameter()

    def valueAt(self, t):
        return Vector(self._curve().Value(t))

    def tangentAt(self, t):
        p, v = gp_Pnt(), gp_Vec()
        self._curve().D1(t, p, v)
        return Vector(v).normalize()

    def discretize(self, Number):
        return _discretize(self._curve(), Number)


class Wire(Shape):
    def __init__(self, edges=None):
        if isinstance(edges, TopoDS_Shape):
            super().__init__(edges)
            return
        if edges is None:
            super().__init__()
            return
        if isinstance(edges, Shape):
            edges = [edges]
        mk = BRepBuilderAPI_MakeWire()
        for e in edges:
            for ed in (e.Edges if not isinstance(e, Edge) else [e]):
                mk.Add(TopoDS.Edge_s(ed.wrapped))
        mk.Build()
        if not mk.IsDone():
            raise RuntimeError("cannot make a wire from these edges")
        super().__init__(mk.Wire())

    def discretize(self, Number):
        return _discretize(BRepAdaptor_CompCurve(TopoDS.Wire_s(self.wrapped)), Number)

    def makePipeShell(self, profiles, makeSolid=False, isFrenet=False):
        mk = BRepOffsetAPI_MakePipeShell(TopoDS.Wire_s(self.wrapped))
        mk.SetMode(isFrenet)
        for p in profiles:
            mk.Add(p.wrapped, False, False)
        mk.Build()
        if not mk.IsDone():
            raise RuntimeError("pipe shell failed")
        if makeSolid:
            mk.MakeSolid()
        return _wrap(mk.Shape())


class Face(Shape):
    def __init__(self, w=None):
        if isinstance(w, TopoDS_Shape):
            super().__init__(w)
            return
        if w is None:
            super().__init__()
            return
        if not isinstance(w, Wire):
            w = Wire(w)
        mk = BRepBuilderAPI_MakeFace(TopoDS.Wire_s(w.wrapped), True)
        if not mk.IsDone():
            raise RuntimeError("cannot make a face from this wire")
        super().__init__(mk.Face())

    def _face(self):
        return TopoDS.Face_s(self.wrapped)

    @property
    def Surface(self):
        a = BRepAdaptor_Surface(self._face())
        h = BRep_Tool.Surface_s(self._face())
        t = a.GetType()
        if t == GeomAbs_Plane:
            return Plane(h, a.Plane())
        if t == GeomAbs_Cylinder:
            return Cylinder(h, a.Cylinder())
        return Surface(h)

    @property
    def ParameterRange(self):
        return BRepTools.UVBounds_s(self._face())

    @property
    def OuterWire(self):
        return Wire(BRepTools.OuterWire_s(self._face()))

    def normalAt(self, u, v):
        p, n = gp_Pnt(), gp_Vec()
        BRepGProp_Face(self._face()).Normal(u, v, p, n)
        return Vector(n).normalize()

    def valueAt(self, u, v):
        return Vector(BRepAdaptor_Surface(self._face()).Value(u, v))

    def isInsideUV(self, u, v, tol=1e-7):
        """Whether the surface point at (u, v) lies inside this face's trimmed region (on its boundary counts out)."""
        return BRepClass_FaceClassifier(self._face(), gp_Pnt2d(u, v), tol).State() == TopAbs_IN


for _t, _c in ((TopAbs_COMPOUND, Compound), (TopAbs_COMPSOLID, CompSolid), (TopAbs_SOLID, Solid),
               (TopAbs_SHELL, Shell), (TopAbs_FACE, Face), (TopAbs_WIRE, Wire), (TopAbs_EDGE, Edge),
               (TopAbs_VERTEX, Vertex)):
    _TYPES[_t] = _c


def _discretize(curve, n):
    a = GCPnts_UniformAbscissa(curve, int(n))
    if not a.IsDone():
        raise RuntimeError("discretize failed")
    return [Vector(curve.Value(a.Parameter(i))) for i in range(1, a.NbPoints() + 1)]


def _triangles(shape):
    """(points, triangles) of a meshed shape like FreeCAD's tessellate: faces in order, a reversed face's triangles
    with their first two corners swapped (outward winding), points numbered as they first appear and shared."""
    pts, tris, index = [], [], {}
    for f in _sub(shape, TopAbs_FACE):
        face = TopoDS.Face_s(f.wrapped)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        nodes = [tri.Node(i).Transformed(tr) for i in range(1, tri.NbNodes() + 1)]
        rev = face.Orientation() == TopAbs_REVERSED
        for i in range(1, tri.NbTriangles() + 1):
            n = list(tri.Triangle(i).Get())
            if rev:
                n[0], n[1] = n[1], n[0]
            ids = []
            for k in n:
                p = nodes[k - 1]
                key = (round(p.X(), 9), round(p.Y(), 9), round(p.Z(), 9))
                idx = index.get(key)
                if idx is None:
                    idx = index[key] = len(pts)
                    pts.append(Vector(p.X(), p.Y(), p.Z()))
                ids.append(idx)
            tris.append(tuple(ids))
    return pts, tris


# ---------------------------------------------------------------------------------------------
# Curves that are built, then turned into shapes
# ---------------------------------------------------------------------------------------------


class LineSegment:
    def __init__(self, a, b):
        self._c = GC_MakeSegment(_V(a).pnt(), _V(b).pnt()).Value()

    def toShape(self):
        return Edge(BRepBuilderAPI_MakeEdge(self._c).Edge())


class Arc:
    def __init__(self, a, b, c):
        self._c = GC_MakeArcOfCircle(_V(a).pnt(), _V(b).pnt(), _V(c).pnt()).Value()

    def toShape(self):
        return Edge(BRepBuilderAPI_MakeEdge(self._c).Edge())


class BSplineCurve:
    def __init__(self):
        self._c = None

    def interpolate(self, Points, PeriodicFlag=False, Tolerance=1e-6, InitialTangent=None, FinalTangent=None):
        pts = [_V(p) for p in Points]
        arr = TColgp_HArray1OfPnt(1, len(pts))
        for i, p in enumerate(pts):
            arr.SetValue(i + 1, p.pnt())
        it = GeomAPI_Interpolate(arr, PeriodicFlag, Tolerance)
        if InitialTangent is not None and FinalTangent is not None:
            it.Load(_V(InitialTangent).vec(), _V(FinalTangent).vec(), True)
        it.Perform()
        if not it.IsDone():
            raise RuntimeError("interpolation failed")
        self._c = it.Curve()

    @property
    def FirstParameter(self):
        return self._c.FirstParameter()

    @property
    def LastParameter(self):
        return self._c.LastParameter()

    def value(self, u):
        return Vector(self._c.Value(u))

    def tangent(self, u):
        p, v = gp_Pnt(), gp_Vec()
        self._c.D1(u, p, v)
        return (Vector(v).normalize(),)

    def curvature(self, u):
        return GeomLProp_CLProps(self._c, u, 2, 1e-9).Curvature()

    def length(self, u0=None, u1=None):
        from OCP.GeomAdaptor import GeomAdaptor_Curve
        a = self._c.FirstParameter() if u0 is None else u0
        b = self._c.LastParameter() if u1 is None else u1
        return GCPnts_AbscissaPoint.Length_s(GeomAdaptor_Curve(self._c), a, b)

    def parameterAtDistance(self, d, u0=None):
        from OCP.GeomAdaptor import GeomAdaptor_Curve
        c = GeomAdaptor_Curve(self._c)
        return GCPnts_AbscissaPoint(c, d, self._c.FirstParameter() if u0 is None else u0).Parameter()

    def toShape(self):
        return Edge(BRepBuilderAPI_MakeEdge(self._c).Edge())


# ---------------------------------------------------------------------------------------------
# Part module: constructors
# ---------------------------------------------------------------------------------------------


def makeBox(l, w, h, p=None, d=None):
    p = _V(p) if p is not None else Vector()
    return Solid(BRepPrimAPI_MakeBox(gp_Ax2(p.pnt(), gp_Dir(0, 0, 1)), l, w, h).Shape())


def makeCylinder(r, h, p=None, d=None, angle=360):
    ax = gp_Ax2(_V(p if p is not None else Vector()).pnt(), _V(d if d is not None else Vector(0, 0, 1)).dir())
    return Solid(BRepPrimAPI_MakeCylinder(ax, r, h, math.radians(angle)).Shape())


def makeCone(r1, r2, h, p=None, d=None, angle=360):
    ax = gp_Ax2(_V(p if p is not None else Vector()).pnt(), _V(d if d is not None else Vector(0, 0, 1)).dir())
    return Solid(BRepPrimAPI_MakeCone(ax, r1, r2, h, math.radians(angle)).Shape())


def makeSphere(r, p=None, d=None, a1=-90, a2=90, a3=360):
    ax = gp_Ax2(_V(p if p is not None else Vector()).pnt(), _V(d if d is not None else Vector(0, 0, 1)).dir())
    return Solid(BRepPrimAPI_MakeSphere(ax, r, math.radians(a1), math.radians(a2), math.radians(a3)).Shape())


def makeCircle(r, c=None, n=None, a1=0, a2=360):
    from OCP.gp import gp_Circ
    # (as FreeCAD: the XY circle turned onto the axis, which sets its X axis, hence where it starts)
    circ = gp_Circ()
    circ.SetAxis(gp_Ax1(_V(c if c is not None else Vector()).pnt(), _V(n if n is not None else Vector(0, 0, 1)).dir()))
    circ.SetRadius(r)
    if a1 == 0 and a2 == 360:
        return Edge(BRepBuilderAPI_MakeEdge(circ).Edge())
    return Edge(BRepBuilderAPI_MakeEdge(circ, math.radians(a1), math.radians(a2)).Edge())


def makePolygon(pts, closed=False):
    mk = BRepBuilderAPI_MakePolygon()
    for p in pts:
        mk.Add(_V(p).pnt())
    if closed:
        mk.Close()
    mk.Build()
    return Wire(mk.Wire())


def makeCompound(shapes):
    c = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s.wrapped)
    return Compound(c)


def makeLoft(sections, solid=False, ruled=False, closed=False, maxDegree=5):
    mk = BRepOffsetAPI_ThruSections(solid, ruled)
    mk.CheckCompatibility(True)  # (as FreeCAD: match the profiles' edge count, orientation and origin)
    mk.SetMaxDegree(maxDegree)
    for s in sections:
        if isinstance(s, Vertex):
            mk.AddVertex(TopoDS.Vertex_s(s.wrapped))
        else:
            w = s if isinstance(s, Wire) else Wire(s.Edges)
            mk.AddWire(TopoDS.Wire_s(w.wrapped))
    mk.Build()
    if not mk.IsDone():
        raise RuntimeError("loft failed")
    return _wrap(mk.Shape())


def sortEdges(edges, tol=1e-7):
    """Order edges end to end (FreeCAD's Part.__sortEdges__)."""
    rest = list(edges)
    if not rest:
        return []
    out = [rest.pop(0)]

    def ends(e):
        v = e.Vertexes
        return v[0].Point, v[-1].Point

    first, last = ends(out[0])
    while rest:
        for i, e in enumerate(rest):
            a, b = ends(e)
            if (a - last).Length < tol or (b - last).Length < tol:
                out.append(rest.pop(i))
                last = b if (a - last).Length < tol else a
                break
            if (a - first).Length < tol or (b - first).Length < tol:
                out.insert(0, rest.pop(i))
                first = b if (b - first).Length >= tol and (a - first).Length < tol else a
                break
        else:
            break  # disconnected: FreeCAD stops at the first chain too
    return out + rest


class _PartModule:
    """`Part` as the design code uses it: classes and constructors under one name."""

    Shape, Solid, Compound, CompSolid, Shell, Face, Wire, Edge, Vertex = (
        Shape, Solid, Compound, CompSolid, Shell, Face, Wire, Edge, Vertex)
    Line, Plane, Cylinder, LineSegment, Arc, BSplineCurve = Line, Plane, Cylinder, LineSegment, Arc, BSplineCurve
    makeBox = staticmethod(makeBox)
    makeCylinder = staticmethod(makeCylinder)
    makeCone = staticmethod(makeCone)
    makeSphere = staticmethod(makeSphere)
    makeCircle = staticmethod(makeCircle)
    makePolygon = staticmethod(makePolygon)
    makeCompound = staticmethod(makeCompound)
    makeLoft = staticmethod(makeLoft)
    __sortEdges__ = staticmethod(sortEdges)


Part = _PartModule()


# ---------------------------------------------------------------------------------------------
# MeshPart
# ---------------------------------------------------------------------------------------------


class _Facet:
    __slots__ = ("Points",)

    def __init__(self, pts):
        self.Points = pts


class Mesh:
    def __init__(self, pts, tris):
        self._pts, self._tris = pts, tris

    @property
    def Topology(self):
        return self._pts, self._tris

    @property
    def Facets(self):
        P = [(p.x, p.y, p.z) for p in self._pts]
        return [_Facet((P[a], P[b], P[c])) for a, b, c in self._tris]

    @property
    def CountFacets(self):
        return len(self._tris)


class _MeshPartModule:
    @staticmethod
    def meshFromShape(Shape, LinearDeflection=0.1, AngularDeflection=0.5, Relative=False, **_):
        BRepMesh_IncrementalMesh(Shape.wrapped, LinearDeflection, Relative, AngularDeflection, True)
        return Mesh(*_triangles(Shape.wrapped))


MeshPart = _MeshPartModule()
