"""What a design hands to the checks: a neutral description, the same for every robot.

Each design folder has a `checks_config.py` with one function, `inputs()`, that builds a
DesignInputs from that design's own CAD code. The checks never import a design directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .printer import P1S, PrinterProfile


@dataclass
class Part:
    name: str
    solid: object                       # build123d shape, in its link's frame, mm
    color: tuple = (0.7, 0.7, 0.7, 1.0)
    printable: bool = False
    group: str = ""                     # parts printed as one piece (in several colours) share a group
    mass_g: float = 0.0
    bom: str = ""                       # bought parts: the BOM line whose model this is (check 10)
    kind: str = ""                      # optional: printed | bought | fastener | cable | graphic (check 11 skips
    #                                     fasteners, which hold others, and graphics, which are pictures on a screen)
    multi: bool = False                 # a bought part modelled as several solids (a maker's STEP): check 3's
    #                                     one-solid rule is for printed parts only, and this says so explicitly


@dataclass
class Bore:
    """A hole or opening cut on purpose that holds no fastener (check 7): the part it was cut in, the tool solid that
    cut it (in the part's link frame, mm) and why. A hole of any shape lying inside the tool is explained."""
    part: str                           # "link/part"
    tool: object                        # build123d shape
    reason: str


@dataclass
class Cable:
    """One piece of a cable harness, in its link's frame (check 12; the clash and motion checks see cables as parts).

    kind "run" is a length of cable along `points` (its centreline, mm; dense enough that three neighbours lie on the
    bend they describe: a polyline's own corners are bends of radius zero); "splice" is a joint in the harness;
    "plug" is a connector, plugged into the parts named in `plugs`. A run marked `flex` crosses a joint and bends
    with it. `bend_r` and `length` may be given instead of `points` when the CAD measured them itself."""
    name: str
    harness: str
    link: str
    diameter: float                     # outer diameter of the bundle, mm
    points: list | None = None          # centreline, link frame, mm
    flex: bool = False
    kind: str = "run"                   # run | splice | plug
    plugs: tuple = ()                   # plug: the part keys ("link/part") it is plugged into
    bend_r: float | None = None         # smallest centreline bend radius as the CAD built it, mm
    length: float | None = None         # mm
    passes: tuple | None = None         # plug: the smallest opening it goes through (w, h mm, its face as it leads);
    #                                     else check 12 takes its part's two smallest extents (from the part named as
    #                                     the plug, if there is one)


@dataclass
class Link:
    name: str
    parent: str | None
    joint: str | None
    origin: tuple                       # joint origin in the parent's frame, mm
    axis: tuple
    limit: tuple                        # mechanical range, rad
    parts: list[Part]


@dataclass
class DesignInputs:
    name: str
    title: str
    links: dict[str, Link]
    order: list[str]                    # root first
    props: dict                         # link -> (mass kg, centre of mass m, inertia kg m2) in the link frame
    home: dict                          # standing pose, joint -> rad
    transforms: Callable[[dict], dict]  # pose -> link -> 4x4 world transform, mm
    declared: dict                      # joint -> (lo, hi) range the robot is allowed to use (what the MJCF says)
    mjcf: Path
    out_dir: Path
    spec_items: list = field(default_factory=list)
    distances: dict = field(default_factory=dict)
    symmetric: dict = field(default_factory=dict)       # part key -> (point, normal)
    collision_parts: dict = field(default_factory=dict) # MJCF geom name -> (link, CAD mesh of the part it stands for)
    feet: dict = field(default_factory=dict)            # foot name -> (link, contact point in the link frame, mm)
    gait_groups: list = field(default_factory=list)     # lists of feet that carry the robot together while walking
    fasteners: list = field(default_factory=list)
    hole_reasons: dict = field(default_factory=dict)
    sharp_ok: dict = field(default_factory=dict)        # part key -> [(point, radius, reason, approved_by)]
    # the edge check's rule (checks/edges.py): "reference", the user's of 2026-10-18 (what well-built reference
    # robots' printed parts pass, Microduck's among them), or "strict" (every edge outside the three categories of
    # 2026-10-15 gets a radius)
    edge_rule: str = "reference"
    print_up: dict = field(default_factory=dict)
    overlap_ok: set = field(default_factory=set)
    mirrored_prefix: str | None = None  # links whose name starts with this mirror others: per-part checks skip them
    model_sources: dict = field(default_factory=dict)  # BOM line -> where its model comes from (checks/sources.py)
    root: Path | None = None            # what a model source's `file` is relative to
    models_loaded: set | None = None    # the vendor files the CAD imported (relative to root)
    printer: PrinterProfile = P1S       # what the printed parts are held to (checks/printer.py; override per design)
    fits: list = field(default_factory=list)            # checks.fits.Fit: printed seats and bosses on bought parts
    bonds: list = field(default_factory=list)           # (part a, part b, how): joined without a screw (check 11)
    bores: list = field(default_factory=list)           # Bore: holes and openings cut on purpose (check 7)
    cables: list | None = None                          # Cable: the cable model (check 12); None: the design has none
    sockets: dict = field(default_factory=dict)         # part key -> what must be plugged into it (check 12)
    cable_entries: dict = field(default_factory=dict)   # part key -> how a cable goes into its closed opening that
    #                                                     its plug cannot pass (check 12 then reports it, not fails)
    twins: list = field(default_factory=list)           # check 3: (" L", " R")-style name pairs mirrored about a plane
    twin_plane: tuple | None = None                     # (point, normal) of the mirror plane, world frame at home
    twin_ok: dict = field(default_factory=dict)         # part key -> why it is not mirror-symmetric (check 3)
    print_files: dict = field(default_factory=dict)     # part key -> (STL path, side up): the files the slicer gets
    #                                                     (check 13, checks/printfiles.py); none: not checked
