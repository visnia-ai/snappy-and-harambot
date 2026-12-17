"""Bought parts drawn here from their makers' published dimensions, written as STEP files the designs load.

These stand in for models that exist on GrabCAD but cannot be redistributed (GrabCAD's terms allow personal,
non-commercial use only). Nothing here is traced from those files: each part is built from the maker's drawing or
listing, and every size the maker does not publish is marked "estimate" beside it. Each model is written in the frame
its design already used, so the designs' placements do not change.

    .venv/bin/python -m tools.drawn_parts          # writes every file in FILES (a few seconds)

Sources:
- Raspberry Pi 3 Model A+: Raspberry Pi's mechanical drawing RP-008330 (2019-01-23): board 65 x 56, corner radius 3,
  four 2.75 mm holes 3.5 mm in from the corners; connector centres and heights as listed in pi_3a_plus().
- Raspberry Pi Zero 2 W: Raspberry Pi's mechanical drawing RP-008358-DS-1: board 65 x 30, corner radius 3, four
  2.75 mm holes on a 58 x 23 grid; mini HDMI centred 12.4 mm, micro USB 41.4 and 54.0 mm from the left edge; 2x20
  header on the upper hole line.
- XT30U: Amass's drawing gives the mated pair 20.1 +- 0.5 mm long and 10.2 +- 0.3 mm wide, contacts 2 mm. The split
  between the two halves, the housing's thickness and the solder cups are estimates.
- Hobbywing UBEC 3A: Hobbywing's page gives 43 x 17 x 7 mm and 11 g. The designs keep a 43 x 24 x 8 mm envelope for
  it (the unit in its heat-shrink with its wires folded beside it: estimate), which is what is drawn.
- Molicel P28A: Molicel's datasheet, 18.6 mm diameter and 65.2 mm height, both maxima.
- INMP441 breakout, HW-391 BMS, IP2326 "LX-LISC" charger: no maker's drawing; board sizes from the sellers' listings
  (parts/PARTS.md), the parts on them at their packages' catalogue sizes, placed by estimate.
"""

from pathlib import Path

from build123d import Axis, Box, Compound, Cone, Cylinder, Plane, Pos, Rot, Sphere, chamfer, export_step, fillet

ROOT = Path(__file__).resolve().parents[1]


def blk(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def cyl(x, y, z0, z1, d):
    return Pos(x, y, (z0 + z1) / 2) * Cylinder(d / 2, z1 - z0)


def board(length, width, t, holes=(), hole_d=2.75, corner=3.0):
    """A PCB with its top face at z = t: x 0..length, y 0..width."""
    b = blk(0, length, 0, width, 0, t)
    if corner:
        b = fillet(b.edges().filter_by(Axis.Z), corner)
    for x, y in holes:
        b -= cyl(x, y, -1, t + 1, hole_d)
    return b


def header_2x20(cx, cy, t, pins=True):
    """A 2x20 2.54 mm pin header: its 2.5 mm plastic base and, in one solid with it, the pins to 8.5 mm over the board
    (the height Raspberry Pi's drawings give)."""
    h = blk(cx - 25.4, cx + 25.4, cy - 2.54, cy + 2.54, t, t + 2.5)
    if pins:
        for i in range(20):
            for j in (-1, 1):
                x, y = cx + (i - 9.5) * 2.54, cy + j * 1.27
                h += blk(x - 0.32, x + 0.32, y - 0.32, y + 0.32, t + 2.4, t + 8.5)
    return h


def pi_3a_plus(t=1.4):
    """Raspberry Pi 3 Model A+ from RP-008330. Frame: board x 0..65, y 0..56, z 0..t, parts on +z, the header along
    +y and the USB-A socket at +x. From the drawing: the board, its holes, and each connector's centre and height over
    the board (HDMI x 32, 6.5; micro USB x 10.6; CSI x 45, 5.5; audio jack x 53.5, 6.0, its barrel 3.4 past the edge;
    DSI y 28, 5.5; USB-A y 31.5, 7.0, 2.6 past the edge; header centred 32.5, 52.5, pins 8.5). Estimates: t, every
    connector's footprint, the micro USB's 3.0 and the processor's 1.2 height, the radio module's can, the microSD
    socket under the left edge."""
    holes = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]
    csi = blk(43.2, 46.8, 0.5, 22.5, t, t + 5.5) - blk(44.55, 45.15, 3.4, 19.8, t + 2.4, t + 6)   # its ribbon slot
    return Compound(children=[
        board(65, 56, t, holes),
        header_2x20(32.5, 52.5, t),
        blk(24.5, 39.5, -1.5, 10.4, t, t + 6.5),                 # HDMI
        blk(6.6, 14.6, -1.2, 4.6, t, t + 3.0),                   # micro USB (power)
        csi,
        blk(50.0, 57.0, 0.0, 12.5, t, t + 6.0),                  # audio jack's body
        Pos(53.5, -1.7, t + 3.0) * Rot(90, 0, 0) * Cylinder(3.0, 3.4),   # and its barrel, 3.4 past the edge
        blk(1.7, 5.3, 17.0, 39.0, t, t + 5.5),                   # DSI
        blk(53.6, 67.6, 24.9, 38.1, t, t + 7.0),                 # USB-A
        blk(19.5, 33.5, 24.5, 38.5, t, t + 1.2),                 # processor
        blk(6.5, 17.0, 36.0, 49.0, t, t + 2.3),                  # radio module's can
        blk(0.5, 13.0, 22.0, 34.0, -1.5, 0.0),                   # microSD socket, under the board
    ])


def pi_zero_2w(t=1.4):
    """Raspberry Pi Zero 2 WH from RP-008358-DS-1. Frame: board x 0..65, y 0..30, z 0..t, parts on +z, the sockets
    along y = 0 and the header along +y. From the drawing: the board, its holes, the sockets' centres (mini HDMI 12.4,
    micro USB 41.4 and 54.0) and the header's line. Estimates: t, every footprint and height, the processor, the
    radio's can, the microSD and camera sockets."""
    holes = [(3.5, 3.5), (61.5, 3.5), (3.5, 26.5), (61.5, 26.5)]
    return Compound(children=[
        board(65, 30, t, holes),
        header_2x20(32.5, 26.5, t),
        blk(6.8, 18.0, -0.5, 7.0, t, t + 3.2),                   # mini HDMI
        blk(37.65, 45.15, -1.0, 4.6, t, t + 2.6),                # micro USB (data)
        blk(50.25, 57.75, -1.0, 4.6, t, t + 2.6),                # micro USB (power)
        blk(60.5, 65.8, 6.5, 23.5, t, t + 1.2),                  # camera socket, 0.8 past the right edge
        blk(20.5, 32.5, 8.0, 20.0, t, t + 1.2),                  # processor
        blk(37.2, 49.8, 7.2, 19.8, t, t + 1.6),                  # radio's can
        blk(1.3, 12.7, 7.0, 19.0, t, t + 1.4),                   # microSD socket
    ])


def xt30u(female=False):
    """One half of Amass's XT30U pair, mating end toward +z. Male: housing 10.2 (x) by 5.4, z -3.85..6.8, a shroud
    round its two 2 mm pins, which run on to solder cups ending at z -6.25. Female: housing 10.2 (y) by 5.6,
    z -3.5..6.0, its nose entering the male's shroud, solder cups to z -5.85. As Snappy's CAD mates them (the nose
    4.8 mm in) the pair is 20.1 mm long, Amass's figure (20.1 +- 0.5); everything else is an estimate."""
    if not female:
        body = blk(-5.1, 5.1, -2.7, 2.7, -3.85, 6.8)
        body = chamfer(body.edges().filter_by(Axis.Z).group_by(Axis.X)[-1], 1.2)   # the keyed end
        body -= blk(-4.4, 4.4, -2.0, 2.0, 1.8, 7.0)                                # the shroud's mouth, 5 mm deep
        pins = []
        for x in (-2.5, 2.5):
            body -= cyl(x, 0, -4.0, 2.0, 2.0)
            pins.append(cyl(x, 0, -3.85, 6.15, 2.0) + cyl(x, 0, -6.25, -3.85, 2.5))
        return Compound(children=[body, *pins])
    body = blk(-5.1, 5.1, -2.8, 2.8, -3.5, 1.0) + blk(-4.3, 4.3, -1.9, 1.9, 1.0, 6.0)   # body and nose
    for x in (-2.5, 2.5):
        body -= cyl(x, 0, 1.0, 6.5, 2.2)                                                # the sockets for the pins
    cups = [cyl(x, 0, -5.85, -3.5, 2.3) for x in (-2.5, 2.5)]
    return Rot(0, 0, 90) * Compound(children=[body, *cups])


def ubec_3a():
    """Hobbywing UBEC 3A as the designs fit it: a 24 x 43 x 8 mm envelope lying on z = 0, x -12..12, y -22..21, its
    long edges rounded (the heat-shrink). Its wires are flexible and not drawn."""
    return fillet(blk(-12, 12, -22, 21, 0, 8).edges().filter_by(Axis.Y), 1.5)


def cell_18650():
    """Molicel P28A at its datasheet maxima: 18.6 mm diameter, 65.2 mm long with its button, standing on z = 0."""
    can = fillet(cyl(0, 0, 0, 64.2, 18.6).edges(), 0.8)
    return Compound(children=[can, cyl(0, 0, 64.2, 65.2, 8.0)])


def inmp441():
    """The common INMP441 breakout: a 13.8 x 11.3 x 1.2 mm board centred on the origin, top face z = 0, the
    microphone's 4.72 x 3.76 x 1.0 can on it (InvenSense's package) and two 3-pin 2.54 mm headers below. The board's
    size is the seller's; the headers' place and the 1.2 mm thickness are estimates."""
    b = blk(-6.9, 6.9, -5.65, 5.65, -1.2, 0.0)
    rows = [blk(-3.81, 3.81, y - 1.27, y + 1.27, -3.7, -1.2) for y in (-4.2, 4.2)]
    pins = [blk(x - 0.32, x + 0.32, y - 0.32, y + 0.32, -9.7, -3.7)
            for y in (-4.2, 4.2) for x in (-2.54, 0.0, 2.54)]
    return Compound(children=[b, blk(-2.36, 2.36, -1.88, 1.88, 0.0, 1.0), *rows, *pins])


def bms_hw391():
    """HW-391 2S 20 A BMS: board x 0..48, y 0..20, z -1..0 (the seller's 48 x 20 x 3.3 overall). On it, by estimate:
    four DPAK MOSFETs (6.6 x 6.1 x 2.3, the package's size), the protection IC and the sense resistor."""
    parts = [blk(x, x + 6.6, y, y + 6.1, 0.0, 2.3) for x in (20.0, 29.0) for y in (2.5, 11.4)]
    return Compound(children=[board(48, 20, 1.0, corner=0).moved(Pos(0, 0, -1)), *parts,
                              blk(8.0, 11.0, 8.5, 11.5, 0.0, 1.2), blk(39.5, 45.9, 8.4, 11.6, 0.0, 0.7)])


def charger_ip2326():
    """IP2326 "LX-LISC" 2-3S USB-C balance charger: board 18 x 30.9 (the seller's drawing: 31 x 18), x -9..9,
    y -15.45..15.45, z -1.2..0, its USB-C socket on the -y edge and 1.1 mm past it. By estimate: the socket's
    8.94 x 7.35 x 3.26 body (the common 16-pin part), the inductor and the charger IC."""
    return Compound(children=[blk(-9, 9, -15.45, 15.45, -1.2, 0.0),
                              blk(-4.47, 4.47, -16.55, -9.2, 0.0, 3.26),
                              blk(-3.0, 3.0, 1.0, 7.0, 0.0, 3.3), blk(-2.0, 2.0, -6.0, -2.0, 0.0, 0.9)])


# ---------------------------------------------------------------------------------------------------------------------
# Parts whose makers publish a STEP file without a licence to pass it on (2026-12-16). Each is drawn here again from
# plain shapes, in the frame of the maker's file, so the designs' placements do not change. Sizes are the makers'
# published ones where they publish them; the rest (marked in each docstring) were measured on the maker's model
# before it was removed from the repository: envelope, hole and pin positions, the main steps. Small detail is left
# out or simplified; nothing is converted or copied from the makers' files.

def cyl_y(x, z, y0, y1, d):
    return Pos(x, (y0 + y1) / 2, z) * Rot(90, 0, 0) * Cylinder(d / 2, y1 - y0)


def cyl_x(y, z, x0, x1, d):
    return Pos((x0 + x1) / 2, y, z) * Rot(0, 90, 0) * Cylinder(d / 2, x1 - x0)


def ring(r0, r1, z0, z1, x=0.0, y=0.0):
    return cyl(x, y, z0, z1, 2 * r1) - cyl(x, y, z0 - 1, z1 + 1, 2 * r0)


def rbox(x0, x1, y0, y1, z0, z1, r):
    """A box with its four upright edges rounded."""
    return fillet(blk(x0, x1, y0, y1, z0, z1).edges().filter_by(Axis.Z), r)


def y_up(*parts):
    """Parts drawn standing on z, turned to stand on y (the frame 3M's, PUI's and Nichicon's files use)."""
    return [Rot(-90, 0, 0) * p for p in parts]


def bumpon_sj5302():
    """3M Bumpon SJ5302: 7.9 mm across, 2.2 mm high (3M's catalogue). Base on y = 0, dome toward +y. Measured: a
    0.51 mm rim, then a dome of 4.73 mm radius."""
    dome = (Pos(0, 0, 2.16 - 4.73) * Sphere(4.73)) & blk(-5, 5, -5, 5, 0.51, 3)
    return y_up(cyl(0, 0, 0, 0.51, 7.94) + dome)[0]


def bumpon_sj5303():
    """3M Bumpon SJ5303: 11.2 mm across, 5.1 mm high (3M's catalogue). Base on y = 0, dome toward +y. Measured: a
    0.51 mm rim, a cone from 10.4 to 8.9 mm across up to 3.3 mm, a cap of 6.45 mm radius over it."""
    cone = Pos(0, 0, 0.51 + 2.79 / 2) * Cone(5.2, 4.45, 2.79)
    cap = (Pos(0, 0, 5.08 - 6.45) * Sphere(6.45)) & blk(-6, 6, -6, 6, 3.3, 6)
    return y_up(cyl(0, 0, 0, 0.51, 11.176) + cone + cap)[0]


def ruthex_m2x4():
    """Ruthex RX-M2x4 heat-set insert: M2, 4.0 mm long, 3.6 mm across (Ruthex's listing). Top face z = 0, body down to
    z = -4. Measured: the lead-in (3.2 across), the two grooves (2.9 and 3.03) and the two knurled bands (3.5 and
    3.6). The knurls are 20 straight slots a band (estimate, sized to the maker's volume); the thread is a plain bore
    at the thread's mean diameter."""
    b = (cyl(0, 0, -4.0, -3.4, 3.2) + cyl(0, 0, -3.4, -2.75, 2.9) + cyl(0, 0, -2.75, -1.6, 3.5)
         + cyl(0, 0, -1.6, -1.0, 3.03) + cyl(0, 0, -1.0, 0.0, 3.6))
    for k in range(20):
        turn = Rot(0, 0, 18 * k)
        b -= turn * blk(1.5, 1.9, -0.125, 0.125, -2.75, -1.6)
        b -= turn * blk(1.55, 1.95, -0.15, 0.15, -1.0, 0.1)
    return b - cyl(0, 0, -5, 1, 1.84)


def speaker_as02008():
    """PUI Audio AS02008MR-HT-WP: 20 mm across, 3.9 mm deep with its gasket (PUI's drawing). Axis on y, the gasket's
    face at y = -0.8, the magnet cup's back at y = 3.1. Measured: the steps of the frame, nine 1.5 mm vents on a
    14 mm circle, the cup 11 mm across. Five solids as in PUI's file: frame, gasket, cone, two solder pads."""
    frame = (ring(9.55, 9.975, 0, 1.1) + ring(8.8, 9.56, 0.6, 1.1) + ring(8.3, 8.81, 0.95, 1.5)
             + ring(4.8, 8.81, 1.3, 1.8) + ring(4.8, 5.515, 1.3, 3.1) + cyl(0, 0, 2.5, 3.1, 11.03))
    for a in range(-120, 121, 30):
        frame -= Rot(0, 0, a) * cyl(7.0, 0, 1.0, 2.0, 1.5)
    pads = ring(5.75, 8.45, 1.8, 2.15) & blk(-9, -5.2, -9, 9, 1, 3), ring(5.75, 8.45, 1.8, 1.9) & blk(-5.2, 9, -9, 9, 1, 3)
    return Compound(children=y_up(frame, ring(8.7, 9.55, -0.8, 0.4), cyl(0, 0, 0.4, 0.5, 18.87), *pads))


def capacitor_8x16():
    """A radial electrolytic capacitor in an 8 x 16 mm can (Nichicon's case size: 8.0 across with its sleeve, 15.5
    long), leads 0.6 mm at 3.5 mm pitch, 19.6 and 15.6 mm long. Axis on y, base at y = 0. Three solids as in
    Nichicon's file: can with leads, sleeve, the sleeve's stripe. The crimp groove's depth is an estimate."""
    can = cyl(0, 0, 0.1, 15.4, 7.8) - ring(3.5, 4.5, 12.9, 14.1) + cyl(-1.75, 0, 15.0, 35.0, 0.6) + cyl(1.75, 0, 15.0, 31.0, 0.6)
    sleeve = ring(3.9, 4.0, 0, 15.5) + ring(3.2, 3.95, 0, 0.1) + ring(3.2, 3.95, 15.4, 15.5)
    stripe = blk(2.9, 5, -1.47, 1.47, -1, 16)
    return Compound(children=y_up(can, sleeve - stripe, sleeve & stripe))


def te_179228_3():
    """TE 179228-3, the 3-way AMP CT plug housing, 2 mm pitch: 8.0 x 4.6 x 6.6 mm (TE's drawing). Mating face z = 0,
    wire end z = -6.6, contacts at x -2.3, -0.3, 1.7 on y = -1.0. Measured: the body's two widths (6.8 below, 8.0
    and 7.4 above), the polarising nub under it. The contact cavities are plain 1.7 x 1.1 mm slots (estimate)."""
    b = blk(-3.4, 3.4, -2.0, 0.05, -6.6, 0) + blk(-4.0, 4.0, 0.05, 2.0, -6.6, -3.9) + blk(-3.7, 3.7, 0.05, 2.0, -3.9, 0)
    b += blk(-0.9, 0.3, -2.6, -2.0, -5.1, -2.0)
    for x in (-2.3, -0.3, 1.7):
        b -= blk(x - 0.6, x + 1.1, -1.7, -0.6, -7, -2.6)
        b -= cyl(x, -1.0, -3, 1, 0.7)
    return b


def te_292253_3():
    """TE 292253-3, the 3-way AMP CT right-angle header, 2 mm pitch (TE's drawing). Its back wall lies on the board
    (the plane y = 0), the plug goes in along -z; pins 0.6 mm at x -1.7, 0.3, 2.3, standing at y = 2.1 up to z = 4.5,
    their tails along -y at z = -2.0 down to y = -3.2. Measured: the wall, base and side walls, the keyway at
    x = 0.3, the block under the base (its taper left out)."""
    h = blk(-3.9, 3.9, 0, 1.0, -1.7, 5.1) + blk(-3.9, 3.9, 0, 4.0, -1.7, 0)
    h += blk(-3.9, -3.5, 0, 3.0, 0, 5.1) + blk(3.5, 3.9, 0, 3.0, 0, 5.1) + blk(-3.6, 3.6, 0, 1.0, -3.7, -1.7)
    h -= blk(-0.39, 1.01, 0.4, 1.1, 0, 5.2)
    for x in (-1.7, 0.3, 2.3):
        h += cyl(x, 2.1, -2.0, 4.5, 0.6) + cyl_y(x, -2.0, -3.2, 2.1, 0.6)
    return h


def pololu_d24v22f5():
    """Pololu D24V22F5 step-down regulator: board 17.78 x 17.78 x 1.02 mm (0.7 x 0.7 in), two 2.18 mm holes and six
    1.02 mm pin holes on a 2.54 mm grid (Pololu's drawing). Board x, y 0..17.78, z 0..1.02. Measured: the inductor
    and the two capacitors (6.8 mm bodies to 7.12 and 6.82 mm, a 6 mm can to 5.51 mm), parts to 1.1 mm under the
    board. The small parts are a few boxes placed by estimate. One solid, as Pololu's file."""
    b = blk(0, 17.78, 0, 17.78, 0, 1.02)
    for x, y in ((2.29, 15.49), (15.49, 2.29)):
        b -= cyl(x, y, -1, 2, 2.18)
    for x, y in [(1.27 + 2.54 * k, 1.27) for k in range(5)] + [(1.27, 11.94)]:
        b -= cyl(x, y, -1, 2, 1.02)
    b += blk(0.54, 7.34, 3.84, 10.64, 1.02, 2.92) + cyl(3.94, 7.24, 2.92, 7.12, 6.8)
    b += blk(8.54, 15.34, 4.22, 11.02, 1.02, 2.92) + cyl(11.94, 7.62, 2.92, 6.82, 6.8)
    b += cyl(13.97, 14.2, 1.02, 4.76, 5.2) + cyl(13.97, 14.2, 4.76, 5.51, 6.0)
    for x0, x1, y0, y1, z0, z1 in ((5.2, 8.6, 15.4, 17.2, 1.02, 2.4), (4.9, 6.7, 11.3, 13.9, 1.02, 2.4),
                                   (8.3, 10.3, 11.6, 13.5, 1.02, 2.0), (4.6, 8.0, 2.8, 4.3, 1.02, 2.0),
                                   (8.2, 9.8, 2.75, 4.1, 1.02, 1.8), (10.7, 12.8, 2.75, 4.1, 1.02, 1.8),
                                   (4.9, 7.8, 6.6, 8.1, -1.1, 0), (9.9, 12.7, 8.2, 9.6, -1.1, 0),
                                   (1.44, 3.14, 6.2, 7.1, -0.9, 0), (13.1, 15.5, 5.4, 6.8, -0.9, 0)):
        b += blk(x0, x1, y0, y1, z0, z1)
    return b


def dualeye_lcd():
    """Waveshare 0.71inch DualEye LCD Module, its board only (the screens are drawn by the designs): two 20.1 mm
    discs 31 mm apart joined by a waist 6.1 mm high, 0.41 mm thick, two 2.25 mm holes 40.92 mm apart. Frame as
    Waveshare's file: the board's centre at (101.35, 70.27), its front at z = 0, parts behind. All measured (Waveshare
    publishes the overall 51.1 x 20.1 mm); the waist's curves are arcs through three points each."""
    from build123d import Face, Line, ThreePointArc, Wire, extrude
    top = [ThreePointArc((9.76, 8.23), (6.16, 6.0), (3.26, 3.65)), ThreePointArc((3.26, 3.65), (0, 3.03), (-3.26, 3.65)),
           ThreePointArc((-3.26, 3.65), (-6.16, 6.0), (-9.76, 8.23)), Line((-9.76, 8.23), (-9.76, 12)),
           Line((-9.76, 12), (9.76, 12)), Line((9.76, 12), (9.76, 8.23))]
    notch = extrude(Face(Wire(top)), 1, both=True)
    b = cyl(-15.5, 0, -0.41, 0, 20.1) + cyl(15.5, 0, -0.41, 0, 20.1) + blk(-9.9, 9.9, -8.3, 8.3, -0.41, 0)
    b = b - notch - Rot(180, 0, 0) * notch - cyl(-20.46, 0, -1, 1, 2.25) - cyl(20.46, 0, -1, 1, 2.25)
    parts = [b, blk(8.01, 11.06, -3.34, -1.59, -1.86, -0.41), blk(-10.0, -8.7, 1.01, 3.91, -0.96, -0.41),
             blk(8.94, 10.24, 0.96, 3.86, -0.96, -0.41)]
    return Compound(children=[Pos(101.35, 70.27, 0) * p for p in parts])


def camera_module_3_wide():
    """Raspberry Pi Camera Module 3 Wide: board 25 x 23.86 mm, four 2.2 mm holes at x 2.0 / 14.5 and y 2.0 / 23.0,
    lens axis at (14.4, 12.5) (Raspberry Pi's mechanical drawing). Frame as Raspberry Pi's file: board in the xy
    plane (z -0.7..-0.03, with a 0.01 mm solder-mask sheet 0.03 mm off each face as in that file; the sheets' 4.6 mm
    openings round the holes are an estimate), lens toward -z with its tip at z = -8.81, the ribbon socket on the back
    along the x = 23.86 edge. Measured: the lens unit (8.5 mm square to z = -5.41, a 5.5 mm barrel beyond), the
    sensor's carrier and frame, the socket, and the parts over 1 mm3, each a box."""
    pcb, front, back = (rbox(0, 23.86, 0, 25.0, z0, z1, 2.0) for z0, z1 in ((-0.7, -0.03), (-0.74, -0.73), (0.0, 0.01)))
    for x, y in ((2.0, 2.0), (14.5, 2.0), (2.0, 23.0), (14.5, 23.0)):
        pcb -= cyl(x, y, -1, 1, 2.2)
        front, back = front - cyl(x, y, -1, 1, 4.6), back - cyl(x, y, -1, 1, 4.6)   # the bare pads round the holes
    lens = blk(10.15, 18.65, 8.25, 16.75, -5.41, -3.15) + cyl(14.4, 12.5, -8.81, -5.41, 5.5)
    carrier = blk(9.0, 19.8, 7.1, 17.9, -2.13, -1.73) + blk(1.7, 9.0, 9.35, 18.25, -2.13, -1.76)
    frame = blk(9.0, 19.8, 7.1, 17.9, -3.06, -2.15) - blk(9.9, 18.9, 8.0, 17.0, -4, -1)
    socket = (blk(18.09, 22.46, 3.07, 21.93, 0.03, 2.6) + blk(16.95, 23.49, 1.04, 3.07, 0.03, 0.83)
              + blk(16.95, 23.49, 21.93, 23.96, 0.03, 0.83))
    boxes = [(5.0, 11.0, 11.45, 16.35, 0.01, 0.75), (6.5, 9.5, 12.4, 15.4, 0.75, 1.75), (2.71, 4.69, 10.23, 17.37, -1.73, -0.75),
             (11.5, 17.3, 8.8, 16.2, -2.92, -2.71), (2.65, 5.85, 4.65, 7.15, 0.01, 0.91),
             (7.0, 9.8, 3.05, 5.95, 0.01, 1.45), (7.0, 9.8, 7.75, 10.65, 0.01, 1.45), (8.4, 11.2, 19.05, 21.95, 0.01, 1.45),
             (12.01, 16.82, 8.92, 16.08, -2.31, -2.15), (4.85, 7.35, 17.2, 19.2, 0.01, 0.9),
             (4.9, 6.9, 19.88, 21.12, 0.01, 0.6), (1.3, 2.9, 9.3, 10.5, 0.01, 0.59), (14.87, 16.18, 6.57, 7.57, 0.01, 0.82),
             (14.87, 16.18, 9.57, 10.57, 0.01, 0.82), (14.87, 16.18, 12.57, 13.57, 0.01, 0.82),
             (9.4, 11.0, 17.9, 18.7, 0.01, 0.65)]
    return Compound(children=[pcb, front, back, lens, socket, carrier, frame] + [blk(*b) for b in boxes])


def bus_servo_adapter_a():
    """Waveshare Bus Servo Adapter (A): board 42 x 33 x 1.6 mm, four 2.5 mm holes 2.5 mm in from the corners
    (Waveshare's drawing). Board x 0..42, y 0..33, z -1.6..0, parts on +z. Measured: the power jack (to z = 11, its
    pins to -3.6), the screw terminal, the two servo headers, the USB-C socket (0.8 mm past the y = 0 edge), the
    jumper pins and the larger chips, each drawn as a box or a simple shell."""
    pcb = rbox(0, 42, 0, 33, -1.6, 0, 3.5)
    for x, y in ((2.5, 2.5), (39.5, 2.5), (2.5, 30.5), (39.5, 30.5)):
        pcb -= cyl(x, y, -2, 1, 2.5)
    jack = blk(5.21, 14.61, -0.51, 3.3, 0, 11.0) + blk(5.21, 14.61, 3.3, 13.49, 0, 6.5) - cyl_y(9.91, 6.5, -1, 1.5, 6.3)
    for x, y in ((9.91, 1.5), (9.91, 7.5), (6.6, 10.5)):
        jack += blk(x - 0.5, x + 0.5, y - 0.15, y + 0.15, -3.6, 0.1)
    term = (blk(16.85, 24.85, -0.55, 6.25, 0, 4.6) + blk(16.85, 17.5, 1.0, 4.7, 4.6, 8.4) + blk(24.2, 24.85, 1.0, 4.7, 4.6, 8.4)
            + cyl(19.1, 2.85, -3.4, 0.1, 1.0) + cyl(22.6, 2.85, -3.4, 0.1, 1.0))
    parts = [pcb, jack, term, blk(17.7, 20.5, 1.45, 4.25, 4.9, 7.9), blk(21.2, 24.0, 1.45, 4.25, 4.9, 7.9)]
    for x0 in (17.47, 5.53):                                                   # the two 3-pin servo headers
        hdr = blk(x0, x0 + 10, 27.84, 32.74, 0, 5.9) - blk(x0 + 0.7, x0 + 9.3, 28.54, 32.04, 1.1, 6)
        for k in range(3):
            hdr += blk(x0 + 2.14 + 2.54 * k, x0 + 2.78 + 2.54 * k, 29.97, 30.61, -3.5, 5.0)
        parts.append(hdr)
    usb = fillet(blk(27.32, 36.9, -0.8, 6.73, 0, 3.25).edges().filter_by(Axis.Y), 1.2)
    parts += [usb - blk(27.72, 36.5, -1, 5.6, 0.4, 2.85), blk(29.0, 35.2, -0.3, 5.6, 1.25, 2.0)]
    for x0, y0 in ((29.42, 30.25), (31.96, 30.25), (33.23, 14.7), (33.23, 17.24), (33.23, 19.78)):   # jumper bases
        parts.append(blk(x0 + (2.43 if (x0, y0) == (31.96, 30.25) else 0), x0 + 4.86, y0, y0 + 2.33, 0, 1.1))
    for x, y in [(30.02, 30.87), (32.56, 30.87), (35.1, 30.87)] + [(x, y) for x in (33.82, 36.36) for y in (15.32, 17.86, 20.4)]:
        parts.append(blk(x + 0.23, x + 0.87, y + 0.23, y + 0.87, 1.1, 9.0))
    for b in ((22.75, 26.24, 18.78, 25.27, 0, 1.64), (18.51, 23.53, 9.13, 15.17, 0, 1.6), (27.26, 30.26, 10.75, 13.76, 0, 0.9),
              (5.2, 8.2, 21.92, 24.92, 0, 1.3), (11.68, 13.11, 17.62, 20.6, 0, 0.7), (4.13, 5.56, 17.62, 20.6, 0, 0.7),
              (21.3, 24.0, 16.87, 18.12, 0, 1.1), (12.52, 13.77, 21.9, 24.6, 0, 1.1), (17.0, 19.7, 16.87, 18.12, 0, 1.1),
              (16.57, 17.82, 12.45, 15.15, 0, 1.1), (26.18, 27.98, 20.5, 23.54, 0, 0.72)):
        parts.append(blk(*b))
    return Compound(children=parts)


def xiao_esp32s3_sense():
    """Seeed Studio XIAO ESP32-S3 Sense: board 21 x 17.8 mm with its expansion board and camera (Seeed's drawing).
    Frame as Seeed's file: the board's length on x (USB-C at +x), its thickness on y (underside y = -0.25, parts
    toward +y), its width on z (-15..2.78). Measured: every part over 2.5 mm3, drawn as a box at its envelope (the
    shield can and the USB-C socket as thin shells, the camera as a block and a barrel). The same solids pass the
    designs' filter (those further than x = -2.3 that rise above y = 6.0 are the camera, its flex and the card slot)."""
    def yz_round(x0, x1, y0, y1, z0, z1, r):
        return fillet(blk(x0, x1, y0, y1, z0, z1).edges().filter_by(Axis.Y), r)
    can = blk(-5.03, 5.57, 0.3, 3.0, -12.41, 0.19) - blk(-4.88, 5.42, 0, 2.85, -12.26, 0.04)
    usb = fillet(blk(6.51, 13.81, 1.0, 4.21, -10.59, -1.65).edges().filter_by(Axis.X), 1.2)
    usb = usb - blk(6.76, 14, 1.25, 3.96, -10.34, -1.9)
    for z in (-10.59, -2.15):
        usb += blk(7.0, 8.0, 0.01, 1.3, z, z + 0.5) + blk(11.5, 12.5, 0.01, 1.3, z, z + 0.5)
    fpc = blk(-8.09, -5.18, 5.18, 7.18, -14.18, 2.02) - blk(-7.3, -5.0, 5.9, 7.3, -13.4, 1.2)
    card = blk(0.11, 5.61, 5.18, 7.78, -12.08, -0.68) - blk(0.5, 5.2, 5.6, 7.3, -13, -1.2)
    camera = blk(4.75, 12.75, 7.95, 11.0, -10.75, -2.75) + cyl_y(8.75, -6.75, 11.0, 13.71, 5.66)
    return Compound(children=[
        yz_round(-8.67, 12.28, -0.25, 1.0, -15.0, 2.78, 1.9),                  # the XIAO
        yz_round(-8.97, 5.7, 3.93, 5.18, -14.5, 2.28, 1.0),                    # the Sense expansion board
        camera, blk(0.33, 15.39, 6.6, 7.4, -12.52, -1.34),                     # camera, its flex
        fpc, card, blk(-8.19, -5.25, 1.03, 3.88, -8.26, 0.34),                 # flex socket, card slot, board-to-board
        blk(6.51, 8.51, 0.32, 3.91, -10.29, -1.95) & blk(6.51, 6.75, 0, 5, -11, 0), can, usb,
        blk(-5.18, -2.84, 5.55, 7.18, -13.88, 1.72), blk(8.51, 13.11, 2.26, 2.96, -9.47, -2.77),
        blk(-2.21, 4.79, 8.3, 8.5, -9.75, -3.75), blk(-8.45, -5.45, 1.0, 2.25, -12.39, -9.29),
        blk(9.41, 12.01, 1.1, 1.73, -12.84, -11.24), blk(9.39, 11.99, 1.1, 1.73, -0.99, 0.61),
        blk(-8.84, -8.09, 5.17, 5.6, -11.93, -0.23)])


def hd1910():
    """Feetech HD-1910-C001: case 20 x 34 x 23 mm, output axis 9.5 mm from the top end, horns 16 mm across with eight
    1.6 mm holes on a 12 mm circle, drive horn face 6.5 mm over the case, idler horn 3 mm under it (Feetech's
    datasheet A/0). Frame as Feetech's file: the shaft on z, the case x -10..10, y -24.5..9.5, z -19.5..3.5.
    Fourteen solids as in Feetech's file, at the same places: top cover, shell, bottom cover, output gear, the two
    horns and their centre screws, the four case screws, the two bus sockets inside the shell. Measured: the
    screws' places, the covers' steps, the sockets, the horns' hubs and bores. Left out: gear teeth, splines, threads,
    the covers' ribs and pockets."""
    corner = [(-8.0, -22.5), (8.0, -22.5), (-8.0, 7.5), (8.0, 7.5)]
    case_screws = [(-8.4, -19.4), (-8.4, 4.5), (4.9, -22.9), (8.4, 4.5)]
    top = rbox(-9.94, 9.94, -24.44, 9.44, 0, 3.5, 1.9) - blk(-8.82, 8.82, -23.32, 8.32, -1, 1.0)
    top += rbox(-9.55, 9.55, -24.05, 9.05, -0.55, 0.1, 1.5) - rbox(-9.15, 9.15, -23.65, 8.65, -1, 1, 1.1)   # its lip in the shell
    for x, y in corner + case_screws:
        top += cyl(x, y, 0, 1.0, 3.16) & blk(-8.82, 8.82, -23.32, 8.32, -1, 2)
    for x, y in corner:
        top -= cyl(x, y, -1, 4, 1.6)
    for x, y in case_screws:
        top -= cyl(x, y, -1, 4, 1.7) + cyl(x, y, 2.0, 4, 3.2)
    top -= cyl(0, 0, -1, 4, 6.2)
    shell = rbox(-9.97, 9.97, -24.47, 9.47, -14.45, -0.55, 1.92) - rbox(-9.55, 9.55, -24.05, 9.05, -15, 0, 1.5)
    shell -= blk(-11, 11, -12.69, -4.81, -15, -11.85)
    bottom = rbox(-10, 10, -24.5, 9.5, -19.5, -15.0, 1.95) - rbox(-8.83, 8.83, -23.33, 8.33, -18.8, -14, 1.0)
    bottom += rbox(-9.56, 9.56, -24.07, 9.05, -15.1, -14.45, 1.5) - rbox(-8.83, 8.83, -23.33, 8.33, -16, -14, 1.0)
    bottom -= blk(-11, 11, -12.8, -4.7, -17.95, -14)
    for x, y in corner + case_screws:
        bottom += cyl(x, y, -18.9, -15.0, 2.5) & blk(-8.83, 8.83, -23.33, 8.33, -19, -14)
    for x, y in corner + case_screws:
        bottom -= cyl(x, y, -18.4, -14, 1.7)
    bottom += cyl(0, 0, -22.0, -19.4, 5.0) + ring(3.0, 5.0, -19.5, -19.4)
    bottom -= cyl(0, 0, -23, -18.4, 2.0)
    gear = (ring(6.5, 7.7, -6.0, -2.5) + cyl(0, 0, -3.6, -2.5, 15.4) + cyl(0, 0, -6.8, -0.2, 6.0) + cyl(0, 0, -6.9, -5.9, 5.0)
            + cyl(0, 0, -0.3, 5.7, 5.0)) - cyl(0, 0, -1.3, 6, 1.9)

    def horn_holes(h, z0, z1):
        for k in range(8):
            h -= Rot(0, 0, 45 * k) * cyl(6.0, 0, z0, z1, 1.6)
        return h
    drive = horn_holes(cyl(0, 0, 4.0, 6.5, 16.0), 3, 7) + ring(2.15, 2.99, 2.5, 4.1)
    drive = drive - cyl(0, 0, 2, 5.7, 4.3) - cyl(0, 0, 5, 7, 2.6) - cyl(0, 0, 6.4, 7, 5.6)
    idler = horn_holes(cyl(0, 0, -22.5, -20.1, 16.0), -23, -20) + cyl(0, 0, -20.2, -19.5, 7.0)
    idler = idler - cyl(0, 0, -23, -19, 5.0) - cyl(0, 0, -23, -22.0, 6.5)
    drive_screw = cyl(0, 0, 6.4, 7.3, 5.0) + cyl(0, 0, 1.4, 6.5, 2.5)
    idler_screw = cyl(0, 0, -22.9, -22.4, 5.0) + cyl(0, 0, -22.5, -17.0, 2.5)
    parts = [top, bottom, shell, gear, drive, idler]
    for s in (1, -1):                                                           # the two bus sockets
        sock = blk(5.4, 8.4, -12.4, -5.1, -11.85, -10.15) + (blk(5.1, 8.7, -12.65, -4.85, -16.95, -11.85)
                                                             - blk(5.46, 8.34, -12.29, -5.21, -17, -11.9))
        for y in (-10.75, -8.75, -6.75):
            sock += cyl(6.7, y, -16.05, -6.95, 0.6)
        parts.append(sock if s == 1 else sock.mirror(Plane.YZ))
    for x, y in case_screws:
        parts.append(cyl(x, y, -14.5, 2.1, 1.4) + cyl(x, y, -18.0, -14.4, 1.6) + cyl(x, y, 2.0, 2.77, 2.8) + cyl(x, y, 2.7, 3.26, 2.2))
    return Compound(children=parts + [drive_screw, idler_screw])


SNAPPY, CRAB, HARAMBOT, EYES = (ROOT / "robots" / n for n in ("crab-hd1910-hang", "crab-bot", "harambot-v1.1", "agent-eyes"))
FILES = {
    SNAPPY / "vendor/drawn/raspberry-pi-3-model-a-plus.step": lambda: pi_3a_plus(t=1.5),   # the board as Snappy's CAD has it
    SNAPPY / "vendor/drawn/raspberry-pi-zero-2-w.step": pi_zero_2w,
    SNAPPY / "vendor/drawn/xt30u-m.step": xt30u,
    SNAPPY / "vendor/drawn/xt30u-f.step": lambda: xt30u(female=True),
    SNAPPY / "vendor/drawn/hobbywing-ubec-3a.step": ubec_3a,
    CRAB / "vendor/drawn/raspberry-pi-zero-2-w.step": pi_zero_2w,
    CRAB / "vendor/drawn/molicel-p28a.step": cell_18650,
    CRAB / "vendor/drawn/inmp441.step": inmp441,
    CRAB / "vendor/drawn/bms-hw-391.step": bms_hw391,
    CRAB / "vendor/drawn/charger-ip2326-lx-lisc.step": charger_ip2326,
    HARAMBOT / "Raspberry Pi 3 Model A+ (drawn).step": pi_3a_plus,
    HARAMBOT / "Feetech HD-1910-C001 (drawn).step": hd1910,
    EYES / "vendor/drawn/seeed-xiao-esp32s3-sense.step": xiao_esp32s3_sense,
    CRAB / "vendor/drawn/pololu-d24v22f5.step": pololu_d24v22f5,
}
for _robot, _names in ((SNAPPY, "te-179228-3 te-292253-3 nichicon-8x16-lead waveshare-bus-servo-adapter-a waveshare-dualeye-lcd "
                                 "camera-module-3-wide pui-as02008mr-ht-wp ruthex-rx-m2x4 3m-sj5302 3m-sj5303"),
                       (CRAB, "waveshare-bus-servo-adapter-a waveshare-dualeye-lcd camera-module-3-wide pui-as02008mr-ht-wp "
                              "ruthex-rx-m2x4 3m-sj5302 3m-sj5303"),
                       (EYES, "ruthex-rx-m2x4")):
    for _n in _names.split():
        FILES[_robot / f"vendor/drawn/{_n}.step"] = {
            "te-179228-3": te_179228_3, "te-292253-3": te_292253_3, "nichicon-8x16-lead": capacitor_8x16,
            "waveshare-bus-servo-adapter-a": bus_servo_adapter_a, "waveshare-dualeye-lcd": dualeye_lcd,
            "camera-module-3-wide": camera_module_3_wide, "pui-as02008mr-ht-wp": speaker_as02008,
            "ruthex-rx-m2x4": ruthex_m2x4, "3m-sj5302": bumpon_sj5302, "3m-sj5303": bumpon_sj5303}[_n]


def main():
    made = {}
    for path, make in FILES.items():
        shape = made[make] = made.get(make) or make()
        path.parent.mkdir(parents=True, exist_ok=True)
        export_step(shape, str(path))
        solids = shape.solids()
        bb = shape.bounding_box()
        print(f"{path.relative_to(ROOT)}: {len(solids)} solids, {sum(s.volume for s in solids):.0f} mm3, "
              f"{bb.size.X:.2f} x {bb.size.Y:.2f} x {bb.size.Z:.2f} mm, {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
