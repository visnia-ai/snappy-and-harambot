"""Item 8: pictures and section cuts of the robot after each change (runs in the FreeCAD GUI).

    __file__ = ".../checks/pictures.py"; exec(open(__file__).read()); render_all("tag")     # e.g. through the MCP RPC
Writes checks/out/pics/<tag>_<view>.png. The picture checker refuses a picture that is blank or shows nothing new
(selftest(): a blank view and a moved part are its known errors).
"""
import os
import sys

import FreeCAD as App
import FreeCADGui as Gui
import Part

HERE = os.path.dirname(os.path.abspath(__file__))  # exec() has no __file__ of its own: set it first, as above
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
PICS = os.path.join(HERE, "out", "pics")
DOC = "MicoPictures"
W, H = 1600, 1200

VIEWS = {"iso": "viewIsometric", "front": "viewFront", "back": "viewRear", "left": "viewLeft", "right": "viewRight",
         "top": "viewTop"}
# Section planes: (name, axis, offset, which side is kept, camera)
SECTIONS = [("sec_x0_mid", "x", 0.0, +1, "viewLeft"),  # centre plane (kept: x >= 0), cut face seen from -x
            ("sec_x_leg", "x", 36.0, -1, "viewRight"),  # through the left leg servos (kept: x <= 36), seen from +x
            ("sec_x_arm", "x", 86.0, -1, "viewRight"),  # through the left arm servos
            ("sec_y0", "y", 0.0, +1, "viewFront"),  # front/back through the hip pitch, knee, shoulders
            ("sec_z150_hip", "z", 150.0, -1, "viewTop"),  # through the hip roll servos
            ("sec_z307_neck", "z", 307.0, -1, "viewTop")]  # through the neck roll servo and head frame


def _doc(fresh=True):
    if DOC in App.listDocuments():
        App.closeDocument(DOC)
    d = App.newDocument(DOC)
    App.setActiveDocument(DOC)
    return d


def _show(doc, parts, cut=None):
    big = 2000.0
    for p in parts:
        sh = p["body"].shape
        if cut:
            axis, off, keep = cut
            lo = [-big] * 3
            size = [2 * big] * 3
            i = "xyz".index(axis)
            lo[i] = off if keep > 0 else off - big
            size[i] = big
            box = Part.makeBox(size[0], size[1], size[2], App.Vector(*lo))
            if not sh.BoundBox.intersect(box.BoundBox):
                continue
            try:
                sh = sh.common(box) if len(sh.Solids) == 1 else Part.makeCompound([s.common(box) for s in sh.Solids])
            except Exception:
                continue
            if sh.Volume < 1e-6:
                continue
        o = doc.addObject("Part::Feature", "P")
        o.Shape = sh
        o.ViewObject.ShapeColor = p["color"]
        o.ViewObject.LineColor = (0.1, 0.1, 0.1)
    doc.recompute()


def _snap(path, view):
    gd = Gui.getDocument(DOC)
    v = gd.activeView()
    for o in App.getDocument(DOC).Objects:
        o.ViewObject.Visibility = True
    import time
    from PIL import Image, ImageStat

    has_objects = bool(App.getDocument(DOC).Objects)
    for attempt in range(8):  # a new view can render empty until the GUI has drawn it once: retry
        Gui.updateGui()
        getattr(v, view)()
        v.fitAll()
        Gui.updateGui()
        v.saveImage(path, W, H, "White")
        if not has_objects or ImageStat.Stat(Image.open(path).convert("L")).stddev[0] >= 3.0:
            break
        time.sleep(0.3)
    return path


def image_ok(path, ref=None):
    """(ok, why): the picture must show something (not one flat colour) and, given a reference picture of the same
    view, must differ from it when the design changed."""
    from PIL import Image, ImageChops, ImageStat

    im = Image.open(path).convert("L")
    st = ImageStat.Stat(im)
    if st.stddev[0] < 3.0:
        return False, f"{os.path.basename(path)}: blank picture (contrast {st.stddev[0]:.1f})"
    nonwhite = sum(1 for px in im.getdata() if px < 245) / (im.size[0] * im.size[1])
    if nonwhite < 0.01:
        return False, f"{os.path.basename(path)}: almost nothing in view ({100 * nonwhite:.2f} % of pixels)"
    if ref is not None:
        diff = ImageChops.difference(im, Image.open(ref).convert("L"))
        changed = sum(1 for px in diff.getdata() if px > 30) / (im.size[0] * im.size[1])
        return changed > 0.0005, f"{os.path.basename(path)}: {100 * changed:.2f} % of pixels changed vs the reference"
    return True, f"{os.path.basename(path)}: {100 * nonwhite:.1f} % of pixels show the model"


def selftest():
    """Known errors: an empty view must be refused; moving one part by 5 mm must show up in the picture."""
    os.makedirs(PICS, exist_ok=True)
    d = _doc()
    blank = _snap(os.path.join(PICS, "_selftest_blank.png"), "viewIsometric")
    ok_blank, why_blank = image_ok(blank)
    d = _doc()  # fresh view: fitting an empty scene leaves a degenerate camera
    parts = [{"body": type("B", (), {"shape": Part.makeBox(20, 20, 20)})(), "color": (0.7, 0.4, 0.2)},
             {"body": type("B", (), {"shape": Part.makeBox(10, 10, 30, App.Vector(30, 0, 0))})(), "color": (0.2, 0.2, 0.3)}]
    _show(d, parts)
    a = _snap(os.path.join(PICS, "_selftest_a.png"), "viewFront")
    ok_a, _ = image_ok(a)
    d = _doc()
    parts[1]["body"].shape = parts[1]["body"].shape.translated(App.Vector(0, 0, 5))
    _show(d, parts)
    b = _snap(os.path.join(PICS, "_selftest_b.png"), "viewFront")
    ok_b, why_b = image_ok(b, a)
    ok_same, why_same = image_ok(a, a)
    App.closeDocument(DOC)
    passed = (not ok_blank) and ok_a and ok_b and (not ok_same)
    return passed, f"blank refused: {not ok_blank} ({why_blank}); moved part seen: {ok_b} ({why_b}); unchanged refused: {not ok_same}"


def render_all(tag, ref_tag=None):
    import importlib
    import mico_robot as mr

    importlib.reload(mr)
    ok, why = selftest()
    if not ok:
        raise RuntimeError("picture checker failed its self-test: " + why)
    robot = mr.MicoRobot().run()
    mr.delete_parts(robot, mr.PART_STUDIO_DELETED)
    parts = [p for p in robot.parts if not p["body"].deleted]
    out = []
    d = _doc()
    _show(d, parts)
    for name, view in VIEWS.items():
        out.append(_snap(os.path.join(PICS, f"{tag}_{name}.png"), view))
    for name, axis, off, keep, view in SECTIONS:
        d = _doc()
        _show(d, parts, (axis, off, keep))
        out.append(_snap(os.path.join(PICS, f"{tag}_{name}.png"), view))
    App.closeDocument(DOC)
    report = []
    for pth in out:
        ref = None
        if ref_tag:
            r = pth.replace(f"/{tag}_", f"/{ref_tag}_")
            ref = r if os.path.exists(r) else None
        report.append(image_ok(pth, ref))
    return "self-test: " + why + "\n" + "\n".join(("OK   " if ok else "FAIL ") + w for ok, w in report)
