"""Check 8, pictures: renders and sections after each change, to look at.

- part sheets: each part shaded from three directions, and cut through its middle along each
  axis. A cut shows what a render hides: walls, voids, a screw that ends in nothing.
- assembly views: the whole robot in its design colours, standing, from the front, side, top
  and above-front.
The checker cannot judge a picture; it makes them and reports what each section contains, so
that a test can confirm a section really shows an internal void.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from .common import Result  # noqa: E402

VIEWS = {"above front": (150, -25), "front": (180, 0), "side": (90, 0), "top": (90, -89.9)}


def _scene(items: list[tuple], transforms: dict | None = None):
    """items: (name, trimesh mesh in mm, rgba, link or None). Returns a compiled model, in metres."""
    spec = mujoco.MjSpec()
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1200
    spec.worldbody.add_light(pos=[0.3, -0.3, 0.6], dir=[-0.4, 0.4, -1], diffuse=[0.4, 0.4, 0.4])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.93, 0.92], rgb2=[0.78, 0.78, 0.77], width=64, height=64)   # light, so dark parts show
    for k, (name, mesh, rgba, link) in enumerate(items):
        T = (transforms or {}).get(link, np.eye(4))
        v = (mesh.vertices @ T[:3, :3].T + T[:3, 3]) / 1000
        spec.add_mesh(name=f"m{k}", uservert=v.ravel(), userface=np.asarray(mesh.faces, np.int32).ravel(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=list(rgba), contype=0, conaffinity=0)
    return spec.compile()


def render(model, views=VIEWS, size=(640, 480), lookat=None, distance=None) -> dict[str, np.ndarray]:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lo = np.array([model.mesh_vert[:, k].min() for k in range(3)])
    hi = np.array([model.mesh_vert[:, k].max() for k in range(3)])
    centre = (lo + hi) / 2 if lookat is None else np.asarray(lookat)
    extent = float(np.linalg.norm(hi - lo))
    ren = mujoco.Renderer(model, size[1], size[0])
    out = {}
    for label, (az, el) in views.items():
        cam = mujoco.MjvCamera()
        cam.lookat[:] = centre
        cam.distance = distance or 1.25 * extent
        cam.azimuth, cam.elevation = az, el
        ren.update_scene(data, camera=cam)
        out[label] = ren.render()
    ren.close()
    return out


def section_loops(mesh, axis: int, at: float | None = None) -> list[np.ndarray]:
    """Closed outlines where a plane across `axis` cuts the mesh, as 2D point arrays (the other two axes)."""
    n = np.zeros(3)
    n[axis] = 1
    c = mesh.bounds.mean(0) if at is None else None
    origin = c if c is not None else np.where(np.arange(3) == axis, at, 0.0)
    sec = mesh.section(plane_origin=origin, plane_normal=n)
    if sec is None:
        return []
    keep = [k for k in range(3) if k != axis]
    loops = []
    for ent in sec.entities:
        pts = sec.vertices[ent.points][:, keep]
        if len(pts) >= 3:
            loops.append(pts)
    return loops


def _draw_section(ax, loops, title):
    if loops:
        verts, codes = [], []
        for lp in loops:
            verts += [*lp, lp[0]]
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(lp) - 1) + [MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(np.array(verts), codes), facecolor="#c46a4f", edgecolor="#222", lw=0.6))
        allp = np.vstack(loops)
        ax.set_xlim(allp[:, 0].min() - 2, allp[:, 0].max() + 2)
        ax.set_ylim(allp[:, 1].min() - 2, allp[:, 1].max() + 2)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)


def part_sheet(name: str, mesh, rgba, path: Path) -> dict:
    """Three shaded views and three mid-sections of one part, in one PNG. Returns loops per section."""
    model = _scene([(name, mesh, rgba, None)])
    shots = render(model, {k: VIEWS[k] for k in ("above front", "front", "side")}, size=(400, 300))
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.6))
    for ax, (label, img) in zip(axs[0], shots.items()):
        ax.imshow(img)
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    loops = {}
    for ax, (axis, label) in zip(axs[1], ((0, "cut across x (y-z)"), (1, "cut across y (x-z)"), (2, "cut across z (x-y)"))):
        loops[label] = section_loops(mesh, axis)
        _draw_section(ax, loops[label], label)
    ext = mesh.extents
    fig.suptitle(f"{name}   {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm   volume {mesh.volume:.0f} mm3", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return {k: len(v) for k, v in loops.items()}


def assembly_sheet(items: list[tuple], transforms: dict, path: Path, title: str = "") -> None:
    model = _scene(items, transforms)
    shots = render(model, size=(640, 480))
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 9.8))
    for ax, (label, img) in zip(axs.ravel(), shots.items()):
        ax.imshow(img)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def check(part_meshes: dict, colours: dict, out_dir: Path, assembly: tuple | None = None) -> Result:
    res = Result("pictures")
    sheets = {}
    for old in (out_dir / "parts").glob("*.png"):         # sheets of parts that no longer exist would mislead
        old.unlink()
    for name, mesh in part_meshes.items():
        p = out_dir / "parts" / f"{name.replace('/', '__')}.png"
        sheets[name] = {"file": str(p), "section_loops": part_sheet(name, mesh, colours.get(name, (0.7, 0.7, 0.7, 1)), p)}
    if assembly:
        items, transforms, title = assembly
        assembly_sheet(items, transforms, out_dir / "assembly.png", title)
        sheets["assembly"] = {"file": str(out_dir / "assembly.png")}
    res.summary = sheets
    return res
