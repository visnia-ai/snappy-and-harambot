"""The simulation is a 1:1 replica of the FreeCAD design (skipped until cad/freecad_export.json exists).

Re-export after changing mico_robot.py:  (cd .. && uv run python export_mujoco.py) && uv run python -m mico.model_builder
"""

import json

import mujoco
import numpy as np
import pytest

from mico.env import SCENE_XML
from mico.freecad_import import EXPORT_JSON

pytestmark = pytest.mark.skipif(not EXPORT_JSON.exists(), reason="no FreeCAD export (cad/freecad_export.json)")
MM = 0.001


@pytest.fixture(scope="module")
def cad():
    return json.loads(EXPORT_JSON.read_text())


@pytest.fixture(scope="module")
def sim():
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)  # qpos0 = the design pose: every joint at 0, the torso where the CAD has it
    mujoco.mj_kinematics(m, d)
    return m, d


def test_link_mass_com_inertia(cad, sim):
    m, d = sim
    for body, ld in cad["links"].items():
        b = m.body(body).id
        assert m.body_mass[b] == pytest.approx(ld["mass"], rel=1e-6), body
        assert np.allclose(d.xipos[b] / MM, ld["com"], atol=1e-3), body
        R = d.ximat[b].reshape(3, 3)
        I_sim = R @ np.diag(m.body_inertia[b]) @ R.T / (MM * MM)  # kg mm^2, world axes
        assert np.allclose(I_sim, ld["inertia"], rtol=1e-4, atol=1e-6 * np.abs(ld["inertia"]).max()), body
    assert m.body_subtreemass[m.body("torso").id] == pytest.approx(cad["total_mass"], rel=1e-6)


def test_imu_site_tracks_cad_mount(cad, sim):
    m, d = sim
    imu = cad["sensors"]["imu"]
    site = m.site("imu").id
    torso = m.body(imu["body"]).id
    assert m.site_bodyid[site] == torso
    assert np.allclose(d.site_xpos[site] / MM, imu["pos"], atol=1e-3)
    # The policy consumes torso-frame measurements even when the physical PCB is rotated.
    assert np.allclose(d.site_xmat[site], d.xmat[torso], atol=1e-9)


def test_torso_collision_tracks_cad_envelope(cad, sim):
    m, d = sim
    envelope = cad["envelopes"]["torso"]
    geom = m.geom("torso_collision").id
    center, radii = np.array(envelope["center"]), np.array(envelope["radii"])
    rear = envelope.get("rear_radius_y", radii[1])
    if rear == radii[1]:
        assert np.allclose(d.geom_xpos[geom] / MM, center, atol=1e-3)
        assert np.allclose(m.geom_size[geom] / MM, radii, atol=1e-3)
    else:
        assert m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        mid = m.geom_dataid[geom]
        adr, count = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        vertices = (m.mesh_vert[adr:adr + count] @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]) / MM
        assert np.allclose(vertices.min(axis=0), center - radii, atol=1e-3)
        assert np.allclose(vertices.max(axis=0), center + [radii[0], rear, radii[2]], atol=1e-3)
        q = vertices - center
        ry = np.where(q[:, 1] < 0, radii[1], rear)
        on_surface = (q[:, 0] / radii[0]) ** 2 + (q[:, 1] / ry) ** 2 + (q[:, 2] / radii[2]) ** 2
        assert np.allclose(on_surface, 1, atol=5e-6, rtol=0)


def test_reference_hash_tracks_collision_mesh_vertices():
    from mico.env import model_hash

    m = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="collision" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
      <mesh name="visual" vertex="0 0 0 2 0 0 0 2 0 0 0 2"/>
    </asset><worldbody><body>
      <geom type="mesh" mesh="collision"/>
      <geom type="mesh" mesh="visual" contype="0" conaffinity="0" mass="0"/>
    </body></worldbody></mujoco>''')
    original = model_hash(m)
    adr = m.mesh_vertadr[m.mesh("collision").id]
    old = m.mesh_vert[adr, 0]
    m.mesh_vert[adr, 0] += 1e-5
    assert model_hash(m) != original
    m.mesh_vert[adr, 0] = old
    adr = m.mesh_vertadr[m.mesh("visual").id]
    m.mesh_vert[adr, 0] += 1e-5
    assert model_hash(m) == original


def test_joints_anchor_axis_range(cad, sim):
    m, d = sim
    for name, j in cad["joints"].items():
        jid = m.joint(name).id
        assert np.allclose(d.xanchor[jid] / MM, j["anchor"], atol=1e-3), name
        assert np.allclose(d.xaxis[jid], np.array(j["axis"]) / np.linalg.norm(j["axis"]), atol=1e-6), name
        assert np.allclose(m.jnt_range[jid], j["range"], atol=1e-9), name
        assert m.body(m.jnt_bodyid[jid]).name == j["child"], name


def test_visual_meshes_are_the_cad(cad, sim):
    m, _ = sim
    names = {m.mesh(i).name for i in range(m.nmesh)}
    for body, ld in cad["links"].items():
        assert sum(1 for n in names if n.startswith(body + "_")) == len(ld["meshes"]), body


def test_collision_boxes_are_the_cad_parts(cad, sim):
    m, d = sim
    for name, (x1, x2, y1, y2, z1, z2) in cad["collisions"].items():
        g = m.geom(name).id
        assert np.allclose(d.geom_xpos[g] / MM, [(x1 + x2) / 2, (y1 + y2) / 2, (z1 + z2) / 2], atol=1e-3), name
        assert np.allclose(m.geom_size[g] / MM, [(x2 - x1) / 2, (y2 - y1) / 2, (z2 - z1) / 2], atol=1e-3), name
