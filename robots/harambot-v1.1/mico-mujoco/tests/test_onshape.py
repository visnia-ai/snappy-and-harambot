"""The Onshape design and the simulation must agree (skipped until onshape/robot.xml is exported)."""

import pytest

from mico import model_builder as mb
from mico.onshape_import import EXPORT_XML

pytestmark = pytest.mark.skipif(not EXPORT_XML.exists(), reason="no onshape-to-robot export (onshape/robot.xml)")


@pytest.fixture(scope="module")
def report():
    assert mb.use_cad()
    mb.build_xml()
    return mb.CAD.report


def test_cad_matches_builder_kinematics(report):
    # Every joint anchor/axis in the CAD within 0.5 mm / 0.5 deg of the builder.
    assert not [line for line in report if "differs" in line or "not in the CAD" in line or "no CAD" in line], "\n".join(report)


def _compile(xml):
    import mujoco

    path = mb.ASSET_DIR / "_test_model.xml"  # mesh files resolve relative to the assets folder
    path.write_text(xml)
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink()


def test_cad_mass_close_to_mass_model():
    mb.use_cad(False)
    prim = _compile(mb.build_xml())
    mb.use_cad(True)
    cad = _compile(mb.build_xml())
    assert cad.body_subtreemass[1] == pytest.approx(prim.body_subtreemass[1], rel=0.03)
    assert cad.ngeom > prim.ngeom / 2  # CAD meshes present
