import mujoco
import numpy as np
import pytest

from mico.model_builder import build_xml
from mico.env import SCENE_XML


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(SCENE_XML))


def test_generated_xml_is_up_to_date():
    from mico.model_builder import ASSET_DIR, _keyframes, use_cad

    use_cad()  # same source as `python -m mico.model_builder` (the Onshape export when present)
    xml = build_xml()
    assert (ASSET_DIR / "mico.xml").read_text() == build_xml(_keyframes(xml)), "run: python -m mico.model_builder"


def test_structure(model):
    assert model.nu == 19  # 10 legs + 6 arms + 3 neck
    assert model.neq == 0
    # DIN 84 revision: carrier, paired M2 mounts, inserts and pad washers; 6 mm servo screws, 3.5 mm horn plates (2026-10-27).
    # Shins one even 7 mm slab, +5 g; hip brackets 20 mm high round the level roll and pitch axes, -2 g (2026-10-27).
    # Compact rear, smaller neck opening and belly adapter (9 g board estimate): 1.1655 kg (2026-10-29).
    # Backpack for the power board (box, lid, +4 screw/insert pairs): 1.178 kg (2026-11-03); snap-in belly 1.180;
    # taller, wider backpack with two top screws, shell vents removed: 1.185 kg (2026-11-03).
    # Shell-mounted backpack, trimmed pelvis and cable slots: 1.182 kg (2026-11-04).
    # Recessed frame feeds and concurrent front-head revision: 1.188 kg (2026-11-04).
    # Shorter neck mount and subsequent head/torso revisions: 1.183 kg (2026-11-04).
    # Front Pi on shell posts and camera on nose posts, replacing the front carriers: 1.179 kg (2026-11-04).
    # Horseshoe head frame with three shell lugs: 1.1826 kg (2026-11-04).
    # Separate press-in eyes (solid, flat-backed prints; were 1.5 mm inlays): 1.1937 kg (2026-11-04).
    # Keep a tight mass sanity window; CAD parity is checked in test_freecad.py.
    assert model.body_subtreemass[model.body("torso").id] == pytest.approx(1.1937, abs=.002)


@pytest.mark.parametrize("key", ["stand", "walk_ready", "sit"])
def test_holds_pose(model, key):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
    for a in range(model.nu):
        data.ctrl[a] = data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]]
    z0 = data.qpos[2]
    for _ in range(1500):  # 3 s
        mujoco.mj_step(model, data)
    up = data.xmat[model.body("torso").id].reshape(3, 3)[:, 2]
    assert np.degrees(np.arccos(up[2])) < 5.0
    assert abs(data.qpos[2] - z0) < 0.01
    assert np.all(np.abs(data.actuator_force) <= model.actuator_forcerange[:, 1] + 1e-9)



def test_holds_all_fours(model):
    # Hands and feet flat on the floor, joints in range, and the servos hold it without tipping over.
    k = model.key("all_fours").id
    q = model.key_qpos[k]
    for j in range(1, model.njnt):
        lo, hi = model.jnt_range[j]
        assert lo <= q[model.jnt_qposadr[j]] <= hi, model.joint(j).name
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, k)
    for a in range(model.nu):
        data.ctrl[a] = data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]]
    quat0 = data.qpos[3:7].copy()
    for _ in range(1500):  # 3 s
        mujoco.mj_step(model, data)
    touching = {model.geom(g).name for c in data.contact[: data.ncon] for g in (c.geom1, c.geom2)}
    assert {f"{s}_{p}_collision" for s in ("left", "right") for p in ("foot", "hand")} <= touching
    assert np.degrees(2 * np.arccos(min(1.0, abs(np.dot(quat0, data.qpos[3:7]))))) < 5.0
    assert np.all(np.abs(data.actuator_force) <= model.actuator_forcerange[:, 1] + 1e-9)
