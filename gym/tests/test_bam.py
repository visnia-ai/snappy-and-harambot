"""BAM's servo model (robogym/bam.py): its equations, and that both backends step it the same way."""

import mujoco
import numpy as np
import pytest

from robogym.bam import BamServo, SOLIMP_FRICTION, SOLREF_FRICTION, bam_step_cpu

PENDULUM = """
<mujoco>
  <option timestep="0.002" integrator="{integrator}"/>
  <worldbody>
    <body name="arm">
      <joint name="j" type="hinge" axis="0 1 0" armature="{armature}" damping="{damping}" frictionloss="{fl}"
             solreffriction="{solref}" solimpfriction="{solimp}"/>
      <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.01" mass="0.15"/>
    </body>
  </worldbody>
  <actuator>{actuator}</actuator>
</mujoco>
"""


def servo(name="xl330/m6", **kw):
    return BamServo.from_manifest({"bam": name, **kw})


def pendulum(bam, native=False, integrator="implicitfast"):
    """A 15 g, 10 cm arm on one joint, driven by BAM's servo, or (native) by the MuJoCo servo m1 reduces to."""
    p = bam.p
    if native:
        kt, R = p["kt"], p["R"]
        act = (f'<position joint="j" kp="{bam.stiffness()}" forcelimited="true" '
               f'forcerange="{-bam.stall()} {bam.stall()}"/>')
        damping = kt * kt / R + p["friction_viscous"]           # the back-EMF, outside the duty clamp, is a damper
    else:
        act = '<motor joint="j" gear="1"/>'
        damping = p["friction_viscous"]
    xml = PENDULUM.format(integrator=integrator, armature=p["armature"], damping=damping, fl=p["friction_base"],
                          solref=" ".join(map(str, SOLREF_FRICTION)), solimp=" ".join(map(str, SOLIMP_FRICTION)),
                          actuator=act)
    return mujoco.MjModel.from_xml_string(xml)


def test_firmware_law_and_motor_follow_bams_equations():
    s = servo(kp_fw=400, vin=6.0)
    kt, R, eg = s.p["kt"], s.p["R"], s.error_gain
    assert eg == pytest.approx((4096 / (2 * np.pi)) / (256 * 885))
    target, q, dq = np.array([[0.3, -0.01, 2.0]]), np.zeros((1, 3)), np.array([[0.0, 1.5, -3.0]])
    torque, duty = s.torque(np, target, q, dq, 6.0, 400)
    want_duty = np.clip(target * 400 * eg, -1, 1)
    assert duty == pytest.approx(want_duty)
    assert torque == pytest.approx(kt * 6.0 * want_duty / R - kt * kt * dq / R)
    assert duty[0, 0] == pytest.approx(0.3 * 400 * eg)                     # small error: proportional
    assert duty[0, 2] == 1.0                                                 # large error: saturated
    assert s.stiffness() == pytest.approx(kt * 6.0 * 400 * eg / R)
    assert s.stall() == pytest.approx(kt * 6.0 / R)


def test_feetech_hd1910_follows_feetechs_firmware_law_and_fit():
    """ftservo-bam's HD1910Actuator: duty = clip(0.163 x P x error, +-0.97); its m6 fit gives 1.37 N m of stall at
    7.4 V and a back-EMF damping kt^2/R of 0.107 N m s/rad (2.2x the XL330's)."""
    s = servo("hd1910/m6", kp_fw=5, vin=7.4)
    assert (s.error_gain, s.max_pwm) == (0.163, 0.97)
    assert servo("hd1910/m6").kp_fw == 32                                    # BAM's default P register
    target, q, dq = np.array([[0.1, 2.0, -2.0]]), np.zeros((1, 3)), np.zeros((1, 3))
    _, duty = s.torque(np, target, q, dq, 7.4, 5)
    assert duty[0] == pytest.approx([0.1 * 5 * 0.163, 0.97, -0.97])
    assert s.stall() == pytest.approx(1.366, abs=0.002)
    assert s.p["kt"] ** 2 / s.p["R"] == pytest.approx(0.1074, abs=0.0005)
    assert s.stiffness() == pytest.approx(1.148, abs=0.002)                 # P = 5: about the XL330's at 400


def test_friction_budget_matches_bams_terms():
    m1 = servo("xl330/m1")
    tau_m, tau_e, dq = np.array([0.2, -0.1]), np.array([-0.05, 0.3]), np.array([0.0, 0.5])
    assert m1.friction_budget(np, tau_m, tau_e, dq) == pytest.approx([m1.p["friction_base"]] * 2)

    m4 = servo("xl330/m4")
    p = m4.p
    s = np.exp(-np.abs(dq / p["dtheta_stribeck"]) ** p["alpha"])
    g = np.abs(tau_e - tau_m)
    want = (p["friction_base"] + s * p["friction_stribeck"] + p["load_friction_base"] * g
            + s * p["load_friction_stribeck"] * g)
    assert m4.friction_budget(np, tau_m, tau_e, dq) == pytest.approx(want)

    m6 = servo("xl330/m6")
    p = m6.p
    s = np.exp(-np.abs(dq / p["dtheta_stribeck"]) ** p["alpha"])
    drive = np.abs(tau_m) > np.abs(tau_e)
    want = (p["friction_base"] + s * p["friction_stribeck"]
            + np.abs(tau_e * p["load_friction_external"] - tau_m * p["load_friction_motor"])
            + s * np.abs(tau_e * p["load_friction_external_stribeck"] - tau_m * p["load_friction_motor_stribeck"])
            + s * np.where(drive, p["load_friction_external_quad"] * tau_e ** 2,
                           p["load_friction_motor_quad"] * tau_m ** 2))
    assert m6.friction_budget(np, tau_m, tau_e, dq) == pytest.approx(want)


def test_friction_budget_runs_on_torch_as_on_numpy():
    torch = pytest.importorskip("torch")
    m6 = servo("xl330/m6")
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(0, 0.2, (3, 4, 5))
    want = m6.friction_budget(np, a, b, c)
    got = m6.friction_budget(torch, *(torch.as_tensor(x) for x in (a, b, c)))
    assert got.numpy() == pytest.approx(want)
    tq, _ = m6.torque(torch, torch.as_tensor(a), torch.as_tensor(b), torch.as_tensor(c), 6.0, 400.0)
    assert tq.numpy() == pytest.approx(m6.torque(np, a, b, c, 6.0, 400.0)[0])


@pytest.mark.parametrize("move", [0.4, 2.0])                    # within the linear range, and saturated
def test_m1_is_the_mujoco_servo_it_reduces_to(move):
    """BAM's m1 (constant friction, no load terms) is a position servo with a torque clamp, the back-EMF as
    joint damping: both must swing the pendulum the same way."""
    bam = servo("xl330/m1", vin=6.0)
    mb, mn = pendulum(bam), pendulum(bam, native=True)
    db, dn = mujoco.MjData(mb), mujoco.MjData(mn)
    dn.ctrl[:] = move
    qb, qn = [], []
    for _ in range(400):
        bam_step_cpu(bam, mb, db, np.array([move]), [0], [0], bam.vin, bam.kp_fw, 1.0)
        mujoco.mj_step(mn, dn)
        qb.append(db.qpos[0]), qn.append(dn.qpos[0])
    qb, qn = np.array(qb), np.array(qn)
    assert np.abs(qb - qn).max() < 0.01 * move + 1e-3
    assert abs(qb[-1]) > 0.3 * move                              # it actually swung up (the arm hangs sideways)


def test_m6_loaded_servo_holds_with_more_friction_than_its_base():
    """Gravity on the arm loads the gearbox: m6's budget must grow with the load it carries."""
    bam = servo("xl330/m6", vin=6.0)
    m = pendulum(bam)
    d = mujoco.MjData(m)
    for _ in range(1000):
        bam_step_cpu(bam, m, d, np.array([0.0]), [0], [0], bam.vin, bam.kp_fw, 1.0)
    load = 0.15 * 9.81 * 0.05                                     # the arm's weight at its centre
    held = abs(d.qfrc_actuator[0])
    assert 0.3 * load < held < load                              # the gearbox's friction holds the rest
    assert held + m.dof_frictionloss[0] > 0.98 * load
    assert m.dof_frictionloss[0] > bam.p["friction_base"] + 0.05 * load
    assert abs(d.qvel[0]) < 1e-2


def test_robot_with_bam_servos_stands(snappy):
    from robogym.robot import load_robot
    from robogym.sim import BatchSim

    robot = load_robot(snappy, n_variants=2)
    assert robot.bam is not None and robot.model.actuator_biastype[0] == mujoco.mjtBias.mjBIAS_NONE
    assert robot.stall_nm[0] == pytest.approx(robot.manifest["servo"]["stall_nm"])    # the manifest's output-side stall wins
    sim = BatchSim(robot, 2)
    for _ in range(25):
        sim.step(np.tile(robot.home, (2, 1)))
    assert (sim.foot_contact.sum(1) >= 3).all()
    assert np.abs(sim.joint_pos - robot.home).max() < 0.15
    sim.close()
