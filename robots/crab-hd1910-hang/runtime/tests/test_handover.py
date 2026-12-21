"""Controller interlocks and staged observations, without training artifacts."""
from types import SimpleNamespace
import time

import numpy as np
import pytest

from test_runtime import ROBOT, Safety, rig
from grasp import CENTER, TRAVEL, Handover, TASK, solve_tip
from neutral import Landing, Turn, identify, landing_start, landing_toe_lift


def metadata():
    home = np.asarray(ROBOT["home"]).copy()
    f = ROBOT["joints"].index("RF_J4_joint")
    offer = home.copy()
    offer[f] = .6
    def key(at, q):
        return dict(at=at,pose=q.tolist())
    return dict(task=TASK, model_hash=ROBOT["model_hash"], stages=["offer","grip"],
                joints=ROBOT["joints"], home=home.tolist(), walk_after_s=2.8,
                stage_keys=dict(offer=[key(1.,offer)],grip=[key(.35,home),key(1.3,home),key(2.4,home)]))


def active(meta=None):
    _, _, ctl = rig(safety=Safety(stagger_s=0,write_gap_s=0))
    ctl.torque_on()
    h = Handover(metadata() if meta is None else meta)
    owner = h.owner = object()
    ctl.policy = SimpleNamespace(hand=h,task=TASK,steered=True,name="block",moves=[],
                                 command_scale=np.ones(3),style=None,home=h.home,reference_s=0.,
                                 blocks=["joint_pos_minus_reference","stage_index_and_time"])
    ctl.st.mode = "policy"
    ctl.st.ok = np.ones(ctl.n,bool)
    ctl.st.q = ctl.st.target = h.offer.copy()
    ctl.return_pose = "down"
    ctl.heartbeat(owner)
    return ctl,h,owner


def advance(h,n,moving=False):
    for _ in range(n):
        h.advance(.02,h.reference.copy(),True,moving)


def test_no_auto_close_no_auto_lift_and_separate_return():
    ctl,h,owner = active()
    def ask(action):
        return ctl.grasp_action(action,owner)
    assert ask("grip") != "grip"
    advance(h,500)
    assert h.phase=="ready" and h.target(np.zeros(ctl.n))[h.finger] == .6
    assert ask("lift") != "lift"
    ctl.set_command(1,1,1,owner,[1]*4)
    assert not ctl.command.any() and not h.speed.any()
    ctl.st.ok[h.finger] = False
    assert ask("grip") != "grip"
    ctl.st.ok[:] = True
    assert ask("grip") == "grip"
    advance(h,500)
    assert h.phase=="gripped" and h.stage_time==1.3
    obs=ctl._observe(ctl.policy,h.reference,np.zeros(22),np.zeros(3),np.zeros(3))
    np.testing.assert_allclose(obs,np.r_[np.zeros(22),1.,1.3/3])
    assert ask("lift")=="lift"
    advance(h,100)
    assert h.phase=="carry" and ask("open")!="open"
    ctl.set_command(.3,0,0,owner,[1,1,1,1])
    advance(h,200,True)
    assert ctl.command[0]==.3 and np.all((0 < h.offset) & (h.offset <= 1))
    np.testing.assert_allclose(h.reference[h.arm],solve_tip(CENTER+TRAVEL*h.offset))
    assert ask("present")!="present"
    ctl.set_command(0,0,0,owner)
    fixed=h.offset.copy()
    advance(h,60)
    np.testing.assert_allclose(h.offset,fixed)
    assert ask("center")=="center"
    advance(h,90)
    assert not h.offset.any()
    assert ask("present")=="present"
    advance(h,200)
    assert h.phase=="presented" and ask("finish")!="finish"
    assert ask("open")=="open"
    advance(h,200)
    assert h.phase=="open" and ask("finish")=="finish"
    assert ctl.st.mode=="blend" and ctl.st.note=="returning down"


@pytest.mark.parametrize("axis",range(4))
@pytest.mark.parametrize("sign",(-1,1))
def test_arm_axes_reach_both_ends_release_and_reverse(axis,sign):
    ctl,h,owner = active()
    h.phase = "carry"
    h.reference = h.carry.copy()
    direction = np.eye(4)[axis]*sign
    ctl.set_command(0,0,0,owner,direction)
    for _ in range(40):
        before = h.reference[h.arm].copy()
        advance(h,1)
        assert abs(h.reference[h.arm]-before).max() <= .056001
        # A network steering correction must not move the grip centre.
        np.testing.assert_array_equal(h.target(h.reference+.2)[h.arm],h.reference[h.arm])
    np.testing.assert_allclose(h.offset, direction)
    np.testing.assert_allclose(h.reference[h.arm],solve_tip(CENTER+TRAVEL*direction))
    ctl.set_command(0,0,0,owner)
    advance(h,12)
    np.testing.assert_array_equal(h.offset,direction)
    ctl.set_command(0,0,0,owner,-direction)
    advance(h,1)
    assert abs(h.offset[axis])<1.


def test_center_from_combined_inputs_and_no_axis_coupling():
    ctl,h,owner = active()
    h.phase = "carry"
    h.reference = h.carry.copy()
    ctl.set_command(0,0,0,owner,[1,0,0,0])
    advance(h,35)
    ctl.set_command(0,0,0,owner,[0,-1,0,0])
    advance(h,10)
    assert h.offset[0]==1 and h.offset[1]<-.1
    for direction in ([1,1,1,1],[-1,1,-1,1],[-1,-1,1,-1]):
        ctl.set_command(0,0,0,owner,direction)
        advance(h,70)
        ctl.set_command(0,0,0,owner)
        advance(h,25)
        assert ctl.grasp_action("center",owner)=="center"
        assert "present" not in h.actions
        advance(h,80)
        assert not h.centering and not h.offset.any()
        np.testing.assert_allclose(h.reference[h.arm],h.carry[h.arm])


def test_offer_needs_actual_finger_open_and_servo_data():
    ctl,h,owner = active()
    for _ in range(120):
        h.advance(.02,h.home,True,False)
    assert not h.actions
    h.advance(.02,h.offer,False,False)
    assert not h.actions
    h.advance(.02,h.offer,True,False)
    assert h.phase=="ready"
    assert ctl.grasp_action("grip",object())!="grip"
    assert "handover" in ctl.pose("home")
    assert "handover" in ctl.plan_move("sitdown")
    ctl.release(object())
    assert ctl.hand is h
    ctl.release(owner)
    assert ctl.st.mode=="hold" and ctl.hand is None and ctl.safety.torque_limit==300


def test_handover_log_distinguishes_offer_grip_and_interrupted_hold():
    ctl, hand, owner = active()
    events = []
    ctl.power_log = SimpleNamespace(mark=lambda event, **fields: events.append((event, fields)))
    ctl.st.mode = "blend"
    ctl._record(10.0)
    ctl.st.mode = "policy"
    hand.phase = "ready"
    ctl._record(10.02)
    ctl._record(10.04)
    assert ctl.grasp_action("grip", owner) == "grip"
    assert ctl.grasp_action("lift", owner) != "lift"
    ctl._record(10.06)
    ctl.release(owner)
    ctl._record(10.08)
    phases = [(fields["prior_phase"], fields["phase"], fields["sampled_at_s"])
              for event, fields in events if event == "handover_phase"]
    assert phases == [(None, "preparing", 10.0), ("preparing", "ready", 10.02),
                      ("ready", "closing", 10.06), ("closing", "held", 10.08)]
    assert [fields for event, fields in events if event == "handover_action"] == [
        {"action": "grip", "phase": "ready"}]


def test_arm_is_owner_only_and_cannot_survive_a_stale_link():
    ctl,h,owner = active()
    h.phase="carry"
    ctl.set_command(1,0,0,owner,[0,0,1,0])
    ctl.set_command(0,0,0,object(),[1,0,0,0])
    assert ctl.command[0]==1 and h.speed[2]==1
    ctl.set_command(0,0,0,owner,[float("nan"),1,2,3])
    assert not h.speed.any()
    ctl.set_command(1,0,0,owner,[1,0,0,0])
    ctl.last_msg = time.monotonic()-.6
    ctl.heartbeat(object())
    ctl._step(time.monotonic())
    assert not ctl.command.any() and ctl.hand is None and ctl.st.mode=="hold"


@pytest.mark.parametrize("interrupt", ["socket", "hold", "fault"])
def test_interrupted_carry_keeps_jaw_preload_and_blocks_motion(interrupt):
    from grasp import CARRY_GAP
    ctl, h, owner = active()
    h.phase = "carry"
    ctl.st.q[h.finger] = .3
    ctl.st.target = ctl.st.q.copy()
    ctl.st.target[h.finger] -= CARRY_GAP
    jaw = ctl.st.target[h.finger]
    if interrupt == "socket":
        ctl.release(owner)
    elif interrupt == "hold":
        ctl.hold()
    else:
        ctl.st.ok[h.finger] = False
        ctl._freeze("invalid feedback")
    assert ctl.st.mode == "hold" and ctl.policy is None and not ctl.command.any()
    assert ctl.safety.torque_limit == 300
    assert ctl.goal[h.finger] == pytest.approx(jaw)
    assert ctl.snapshot()["handover"]["phase"] == "held"
    assert "open the held claw" in ctl.plan_move("sitdown")
    ctl.hold()
    assert ctl.goal[h.finger] == pytest.approx(jaw)
    ctl.lower()
    assert ctl.snapshot()["handover"] is None


def test_confirmed_held_release_after_reconnect_moves_only_the_jaw():
    ctl, h, owner = active()
    h.phase = "carry"
    ctl.st.target = ctl.st.q.copy()
    ctl.st.q[h.finger], ctl.st.target[h.finger] = .3, .28
    ctl.release(owner)
    finger = h.finger
    other = np.arange(ctl.n) != finger
    held = ctl.st.target.copy()
    ctl.s.read_state = lambda **kwargs: (ctl.s.to_raw(ctl.st.target), np.ones(ctl.n, bool))
    client = object()
    assert ctl.grasp_action("release_held", client) != "release_held"
    assert ctl.grasp_action("release_held", client, confirmed=True) == "release_held"
    ctl._step(time.monotonic())
    assert ctl.st.target[finger] == pytest.approx(held[finger] + ctl.dt)
    ctl.release(client)
    jaw = ctl.st.target[finger]
    ctl._step(time.monotonic())
    assert ctl.st.target[finger] == jaw and ctl.snapshot()["handover"]["phase"] == "held"
    assert ctl.grasp_action("release_held", client, confirmed=True) == "release_held"
    for _ in range(60):
        ctl._step(time.monotonic())
    np.testing.assert_array_equal(ctl.st.target[other], held[other])
    assert ctl.st.target[finger] == pytest.approx(h.offer[finger])
    assert ctl.st.mode == "hold" and ctl.snapshot()["handover"] is None


def test_obstructed_finger_limits_squeeze_and_opens_from_measured_angle():
    from grasp import CLOSE_GAP
    _,h,_ = active()
    h.phase = "gripped"
    q = h.shut.copy()
    q[h.finger] = .16
    h.advance(.02,q,True,False)
    assert h.target(h.shut.copy())[h.finger] == pytest.approx(.16-CLOSE_GAP)
    assert h.target(h.offer.copy())[h.finger] == .6
    assert h.request("open")
    for _ in range(32):
        h.advance(.02,q,True,False)
        assert h.target(h.shut.copy())[h.finger] >= q[h.finger]
    assert h.reference[h.finger] == pytest.approx(.6)


@pytest.mark.parametrize("phase", ["lifting","carry","presenting","presented"])
def test_long_step_keeps_the_grip_bounded_until_open(phase):
    from grasp import CARRY_GAP
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    if phase == "lifting":
        h.phase = "gripped"
        assert h.request("lift")
    elif phase == "presenting":
        h.phase, h.idle = "carry", .5
        assert h.request("present")
    else:
        h.phase = phase
    q = h.shut.copy()
    q[h.finger] = .08
    h.advance(.02,q,True,False)
    assert h.target(h.shut.copy())[h.finger] == pytest.approx(.08-CARRY_GAP)
    assert h.target(h.offer.copy())[h.finger] == pytest.approx(.08-CARRY_GAP)
    # Missing feedback must not cause another increment of closure.
    h.advance(.02,h.shut,False,False)
    assert h.target(h.shut.copy())[h.finger] == pytest.approx(.08-CARRY_GAP)
    if phase=="presented":
        assert h.request("open")
        for _ in range(32):
            h.advance(.02,q,True,False)
            assert h.target(h.shut.copy())[h.finger] >= q[h.finger]
        assert h.reference[h.finger] == pytest.approx(.6)


def test_long_step_grip_ignores_network_and_tracks_the_prop():
    from grasp import CARRY_GAP, CLOSE_GAP
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    assert CARRY_GAP == pytest.approx(19*2*np.pi/4096)
    h.phase = "gripped"
    q = h.shut.copy()
    q[h.finger] = .448
    h.advance(.02,q,True,False)
    initial = .448-CLOSE_GAP
    assert h.target(h.offer.copy())[h.finger] == pytest.approx(initial)
    assert h.request("lift")
    h.advance(.02,h.shut,False,False)
    assert h.target(h.offer.copy())[h.finger] == pytest.approx(initial)
    h.phase = "carry"
    for angle in (.448,.444,.446,.060,.019):
        q[h.finger] = angle
        h.advance(.02,q,True,True)
        for network in (-1.,0.,1.55):
            external = q.copy()
            external[h.finger] = network
            assert h.target(external)[h.finger] == pytest.approx(max(0.,angle-CARRY_GAP))


def test_long_step_initial_close_uses_handover_ramp_even_on_network_extremes():
    from grasp import CLOSE_GAP
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    h.reference = h.offer.copy()
    h.phase = "ready"
    assert h.request("grip")
    h.advance(.02,h.shut,False,False)
    assert h.target(h.shut.copy())[h.finger] == .6
    q = h.offer.copy()
    for _ in range(55):
        h.advance(.02,q,True,False)
        goal = max(h.reference[h.finger], q[h.finger]-CLOSE_GAP)
        assert h.target(h.shut.copy())[h.finger] == pytest.approx(goal)
        assert h.target(h.offer.copy())[h.finger] == pytest.approx(goal)
        q[h.finger] = max(.448,goal)
    assert h.phase == "gripped"


def test_long_step_respects_empty_claw():
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    h.phase = "gripped"
    h.advance(.02,h.shut,True,False)
    assert h.target(h.offer.copy())[h.finger] == 0.
    assert h.request("lift")
    h.advance(.02,h.shut,True,False)
    assert h.target(h.shut.copy())[h.finger] == 0.


@pytest.mark.parametrize("opening,inside",[(.06,-.015),(.155,0.),(.212,.009),(.25,.015),(.448,.015)])
def test_wide_grip_limits_only_inward_reach_and_latches_once(opening,inside):
    from grasp import CENTER, TRAVEL
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    h.phase = "gripped"
    h.reference = h.shut.copy()
    assert h.request("lift")
    q = h.shut.copy()
    q[h.finger] = opening
    for _ in range(80):
        h.advance(.02,q,True,False)
    assert h.phase == "carry"
    h.speed[0] = -1.
    q[h.finger] = .45 if opening < .25 else .06
    for _ in range(60):
        h.advance(.02,q,True,True)
    assert (CENTER + TRAVEL*h.offset)[0] == pytest.approx(inside)
    h.speed[0] = 1.
    for _ in range(75):
        h.advance(.02,q,True,True)
    assert (CENTER + TRAVEL*h.offset)[0] == pytest.approx(.085)
    assert h.request("center")
    for _ in range(40):
        h.advance(.02,q,True,False)
    np.testing.assert_array_equal(h.offset,0.)


@pytest.mark.parametrize("task,sign,angle",[(TASK,1,.45),("grasp-block-stride",1,.82),
                                            ("grasp-block-stride",-1,-.45)])
def test_rotation_keeps_grip_near_centre_and_respects_cable_limits(task, sign, angle):
    from grasp import ARM_LO, ARM_HI, grip_target
    h = Handover(dict(metadata(),task=task))
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.speed[3] = sign
    for _ in range(70):
        q = h.reference.copy()
        q[h.hip] = .22
        h.advance(.02,q,True,False)
        assert np.max(np.abs(h.reference[h.arm] - q[h.arm])) <= 2.8*.02 + 1e-8
        assert ARM_LO[1] <= h.reference[h.arm[1]] <= ARM_HI[1]
    np.testing.assert_allclose(TRAVEL*h.offset,[0.,0.,0.,angle])
    goal = grip_target(h.offset)
    assert np.linalg.norm(goal[:3]-CENTER[:3]) <= .007
    expected = solve_tip(goal, extended=angle > .45)
    np.testing.assert_allclose(h.reference[h.arm], expected)
    assert h.request("center")
    advance(h,65)
    np.testing.assert_allclose(h.reference[h.arm],solve_tip(CENTER))


def test_clockwise_waits_for_hip_and_never_uses_stale_clearance():
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.speed[3] = 1.
    q = h.reference.copy()
    q[h.hip] = .68
    for _ in range(60):
        h.advance(.02,q,True,True)
    assert .66 <= h.reference[h.arm[0]] < .67
    assert h.target(q.copy())[h.hip] < .52
    q[h.hip] = .37
    h.advance(.02,q,True,True)
    assert h.reference[h.arm[0]] < .66
    paused = h.reference.copy()
    for _ in range(15):
        h.advance(.02,q,False,True)
    np.testing.assert_array_equal(paused,h.reference)
    h.speed[3] = -1.
    h.advance(.02,q,False,True)
    assert h.reference[h.arm[0]] > paused[h.arm[0]]


def test_hip_stays_clear_during_handback_from_extended_rotation():
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.speed[3] = 1.
    q = h.reference.copy()
    q[h.hip] = .22
    for _ in range(60):
        h.advance(.02,q,True,False)
    h.speed[:] = 0.
    advance(h,25)
    assert h.request("present")
    want = q.copy()
    h.shut[h.hip] = want[h.hip] = .68
    for _ in range(35):
        h.advance(.02,h.source,True,False)
    assert h.target(want)[h.hip] < .39


@pytest.mark.parametrize("depth",[0.,-1.])
def test_clockwise_reaches_45_degrees_and_reverses_without_drift(depth):
    from grasp import CARRY_GAP, FREE_ARM, grip_target
    h = Handover(dict(metadata(),task="grasp-block-stride"))
    h.phase = "carry"
    h.reference = h.carry.copy()
    def move(speed, frames):
        h.speed[:] = speed
        for _ in range(frames):
            q = h.reference.copy()
            q[h.finger], q[h.hip] = .213,.20
            h.advance(.02,q,True,False)
            want = h.target(q+.5)
            assert want[h.finger] == pytest.approx(.213 - CARRY_GAP)
            np.testing.assert_array_equal(want[h.free],FREE_ARM)
    move([0,0,depth,0],60)
    base = grip_target(h.offset)
    move([0,0,0,1.],80)
    stop = h.reference.copy()
    extended = grip_target(h.offset)
    assert np.degrees(extended[3]-base[3]) >= 45.
    assert np.linalg.norm(extended[:3]-base[:3]) < .010
    move([0,0,0,0],30)
    np.testing.assert_array_equal(h.reference,stop)
    assert h.request("center")
    move([0,0,0,0],80)
    np.testing.assert_allclose(h.reference[h.arm],solve_tip(CENTER))


def test_loaded_foot_path_is_explicit_and_never_steers_the_jaw_or_bypasses_hip_clearance():
    from grasp import CARRY_GAP, clear_hip
    meta = dict(metadata(), task="grasp-block-stride")
    unmodified = Handover(meta)
    assert unmodified.step is None
    with pytest.raises(ValueError,match="unsupported carry step"):
        Handover(dict(meta,carry_step="unknown"))
    with pytest.raises(ValueError,match="unsupported carry step"):
        Handover(dict(metadata(),carry_step="alternating-v1"))
    h = Handover(dict(meta,carry_step="alternating-v1"))
    np.testing.assert_array_equal(h.home,unmodified.home)
    np.testing.assert_array_equal(h.shut,unmodified.shut)
    for ids,side,_,middle in h.step.axes:
        np.testing.assert_allclose(h.carry[ids]-unmodified.carry[ids],side*h.step.stance if middle else 0.)
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.yaw = .25
    h.finger_angle = .213
    h.finger_valid = True
    h.leg_gain = 1.
    h.reference[h.hip] = .55
    def frame(command):
        want = h.target(h.reference+.2,command=np.array(command,dtype=float))
        assert want[h.finger] == pytest.approx(.213 - CARRY_GAP)
        assert want[h.hip] <= clear_hip(h.yaw)
        np.testing.assert_array_equal(want[h.arm],h.reference[h.arm])
        np.testing.assert_array_equal(want[h.free],h.reference[h.free])
        return want
    idle = frame([0,0,0])
    np.testing.assert_array_equal(h.target(h.reference.copy()),idle)
    assert h.step.mix == 0.
    for direction in ([.5,0,0],[0.,0.,-.5],[-.5,0,0]):
        for _ in range(35):
            moving = frame(direction)
        assert not np.allclose(moving[h.legs],idle[h.legs])
    for _ in range(18):
        stopped = frame([0,0,0])
    np.testing.assert_array_equal(stopped,idle)
    assert h.step.mix == h.step.trim == 0.
    assert not h.step.steer.any()


@pytest.mark.parametrize("old,new,changes_middle", [
    ("alternating-v1","alternating-v2",False),
    ("alternating-v2","alternating-v3",True),
])
def test_eased_carry_profile_is_opt_in_and_changes_only_forward_targets(old,new,changes_middle):
    meta = dict(metadata(), task="grasp-block-stride")
    with pytest.raises(ValueError, match="requires the lowered carry rotation"):
        Handover(dict(meta, carry_step=new))

    def profile(version):
        h = Handover(dict(meta, carry_step=version, carry_rotation="lowered"))
        h.step.side_heading_gain = 0.  # Compare the forward stroke with identical steering.
        h.phase = "carry"
        h.reference = h.carry.copy()
        h.finger_angle = .23
        h.finger_valid = True
        return h

    for command in ((0., 0., 0.), (-.5, 0., 0.), (0., .5, 0.), (0., 0., -.5), (.5, 0., 0.)):
        original, revised = profile(old), profile(new)
        changed = set()
        for _ in range(30):
            a, b = [h.target(h.reference.copy(), command=np.asarray(command)) for h in (original, revised)]
            changed.update(np.flatnonzero(a != b))
        if command[0] > 0.:
            expected = {i for ids, _, _, middle in revised.step.axes if middle == changes_middle for i in ids}
            assert changed and changed <= expected
        else:
            assert not changed


@pytest.mark.parametrize("command,correction_sign", [
    ((0., .5, 0.), 1), ((0., -.5, 0.), -1), ((.4, .5, 0.), 0), ((0., .5, -.4), 0),
])
def test_eased_carry_compensates_pure_sidestep_heading(command, correction_sign):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    baseline = Handover(dict(meta, carry_step="alternating-v1"))
    revised = Handover(dict(meta, carry_step="alternating-v2"))
    for hand in (baseline, revised):
        hand.phase = "carry"
        hand.reference = hand.carry.copy()
        for _ in range(10):
            target = hand.target(hand.reference.copy(), command=np.asarray(command))
        np.testing.assert_array_equal(target[hand.arm], hand.reference[hand.arm])
    assert np.sign(revised.step.steer[2] - baseline.step.steer[2]) == correction_sign


@pytest.mark.parametrize("command,expected", [
    ((.4, .35, 0.), True), ((.4, -.35, 0.), True), ((-.4, .35, 0.), False),
    ((0., .5, 0.), False), ((.5, 0., 0.), False), ((0., 0., 0.), False), ((.6, .48, 0.), False),
])
def test_eased_carry_curves_only_planted_middle_toes_during_moderate_forward_diagonals(command, expected):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_step="alternating-v2")
    straight, curved = Handover(meta), Handover(meta)
    straight.step.diagonal_curve_gain = 0.
    for hand in (straight, curved):
        hand.phase = "carry"
        hand.reference = hand.carry.copy()
    changed = False
    for _ in range(40):
        a, b = [h.target(h.reference.copy(), command=np.asarray(command)) for h in (straight, curved)]
        different = set(np.flatnonzero(a != b))
        planted = {i for ids, _, pair, middle in curved.step.axes
                   if middle and pair*np.cos(curved.step.phase) < 0. for i in ids}
        assert different <= planted
        changed |= bool(different)
    assert changed == expected


def test_eased_carry_cadence_waits_for_sustained_knee_error_and_fades_back():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    step = Handover(dict(meta, carry_step="alternating-v2")).step
    original = Handover(dict(meta, carry_step="alternating-v1")).step
    q = np.zeros(22)
    target = np.zeros_like(q)
    valid = np.ones(22,bool)
    diagonal = np.array([.6,.48,0.])
    target[step.middle_knees] = .20
    for _ in range(40):
        step.update_cadence(diagonal,q,target,valid,.02)
    assert step.cadence_mix == 0.

    for _ in range(75):
        step.update_cadence(diagonal,q,target,valid,.02)
        original.update_cadence(diagonal,q,target,valid,.02)
    assert step.cadence_mix == 1. and original.cadence_mix == 0.
    step.update_cadence(diagonal,q,q,valid,.02)
    assert step.cadence_mix == 1.

    valid[step.middle_knees[0]] = False
    for _ in range(24):
        step.update_cadence(diagonal,q,target,valid,.02)
    assert step.cadence_mix == 0. and not step.ease_cadence

    valid[:] = True
    target[step.middle_knees] = .09
    for _ in range(120):
        step.update_cadence(diagonal,q,target,valid,.02)
    assert step.cadence_mix == 0.


def test_sidestep_adaptation_needs_recent_sustained_knee_error():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    step = Handover(dict(meta, carry_step="alternating-v7")).step
    q, target = np.zeros(22), np.zeros(22)
    valid = np.ones(22, bool)
    lateral = np.array([0., .55, 0.])
    target[step.middle_knees] = .06
    for _ in range(100):
        step.update_cadence(lateral, q, target, valid, .02)
    assert not step.ease_side_stroke and step.side_tracking_mix == 0.

    step.update_cadence(np.zeros(3), q, target, valid, .02)
    target[step.middle_knees] = [.025,.07]
    for _ in range(40):
        step.update_cadence(lateral, q, target, valid, .02)
    assert not step.ease_side_stroke
    for _ in range(40):
        step.update_cadence(lateral, q, target, valid, .02)
    assert step.ease_side_stroke and step.side_tracking_mix == 1.
    step.update_cadence(-lateral, q, q, valid, .02)
    assert step.ease_side_stroke and step.side_tracking_mix == 1.
    valid[step.middle_knees[0]] = False
    for _ in range(24):
        step.update_cadence(lateral, q, target, valid, .02)
    assert not step.ease_side_stroke and step.side_tracking_mix == 0.


@pytest.mark.parametrize(("command","phase_offset"), [
    ((0., .05, 0.), -1.2), ((0., -.05, 0.), -1.2),
    ((.05, 0., 0.), 0.), ((.03, .04, 0.), 0.), ((0., .03, -.02), 0.),
])
def test_carry_sidestep_entry_sets_phase_only_at_the_start(command, phase_offset):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    previous = Handover(dict(meta, carry_step="alternating-v7"))
    changed = Handover(dict(meta, carry_step="alternating-v8"))
    drive = np.asarray(command)
    for hand in (previous, changed):
        hand.step.apply(hand.carry.copy(), hand.carry, drive, 0., .02)
    assert changed.step.phase - previous.step.phase == pytest.approx(phase_offset)
    for hand in (previous, changed):
        hand.step.apply(hand.carry.copy(), hand.carry, drive, 0., .02)
    assert changed.step.phase - previous.step.phase == pytest.approx(phase_offset)


@pytest.mark.parametrize("command", [(1., 0., 0.), (.5, 0., 0.), (0., .6, 0.), (-1., 0., 0.), (0., 0., 1.)])
def test_split_rear_push_changes_only_the_rear_targets_at_strong_forward_input(command):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    steps = [Handover(dict(meta, carry_step=profile)) for profile in ("alternating-v8", "alternating-v9")]
    frames = []
    for hand in steps:
        frames.append([])
        for stick in [np.asarray(command)]*100 + [np.zeros(3)]*20:
            target = hand.carry.copy()
            hand.step.apply(target, hand.carry, stick, 0., .02)
            frames[-1].append(target)
    before, after = np.asarray(frames)
    rear = [j for ids, _, _, middle in steps[0].step.axes if not middle for j in ids]
    other = [j for j in range(len(steps[0].carry)) if j not in rear]
    np.testing.assert_array_equal(before[:, other], after[:, other])
    np.testing.assert_array_equal(before[-1], after[-1])
    if command[0] == 1.:
        assert np.max(abs(before[:, rear] - after[:, rear])) > .01
    else:
        np.testing.assert_array_equal(before, after)


def test_longer_forward_stance_changes_only_fast_forward_carry():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")

    def replay(profile, command):
        hand = Handover(dict(meta, carry_step=profile))
        hand.phase = "carry"
        hand.reference = hand.carry.copy()
        hand.yaw = .25
        hand.finger_angle = .23
        hand.finger_valid = True
        hand.leg_gain = 1.
        commands = [command]*90 + [(0.,0.,0.)]*20
        return hand, np.array([hand.target(hand.reference+.2, command=np.array(value)) for value in commands])

    for direction in ((.5,0.,0.), (-1.,0.,0.), (0.,1.,0.), (0.,0.,1.), (.75,.55,0.)):
        _, before = replay("alternating-v2", direction)
        _, after = replay("alternating-v4", direction)
        np.testing.assert_array_equal(before, after)

    hand, after = replay("alternating-v4", (1.,0.,0.))
    _, before = replay("alternating-v2", (1.,0.,0.))
    assert not np.allclose(before[:90,hand.legs], after[:90,hand.legs])
    np.testing.assert_array_equal(before[:,hand.arm + hand.free + [hand.finger]], after[:,hand.arm + hand.free + [hand.finger]])
    np.testing.assert_array_equal(before[-1], after[-1])

    forward = np.array([1.,0.,0.])
    stop = np.zeros(3)
    for _ in range(10):
        hand.target(hand.reference+.2, command=forward)
    assert hand.step.forward_stance_mix == pytest.approx(1.)
    hand.target(hand.reference+.2, command=stop)
    assert hand.step.forward_stance_mix == pytest.approx(1.-.02/.18)
    for _ in range(10):
        hand.target(hand.reference+.2, command=stop)
    assert hand.step.forward_stance_mix == 0.


def test_rear_side_ik_leaves_other_joints_and_forward_motion_unchanged():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")

    def replay(profile, command):
        hand = Handover(dict(meta, carry_step=profile))
        hand.phase = "carry"
        hand.reference = hand.carry.copy()
        hand.yaw = .25
        hand.finger_angle = .23
        hand.finger_valid = True
        hand.leg_gain = 1.
        commands = [command]*80 + [(0.,0.,0.)]*20
        return hand, np.array([hand.target(hand.reference+.2, command=np.array(value)) for value in commands])

    for direction in ((1.,0.,0.), (-.6,0.,0.), (0.,0.,.6), (.6,.5,0.)):
        _, before = replay("alternating-v4", direction)
        _, after = replay("alternating-v5", direction)
        np.testing.assert_array_equal(before, after)

    for direction in ((0.,.55,0.), (0.,-.55,0.)):
        hand, after = replay("alternating-v5", direction)
        _, before = replay("alternating-v4", direction)
        rear = [i for ids,_,_,middle in hand.step.axes if not middle for i in ids]
        unchanged = list(set(range(len(hand.home)))-set(rear))
        np.testing.assert_array_equal(before[:,unchanged], after[:,unchanged])
        assert not np.allclose(before[:80,rear], after[:80,rear])
        np.testing.assert_array_equal(before[-1], after[-1])


def test_longer_side_stance_leaves_forward_and_diagonal_targets_unchanged():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")

    def replay(profile, direction):
        hand = Handover(dict(meta, carry_step=profile))
        hand.phase = "carry"
        hand.reference = hand.carry.copy()
        hand.yaw = .25
        hand.finger_angle = .23
        hand.finger_valid = True
        hand.leg_gain = 1.
        commands = [direction]*80 + [(0.,0.,0.)]*20
        return hand, np.array([hand.target(hand.reference+.2, command=np.array(value)) for value in commands])

    for direction in ((1.,0.,0.), (-.6,0.,0.), (0.,0.,.6), (.6,.5,0.)):
        _, before = replay("alternating-v5", direction)
        _, after = replay("alternating-v6", direction)
        np.testing.assert_array_equal(before,after)

    for direction in ((0.,.55,0.), (0.,-.55,0.)):
        hand, after = replay("alternating-v6", direction)
        _, before = replay("alternating-v5", direction)
        np.testing.assert_array_equal(before[:,hand.arm + hand.free + [hand.finger]],
                                      after[:,hand.arm + hand.free + [hand.finger]])
        assert not np.allclose(before[:80,hand.legs],after[:80,hand.legs])
        assert hand.step.side_stance_mix == 0.
        np.testing.assert_array_equal(before[-1],after[-1])


@pytest.mark.parametrize("opening,expected", [(.08,False),(.24,True)])
def test_nearly_closed_warning_requires_opening_at_lift_and_fresh_persistence(opening,expected):
    hand = Handover(dict(metadata(), task="grasp-block-stride"))
    hand.phase = "gripped"
    q = hand.home.copy()
    q[hand.finger] = opening
    hand.advance(.02,q,True,False)
    assert hand.request("lift")
    hand.phase = "carry"
    q[hand.finger] = .02
    for _ in range(6):
        hand.advance(.02,q,True,False)
    hand.advance(.02,q,False,False)
    for _ in range(7):
        hand.advance(.02,q,True,False)
    assert not hand.grip_nearly_closed
    hand.advance(.02,q,True,False)
    assert hand.grip_nearly_closed is expected
    assert hand.phase == "carry" and "center" in hand.actions
    q[hand.finger] = opening
    hand.advance(.02,q,True,False)
    assert hand.grip_nearly_closed is expected
    hand.phase = "presented"
    assert hand.request("open")
    assert not hand.grip_nearly_closed


def test_v22_turn_reduces_hip_excursion_without_changing_grip_or_endpoint():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    previous, smooth = [Handover(dict(meta, carry_step=f"alternating-v{i}")) for i in (21,22)]
    turns = []
    for hand in (previous, smooth):
        hand.phase = "carry"
        # The synthetic metadata uses home for every stage. Reproduce
        # the loaded stance from the prepared stride controller instead.
        hand.carry[hand.hip] = .63
        hand.reference = hand.carry.copy()
        hand.speed[3] = 1.
        commands = []
        for _ in range(150):
            state = hand.reference.copy()
            state[hand.hip] = .2
            state[hand.finger] = .213
            hand.advance(.02, state, True, False)
            commands.append(hand.target(state.copy(), command=np.zeros(3)))
        turns.append(np.asarray(commands))
    old, new = turns
    np.testing.assert_allclose(new[-1], old[-1], atol=1e-10)
    np.testing.assert_array_equal(new[:,smooth.finger], old[:,smooth.finger])
    assert new[:,smooth.hip].min() > old[:,smooth.hip].min() + .10
    assert np.abs(np.diff(new[:,smooth.arm],axis=0)).max() <= .056001


def test_lowered_rotation_preserves_grip_angle_and_requires_long_step():
    from grasp import LOWERED_CLOCKWISE, grip_target
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    with pytest.raises(ValueError,match="unsupported carry rotation"):
        Handover(dict(meta,task=TASK))
    h = Handover(meta)
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.speed[3] = 1.
    for _ in range(90):
        state = h.reference.copy()
        state[h.hip] = .2
        h.advance(.02,state,True,False)
    pose = grip_target(h.offset,lowered=True)
    np.testing.assert_allclose(pose-CENTER,[-.010,-.050,.010,LOWERED_CLOCKWISE])
    assert h.reference[h.arm[0]] > solve_tip(grip_target(h.offset),extended=True)[0]+.25
    assert h.request("center")
    advance(h,90)
    np.testing.assert_allclose(h.reference[h.arm],solve_tip(CENTER))


def test_lowered_rotation_reaches_full_clockwise_after_extending():
    from grasp import LOWERED_CLOCKWISE, grip_target
    h = Handover(dict(metadata(), task="grasp-block-stride", carry_rotation="lowered"))
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.speed[2] = 1.
    advance(h, 90)
    assert h.offset[2] == pytest.approx(1.)
    h.speed[:] = [0., 0., 0., 1.]
    advance(h, 150)
    assert h.offset[2] == pytest.approx(1.)
    assert h.offset[3]*TRAVEL[3] == pytest.approx(LOWERED_CLOCKWISE)
    np.testing.assert_allclose(h.reference[h.arm], solve_tip(grip_target(h.offset, lowered=True), extended=True))
    assert h.request("center")
    advance(h, 150)
    np.testing.assert_allclose(h.reference[h.arm], solve_tip(CENTER))


def test_carry_ignores_stalled_gait_commands_without_raising_speed_or_losing_arm():
    ctl,h,owner = active()
    ctl.driver = owner
    h.phase = "carry"
    ctl.set_command(.2,0,.03,owner,[0,1,0,0])
    assert not ctl._walk_command().any()
    assert h.speed[1] == 1
    assert ctl.grasp_action("present",owner) != "present"
    ctl.set_command(.5,0,0,owner)
    for speed in (.1,.2,.3,.4,.5):
        np.testing.assert_allclose(ctl._walk_command(), [speed,0,0])
    ctl.set_command(0,0,0,owner)
    assert not ctl._walk_command().any()
    ctl.policy.hand = None
    ctl.set_command(.05,0,0,owner)
    np.testing.assert_allclose(ctl._walk_command(), [.05,0,0])


def test_eased_carry_accepts_quarter_stick_without_raising_speed():
    meta = dict(metadata(), task="grasp-block-stride", carry_step="alternating-v2", carry_rotation="lowered")
    ctl, h, owner = active(meta)
    ctl.driver, h.phase = owner, "carry"
    ctl.set_command(0., .17, 0., owner, [0., 1., 0., 0.])
    assert not ctl._walk_command().any() and h.speed[1] == 1.

    ctl.set_command(0., .25, 0., owner)
    for _ in range(14):
        assert not ctl._walk_command().any()
    for speed in (.1, .2, .25):
        np.testing.assert_allclose(ctl._walk_command(), [0., speed, 0.])
    ctl.set_command(0., 0., 0., owner)
    assert not ctl._walk_command().any() and ctl.walk_gain == 0.
    ctl.set_command(0., .5, 0., owner)
    np.testing.assert_allclose(ctl._walk_command(), [0., .1, 0.])
    ctl.set_command(0., .25, 0., owner)
    assert not ctl._walk_command().any()


def test_loaded_heading_correction_yields_to_manual_steering():
    ctl, h, owner = active()
    ctl.policy.task, h.phase, ctl.driver = "grasp-block-stride", "carry", owner
    ctl.set_command(.5,0,0,owner,[0,1,0,0])
    for _ in range(50):
        cmd = ctl._walk_command([0,0,1])
    np.testing.assert_allclose(cmd,[.5,0,-.25])
    np.testing.assert_allclose(ctl.command,[.5,0,0])
    assert h.speed[1] == 1
    ctl.set_command(.5,0,.2,owner)
    np.testing.assert_allclose(ctl._walk_command([0,0,1]),[.5,0,.2])
    assert ctl.yaw_trim == 0.
    ctl.set_command(.5,0,0,owner)
    assert ctl._walk_command([0,0,-1])[2] > 0
    ctl.set_command(0,0,0,owner)
    assert not ctl._walk_command([0,0,-1]).any() and not ctl.yaw_trim


def test_loaded_side_correction_only_for_pure_right_sidestep():
    ctl, h, owner = active()
    ctl.policy.task, h.phase, ctl.driver = "grasp-block-stride", "carry", owner
    ctl.walk_gain = 1.
    for stick,expected in [([0,-1,0],[-.27,-1,0]),([0,1,0],[0,1,0]),
                           ([.5,-1,0],[.5,-1,0]),([0,-1,.3],np.array([0,-1,.3])/np.sqrt(1.09)),
                           ([1,0,-1],np.array([1.,0.,-1.])/np.sqrt(2.))]:
        ctl.set_command(*stick,owner)
        np.testing.assert_allclose(ctl._walk_command([0,0,0]),expected)
        np.testing.assert_allclose(ctl.command,stick)


@pytest.mark.parametrize("task,phase,rate,leg_rate", [
    ("grasp-block-stride","carry",10.,4.), ("grasp-block-stride","carry",3.,3.),
    ("grasp-block-stride","lifting",10.,10.), (TASK,"carry",10.,10.),
])
def test_loaded_turn_smooths_legs_only(task,phase,rate,leg_rate):
    ctl, h, _ = active()
    ctl.policy.task, h.phase, ctl.rate = task, phase, rate
    before = ctl.st.target = (ctl.lo+ctl.hi)/2
    drive = ctl.safety.torque_limit
    for sign in [1,-1]:
        ctl._write(before + sign)
        delta = ctl.st.target-before
        np.testing.assert_allclose(delta[h.legs],sign*leg_rate*ctl.dt)
        np.testing.assert_allclose(delta[h.arm+[h.finger]],sign*rate*ctl.dt)
        assert ctl.safety.torque_limit == drive
        before = ctl.st.target


@pytest.mark.parametrize("profile,command,mix,forward_stance,hip_rate", [
    ("alternating-v8", (1., 0., 0.), 1., 1., 4.),
    ("alternating-v10", (1., 0., 0.), 1., 1., 3.2),
    ("alternating-v10", (0., 0., 0.), 1., 1., 3.2),
    ("alternating-v10", (0., 0., 0.), 1., 0., 4.),
    ("alternating-v10", (0., 0., 0.), 0., 0., 4.),
    ("alternating-v10", (.5, .5, 0.), 1., 1., 4.),
    ("alternating-v10", (0., 0., -.5), 1., 1., 4.),
    ("alternating-v11", (1., 0., 0.), 1., 1., 3.2),
    ("alternating-v11", (0., 0., 0.), 1., 1., 3.2),
])
def test_forward_balance_slew_requires_strong_forward_or_its_release(profile, command, mix, forward_stance, hip_rate):
    meta = dict(metadata(), task="grasp-block-stride", carry_step=profile, carry_rotation="lowered")
    ctl, hand, owner = active(meta)
    ctl.policy.task, hand.phase, ctl.rate = meta["task"], "carry", 10.
    hand.step.mix = mix
    hand.step.forward_stance_mix = forward_stance
    ctl.set_command(*command, owner)
    before = ctl.st.target = (ctl.lo+ctl.hi)/2
    drive = ctl.safety.torque_limit
    ctl._write(before + 1.)
    expected = np.full(ctl.n, ctl.rate*ctl.dt)
    expected[hand.legs] = 4.*ctl.dt
    expected[ctl.joints.index("RR_J0_joint")] = hip_rate*ctl.dt
    np.testing.assert_allclose(ctl.st.target - before, expected)
    assert ctl.safety.torque_limit == drive


@pytest.mark.parametrize("command", [(.5, 0., 0.), (-.5, 0., -.5), (0., .5, 0.), (0., 0., .5)])
@pytest.mark.parametrize("profile", ["alternating-v10", "alternating-v11"])
def test_forward_balance_at_lower_stick_matches_staged_gait(command, profile):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    baseline, optional = (Handover(dict(meta, carry_step=variant)) for variant in ("alternating-v8", profile))
    sticks = [np.array(command)] * 90 + [np.zeros(3)] * 20
    for stick in sticks:
        targets = []
        for hand in (baseline, optional):
            targets.append(hand.carry.copy())
            hand.step.apply(targets[-1], hand.carry, stick, 0., .02)
        np.testing.assert_array_equal(*targets)


def test_longer_carry_reverse_step_blends_out_for_turn_only_input():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_step="alternating-v12")
    hand = Handover(meta)
    step = hand.step
    dt = .02
    for _ in range(20):
        step.apply(hand.carry.copy(), hand.carry, np.array([-.5, 0., 0.]), 0., dt)
    assert step.reverse_step_mix == 1.
    step.apply(hand.carry.copy(), hand.carry, np.array([0., 0., -.5]), 0., dt)
    assert step.reverse_step_mix == pytest.approx(.90)
    for _ in range(11):
        step.apply(hand.carry.copy(), hand.carry, np.array([0., 0., -.5]), 0., dt)
    assert step.reverse_step_mix == 0.


def test_carry_forward_support_applies_at_half_stick_then_fades_into_full_stride():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_step="alternating-v13")
    hand = Handover(meta)
    step = hand.step
    dt = .02
    for _ in range(20):
        target = hand.carry.copy()
        step.apply(target, hand.carry, np.array([.5, 0., 0.]), 0., dt)
        np.testing.assert_array_equal(target[hand.arm+[hand.finger]], hand.carry[hand.arm+[hand.finger]])
    assert step.forward_support_mix == 1.
    assert step.reverse_step_mix == 0.
    for _ in range(12):
        step.apply(hand.carry.copy(), hand.carry, np.array([1., 0., 0.]), 0., dt)
    assert step.forward_support_mix == 0.
    assert step.forward_stance_mix == 1.


def test_offer_unloads_middle_feet_only_before_the_first_claw_rises():
    ctl, h, _ = active()
    start = ctl.neutrals["down"].copy()
    ctl.st.mode = "hold"
    ctl.st.q,ctl.st.target = start.copy(),start.copy()
    goal = start.copy()
    middle = [ctl.joints.index(s+"M_J1_joint") for s in "LR"]
    goal[middle] += [-.15,.15]
    for side in "LR":
        goal[ctl.joints.index(side+"F_J1_joint")] -= .6
    ctl.policy.base = lambda *args: goal
    assert ctl.pose("policy:block", then="policy") == "to policy:block"
    curve,_,duration,*_ = ctl.blend
    assert duration <= 2.
    np.testing.assert_allclose(curve(0),start)
    expected = (start+goal)/2
    expected[middle] += [.3,-.3]
    np.testing.assert_allclose(curve(.25)[middle],expected[middle])
    np.testing.assert_allclose(curve(.25)[h.arm],start[h.arm])
    np.testing.assert_allclose(curve(.5)[middle],goal[middle])
    np.testing.assert_allclose(curve(duration),goal)


def test_paced_offer_only_extends_right_claw_entry():
    meta = dict(metadata(), task="grasp-block-stride")
    with pytest.raises(ValueError, match="offer timing"):
        Handover(dict(meta, carry_offer="other"))
    plans = []
    for offer in (None, "paced-right", "ramp-right"):
        ctl, h, _ = active(dict(meta, carry_offer=offer))
        start = ctl.neutrals["down"].copy()
        ctl.st.mode = "hold"
        ctl.st.q, ctl.st.target = start.copy(), start.copy()
        goal = start.copy()
        for side, sign in (("L", -1), ("R", 1)):
            goal[ctl.joints.index(side+"M_J1_joint")] += .15*sign
            goal[ctl.joints.index(side+"F_J1_joint")] -= .6
        ctl.policy.base = lambda *args: goal
        assert ctl.pose("policy:block", then="policy") == "to policy:block"
        plans.append((ctl.blend[0], ctl.blend[2]))
    (old, old_duration), (paced, duration), (ramped, ramp_duration) = plans
    assert duration == pytest.approx(old_duration + .16) and duration <= 2.
    assert ramp_duration == duration
    for t in (0., .25, .75, 1.):
        np.testing.assert_array_equal(paced(t), old(t))
        np.testing.assert_array_equal(ramped(t), paced(t))
    right = ctl.joints.index("RF_J1_joint")
    assert abs(paced(1.25)[right] - start[right]) < abs(old(1.25)[right] - start[right])
    np.testing.assert_allclose(paced(duration-.3), old(old_duration))
    np.testing.assert_array_equal(ramped(duration), paced(duration))
    other = np.ones(ctl.n, dtype=bool)
    other[h.arm + [h.finger]] = False
    for t in (1.14, 1.24, 1.34, 1.50):
        np.testing.assert_array_equal(ramped(t)[other], paced(t)[other])
    t = np.linspace(1., duration-.3, 201)
    assert np.abs(np.diff([ramped(i)[right] for i in t])).max() < np.abs(np.diff([paced(i)[right] for i in t])).max()


def test_landing_correction_and_neutral_recognition_differ():
    _,_,ctl=rig()
    goal=ctl.neutrals["down"]
    q=goal.copy()
    q[2]-=.33
    assert identify(ctl.neutrals,q) is None
    assert landing_start(ctl.neutrals,q,q) is not None
    assert landing_start(ctl.neutrals,q,goal) is None
    plan=Landing(q,goal,.85)
    level,quiet=[0,0,-1],[0,0,0]
    assert plan.fault(.1,q,q,level,quiet) is None
    assert plan.fault(.2,q,plan(.6),level,quiet)=="landing joint lag"
    assert plan.fault(.85,q,q,level,quiet)=="landing off neutral"
    assert plan.fault(.1,q,q,level,[0,1.1,0])=="landing disturbed"
    assert plan.fault(.1,q,q,[0,.4,-.92],quiet)=="landing disturbed"


def test_flip_toe_lift_unloads_only_middle_feet_and_keeps_landing_endpoints():
    _, _, ctl = rig()
    kin = ctl._kin()
    down = ctl.neutrals["down"]
    toe_lift = landing_toe_lift(kin, down, ctl.lo, ctl.hi)
    assert toe_lift is not None
    for foot in kin.feet:
        delta = kin.foot(down + toe_lift, foot) - kin.foot(down, foot)
        expected = .002 if foot in ("LM_foot", "RM_foot") else 0.
        np.testing.assert_allclose(delta, [0., 0., expected], atol=.0001)

    start = down - .05
    stock = Landing(start, down, .85)
    revised = Landing(start, down, .85, toe_lift)
    for time in (0., .3, .85):
        np.testing.assert_array_equal(revised(time), stock(time))
    np.testing.assert_allclose(revised(.85*.7) - stock(.85*.7), toe_lift, atol=1e-12)


def test_one_turn_needs_an_unambiguous_axis_and_quiet_feedback():
    t=Turn.for_task("backflip2-rail")
    for a in np.linspace(0,-2*np.pi,81):
        t.sample([np.sin(a),0,np.cos(a)*-1],[0,2,0],.02,True)
    assert not t.complete
    for _ in range(19):
        t.sample([0,0,-1],[0,0,0],.02,True)
    t.sample([0,0,-1],[0,0,0],.02,False)
    assert not t.complete
    for _ in range(20):
        t.sample([0,0,-1],[0,0,0],.02,True)
    assert t.complete
    t.sample([0,1,0],[0,0,0],.02,True)
    assert not t.valid
    assert not Turn.for_task("backflip2-rail").complete
    with pytest.raises(ValueError):
        Handover(dict(metadata(),task="other"))


def test_floor_drop_requires_owner_confirmation_and_stationary_pose():
    ctl,h,owner = active(dict(metadata(),task="grasp-block-stride",carry_step="alternating-v13",
                              carry_rotation="lowered"))
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.reference[h.arm[1]] += .08
    measured = h.reference.copy()
    measured[h.finger] = .21
    def drop(who=owner, confirmed=True):
        return ctl.grasp_action("drop",who,confirmed=confirmed)
    assert drop() != "drop"
    for _ in range(30):
        h.advance(.02, measured, True, False)
    assert "drop" in h.actions
    assert drop(object()) != "drop" and drop(confirmed=False) != "drop"
    ctl.command[0] = .2
    assert drop() != "drop"
    ctl.command[:] = 0.
    ctl.st.ok[h.finger] = False
    assert drop() != "drop"
    ctl.st.ok[:] = True
    assert drop() == "drop"
    for _ in range(50):
        h.advance(.02, measured, True, False)
        target = h.target(np.zeros(ctl.n))
        np.testing.assert_array_equal(target[h.arm], measured[h.arm])
        assert target[h.finger] >= .21
    assert h.phase == "dropping" and not h.actions
    measured[h.finger] = .55
    h.advance(.02, measured, True, False)
    advance(h,100)
    assert h.phase == "dropped" and h.actions == ["clear"]
    assert drop() != "drop"
    assert ctl.grasp_action("clear",owner) == "clear"
    advance(h,100)
    assert h.phase == "open" and h.actions == ["finish"]


def test_fifth_foot_deploys_for_turn_only_and_folds_before_delivery():
    h = Handover(dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_step="alternating-v14"))
    h.phase = "carry"
    h.reference = h.carry.copy()
    def step(v):
        h.advance(.02,h.reference.copy(),True,bool(np.any(v)))
        return h.target(h.reference.copy(),command=np.array(v,float))
    for _ in range(50):
        np.testing.assert_array_equal(step([.5,0.,.04])[h.free],h.carry[h.free])
    for _ in range(45):
        q = step([0.,0.,-.5])
        np.testing.assert_array_equal(q[h.arm],h.carry[h.arm])
    assert h.step.deploy == 1. and max(abs(q[h.free]-h.carry[h.free])) > 1.
    for _ in range(42):
        step([0.]*3)
    assert h.step.deploy and "drop" not in h.actions and "present" not in h.actions
    for _ in range(15):
        q = step([0.]*3)
    np.testing.assert_array_equal(q[h.free],h.carry[h.free])
    assert "drop" in h.actions and "present" in h.actions


@pytest.mark.parametrize("profile", [f"alternating-v{i}" for i in range(15, 22)])
@pytest.mark.parametrize("turn,weight", [(0., 0.), (.325, .65),
    (.575, (.575/.65)*(1.+.6*(1.-.575/.65))), (np.deg2rad(45), 1.)])
def test_fifth_foot_steps_on_straights_and_delivery_needs_open_feedback(profile,turn,weight):
    ctl,h,owner = active(dict(metadata(), task="grasp-block-stride", carry_rotation="lowered",
                              carry_step=profile))
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.auto_delivery = True
    wide = profile in ("alternating-v19", "alternating-v20", "alternating-v21")
    target = solve_tip([.155, -.020, .185, .8] if wide else [.100, -.020, .221, .8])
    if profile == "alternating-v21":
        extra = 0. if turn <= .4 else .5 if turn == .575 else 1.
        target = (1.-extra)*target + extra*solve_tip([.155, -.020, .191, .8])
    np.testing.assert_allclose(h.drop_pose, solve_tip([.100, -.020, .221, .8]))
    measured = h.reference.copy()
    measured[h.finger] = .21
    for v in ([.6,0.,0.],[-.6,0.,0.],[0.,.6,0.],[0.,0.,.5]):
        feet = []
        for _ in range(75):
            h.advance(.02,measured,True,True)
            q = h.target(h.reference.copy(),command=np.array(v))
            feet.append(q[h.free])
            np.testing.assert_array_equal(q[h.arm], h.carry[h.arm])
            assert q[h.finger] == h.last_grip < measured[h.finger]
        assert np.ptp(feet,axis=0).max() > .05
    def drop(who=owner, confirmed=True):
        return ctl.grasp_action("drop_return",who,confirmed=confirmed)
    assert drop() != "drop_return"
    for _ in range(45):
        h.advance(.02,measured,True,False)
        h.target(h.reference.copy(),command=np.zeros(3))
    assert "drop_return" in h.actions and not h.request("drop")
    assert drop(object()) != "drop_return" and drop(confirmed=False) != "drop_return"
    h.offset[3] = turn / TRAVEL[3]
    assert drop() == "drop_return"
    if wide:
        assert h.drop_mix == pytest.approx(weight)
    straight = solve_tip([.100, -.020, .221, .8])
    blend = weight**2 * (3 - 2*weight)
    np.testing.assert_allclose(h.drop_pose, (1-blend)*straight + blend*target)
    for _ in range(42):
        h.advance(.02,measured,True,False)
    assert h.phase == "dropping"
    measured[h.finger] = .55
    h.advance(.02,measured,False,False)
    assert h.phase == "dropping"
    h.advance(.02,measured,True,False)
    assert h.phase == "returning"
    curve, duration = h.delivery_curve(h.reference, h.home)
    np.testing.assert_allclose(curve(0), h.reference)
    np.testing.assert_allclose(curve(duration), h.home)
    assert duration < 1.3


@pytest.mark.parametrize("turn,width", [(.325,.50), (.575,.54), (.79,.58)])
def test_v21_rotated_replant_keeps_lift_apex_and_duration(turn, width):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{i}")) for i in (19,21)]
    new.offset[3] = turn/TRAVEL[3]
    before, t0 = old.delivery_curve(old.carry, old.home)
    after, t1 = new.delivery_curve(old.carry, old.home)
    assert t0 == t1 == 1.14
    for t in (0., .45, .47, .74, .94, 1.03, t1):
        diff = np.zeros_like(new.home)
        def pulse(duration):
            u = np.clip(.5+(t-.74)/duration, 0., 1.)
            return .09*np.sin(np.pi*u)**2
        for ids, side, _, middle in new.step.axes:
            if middle:
                diff[ids[1]] = side*(pulse(width)-pulse(.50))
        np.testing.assert_allclose(after(t)-before(t), diff, atol=1e-12)


@pytest.mark.parametrize("turn,weight", [(0.,0.),(.4,0.),(.575,.5),(.79,1.)])
def test_v22_clearance_only_changes_empty_arm_during_initial_withdrawal(turn, weight):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{i}")) for i in (21,22)]
    old.offset[3] = new.offset[3] = turn/TRAVEL[3]
    before, t0 = old.delivery_curve(old.carry, old.home)
    after, t1 = new.delivery_curve(old.carry, old.home)
    assert t0 == t1 == 1.14
    for t in (0., .06, .12, .18, .24, .45, .74, t1):
        diff = np.zeros_like(new.home)
        if t < .24:
            diff[[new.arm[0],new.arm[2]]] = np.array([-.045,.03])*weight*np.sin(np.pi*t/.24)**2
        np.testing.assert_allclose(after(t)-before(t), diff, atol=1e-12)


def test_v23_reverse_claw_sweep_preserves_other_commands_and_wraps():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{i}")).step for i in (22,23)]
    for step in (old,new):
        step.mix = 1.
        step.reverse_step_mix = 1.
    for phase in np.linspace(0.,2*np.pi,101):
        old.phase = new.phase = phase
        for axes in ([1.,0.,0.],[0.,1.,0.],[0.,0.,-1.],[0.,0.,0.]):
            old.steer[:] = new.steer[:] = axes
            np.testing.assert_array_equal(old.walking_claw(),new.walking_claw())
    new.steer[:] = [-1.,0.,0.]
    for fraction, sweep in ((.55,-1.),(.70,0.),(.85,1.),(.20,0.)):
        new.phase = fraction*2*np.pi
        pose = new.walking_claw()
        lift = 10*max(0.,-np.cos(new.lift_phase()))**2
        expected = new.walking_pose[:3] + new.walking_pad[:3] @ [-14*sweep,0,lift]
        np.testing.assert_allclose(pose[:3], expected)
        assert pose[3] >= -1.45
        new.phase += 2*np.pi
        np.testing.assert_allclose(new.walking_claw(),pose)


def test_v24_averages_supports_without_delaying_grip_arm_or_hip_clearance(monkeypatch):
    from grasp import CARRY_GAP, clear_hip
    h = Handover(dict(metadata(), task="grasp-block-stride", carry_rotation="lowered",
                      carry_step="alternating-v24"))
    h.phase = "carry"
    h.reference = h.carry.copy()
    h.finger_valid = True
    h.step.mix = 1.
    h.yaw = .95
    def support(want, *args, **kwargs):
        want[h.legs] = .7
        want[h.legs[0]] = value
    monkeypatch.setattr(h.step, "apply", support)
    monkeypatch.setattr(h.step, "walking_claw", lambda: np.full(5,value))
    for i in range(8):
        value = i*.01
        h.finger_angle = .3-value
        h.reference[h.arm[0]] = .95-value
        if i == 7:
            h.yaw = .5
        result = h.target(h.reference.copy())
        expected = .01*(i+max(0,i-5))/2.
        assert result[h.legs[0]] == pytest.approx(expected)
        np.testing.assert_allclose(result[h.free], expected)
        np.testing.assert_array_equal(result[h.arm], h.reference[h.arm])
        assert result[h.finger] == pytest.approx(h.finger_angle-CARRY_GAP)
        assert result[h.hip] <= clear_hip(min(h.yaw,h.reference[h.arm[0]])) + 1e-12
    assert len(h.support_history) == 6
    h.step.mix = 0.
    value = 0.
    assert h.target(h.reference.copy())[h.legs[0]] == 0.


def test_v25_claw_sweep_tracks_side_stance_ramp():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old,new = [Handover(dict(meta, carry_step=f"alternating-v{i}")).step for i in (24,25)]
    for step in (old,new):
        step.mix = 1.
        step.phase = np.pi/2
    for y in (-1.,0.,1.):
        old.steer[:] = new.steer[:] = [0., y, .2]
        for weight in (0.,.5,1.):
            old.side_stance_mix = new.side_stance_mix = weight
            expected = old.walking_claw()
            expected[:3] -= 14.*weight*y*new.walking_pad[:3,1]
            np.testing.assert_allclose(new.walking_claw()[:3], expected[:3])
            assert new.walking_claw()[3] >= -1.45


def test_v16_carry_keeps_stance_and_limits_only_free_arm_lead():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_step="alternating-v16")
    ctl,h,_ = active(meta)
    previous = Handover(dict(meta, carry_step="alternating-v15"))
    np.testing.assert_array_equal(h.carry, previous.carry)
    ctl.policy.task, h.phase, ctl.rate = meta["task"], "carry", 10.
    h.step.mix = 1.
    pad = h.free[:4]
    for sign in (-1.,1.):
        before = ctl.st.target = (ctl.lo+ctl.hi)/2
        ctl.st.q = before.copy()
        ctl._write(before + sign)
        delta = ctl.st.target-before
        np.testing.assert_allclose(delta[pad], sign*.08)
        np.testing.assert_allclose(delta[h.legs], sign*4.*ctl.dt)
        np.testing.assert_allclose(delta[h.arm+[h.finger]],sign*ctl.rate*ctl.dt)
        # A stuck pad must not make the goal jump back toward the encoder.
        prior = ctl.st.target.copy()
        ctl.st.q[pad] = before[pad] - .12*sign
        ctl._write(before + sign)
        np.testing.assert_allclose(ctl.st.target[pad],prior[pad])
        ctl._write(before)
        np.testing.assert_allclose(ctl.st.target[pad],before[pad])


def test_v17_rear_yaw_eases_into_stop_and_preserves_neutral():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    h = Handover(dict(meta, carry_step="alternating-v17"))
    old = Handover(dict(meta, carry_step="alternating-v16"))
    assert h.unload_pad and h.step.ease_rear and not old.step.ease_rear
    np.testing.assert_array_equal(h.carry, old.carry)
    yaw = h.step.rear_yaw
    assert yaw(-.5) == -.10
    assert yaw(.25) == .25
    grid = np.linspace(-.5,.5,1001)
    slopes = np.diff([yaw(v) for v in grid])/.001
    assert slopes.min() >= 0. and slopes.max() <= 1.+1e-10
    assert np.abs(np.diff(slopes)).max() < .003


def test_v17_reverse_lift_peaks_with_swing_without_clock_reset():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    h = Handover(dict(meta, carry_step="alternating-v17"))
    step = h.step
    step.phase = .30*np.pi
    for mix in (0., .5, 1.):
        step.reverse_step_mix = mix
        assert step.lift_phase() == pytest.approx((1.-mix)*.30*np.pi)
        assert step.phase == .30*np.pi


def test_v18_early_support_keeps_lift_timing_and_grasp_path():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{v}")) for v in (17,18)]
    middle = [i for ids,_,_,mid in new.step.axes if mid for i in ids]
    for h in (old,new):
        h.phase = "lifting"
        h.source = h.shut.copy()
        h.stage_time = 1.3
    for i in range(76):
        for h in (old,new):
            h.advance(.02,h.shut,True,False)
        assert old.phase == new.phase
        np.testing.assert_array_equal(new.reference[new.arm], old.reference[old.arm])
        assert new.reference[new.finger] == old.reference[old.finger]
        if i == 15:
            np.testing.assert_array_equal(new.reference[middle], new.source[middle])
            assert not np.allclose(old.reference[middle], old.source[middle])
        if i == 32:
            np.testing.assert_allclose(new.reference[new.free], new.carry[new.free])
            assert not np.allclose(old.reference[old.free], old.carry[old.free])
        if i >= 55:
            np.testing.assert_allclose(new.reference, old.reference)
    assert new.phase == "carry"


def test_v19_supported_offer_and_handback_keep_right_arm_and_manual_release():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, h = [Handover(dict(meta, carry_step=f"alternating-v{v}")) for v in (18, 19)]
    np.testing.assert_array_equal(old.home, h.home)
    h.plant_for_handover()
    np.testing.assert_array_equal(meta["home"], old.home)
    for name in ("home", "offer", "shut", "carry"):
        pose = getattr(h, name)
        np.testing.assert_array_equal(pose[h.free], h.carry[h.free])
        right = h.arm + [h.finger]
        np.testing.assert_array_equal(pose[right], getattr(old, name)[right])
        np.testing.assert_array_equal(pose[h.legs], getattr(old, name)[h.legs])
    np.testing.assert_array_equal(h.reference, h.home)
    for phase, action in (("ready","grip"), ("gripped","lift"), ("carry","present"),
                          ("presented","open"), ("open","finish")):
        for _ in range(120):
            h.advance(.02,h.reference.copy(),True,False)
            np.testing.assert_allclose(h.reference[h.free], h.carry[h.free])
        assert h.phase == phase
        assert h.request(action)
    with pytest.raises(ValueError):
        h.plant_for_handover()
    with pytest.raises(ValueError):
        old.plant_for_handover()


@pytest.mark.parametrize("turn,axes,correct", [
    (0., [1.,0.,0.], False), (.33, [1.,0.,0.], False),
    (.79, [0.,1.,0.], False), (.79, [-1.,0.,0.], False),
    (.79, [.65,0.,1.], False), (.79, [1.,0.,0.], True)])
def test_v20_rotated_forward_trim(turn, axes, correct):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{v}")) for v in (19,20)]
    cmd = np.array(axes)
    for hand in (old, new):
        hand.plant_for_handover()
        hand.phase = "carry"
        hand.reference = hand.carry.copy()
        hand.offset[3] = turn/TRAVEL[3]
        for _ in range(25):
            before = hand.step.steer.copy()
            hand.target(hand.reference.copy(), command=cmd)
            assert abs(hand.step.steer-before).max() <= .14 + 1e-12
    np.testing.assert_array_equal(cmd, axes)
    if correct:
        assert new.step.steer[1] > old.step.steer[1]
        assert new.step.steer[2] > old.step.steer[2]
    else:
        np.testing.assert_array_equal(new.step.steer, old.step.steer)


@pytest.mark.parametrize("rotation,braking", [(0., .14), (.79, .22)])
def test_v21_only_brakes_reverse_and_resets_after_idle(rotation, braking):
    hand = Handover(dict(metadata(), task="grasp-block-stride", carry_rotation="lowered",
                         carry_step="alternating-v21"))
    hand.plant_for_handover()
    hand.phase = "carry"
    hand.reference = hand.carry.copy()
    hand.offset[3] = rotation/TRAVEL[3]
    def drive(speed):
        hand.target(hand.reference.copy(), command=np.array([speed, 0., 0.]))
        return hand.step.steer[0]
    for _ in range(30):
        previous = drive(-.6)
    assert previous < -.5
    assert drive(1.)-previous == pytest.approx(braking)
    assert hand.step.reverse_fade == 1.
    for _ in range(50):
        previous = hand.step.steer.copy()
        speed = drive(1.)
        assert speed <= max(previous[0], 0.) + .140001
        assert abs(hand.step.steer[1:]-previous[1:]).max() <= .140001
    assert hand.step.reverse_fade == 0.
    for _ in range(25):
        drive(-.6)
    for _ in range(20):
        drive(0.)
    assert hand.step.reverse_fade == 0.
    assert drive(1.) == pytest.approx(.14)


def test_v19_supported_offer_preserves_v17_walking_targets():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{v}")) for v in (17,19)]
    new.plant_for_handover()
    for hand in (old,new):
        hand.phase = "carry"
        hand.reference = hand.carry.copy()
    for axes in ([1.,0.,0.],[-.5,0.,0.],[0.,.75,0.],[.5,-.5,0.],[0.,0.,.6],[0.,0.,-.6],[0.,0.,0.]):
        for _ in range(75):
            targets = []
            for h in (old,new):
                h.advance(.02,h.carry,True,any(axes))
                targets.append(h.target(h.reference.copy(),command=np.array(axes)))
            np.testing.assert_array_equal(*targets)


@pytest.mark.parametrize("mix, yaw, lift", [(0., .08, .20), (.5, .07, .24), (1., .06, .28)])
def test_delivery_replants_diagonals_only_after_opening_on_supported_profile(mix, yaw, lift):
    _, hand, _ = active(dict(metadata(), task="grasp-block-stride", carry_rotation="lowered",
                             carry_step="alternating-v19"))
    start = hand.carry.copy()
    goal = hand.home.copy()
    hand.drop_mix = mix
    path, duration = hand.delivery_curve(start, goal)
    # Compare against the same endpoints with the previous return timing.
    hand.planted_offer = False
    baseline, old_duration = hand.delivery_curve(start, goal)
    old = {t: baseline(t) for t in (0., .20, .22, .26, .54, .80, duration)}
    hand.planted_offer = True
    assert duration == old_duration == 1.14
    for t in old:
        assert path(t)[hand.finger] == old[t][hand.finger]
    for t in (0., duration):
        np.testing.assert_allclose(path(t), old[t], atol=1e-12)
    assert path(.20)[hand.arm[2]] - old[.20][hand.arm[2]] == pytest.approx(lift)
    assert path(.22)[hand.arm[0]] - old[.22][hand.arm[0]] == pytest.approx(yaw)
    for ids, side, pair, middle in hand.step.axes:
        advance = side*18*(hand.step.middle if middle else hand.step.rear)[0]
        np.testing.assert_allclose(path(.26)[ids] - old[.26][ids], advance)
        for t in (.54, .80):
            # Remove the independent middle-leg pulse to isolate toe placement.
            delta = path(t)[ids] - old[t][ids]
            if middle:
                lift = .09*np.sin(np.pi*(t-.49)/.50)**2
                prior = .07*np.sin(np.pi*(t-.49)/.50)**2
                delta[1] -= side*(lift-prior)
            if pair == -1 or t == .80:
                np.testing.assert_allclose(delta, 0., atol=1e-12)
            else:
                assert np.linalg.norm(delta) > .05


def test_v26_unloads_free_pad_only_during_its_offer_stage():
    from grasp import CarryStep
    curves = []
    for version in (24, 26):
        ctl, h, _ = active(dict(metadata(), task="grasp-block-stride", carry_offer="ramp-right",
                                carry_rotation="lowered", carry_step=f"alternating-v{version}"))
        start = ctl.neutrals["down"].copy()
        ctl.st.mode = "hold"
        ctl.st.q, ctl.st.target = start.copy(), start.copy()
        goal = start.copy()
        goal[ctl.joints.index("LM_J1_joint")] -= .15
        goal[h.free[1]] -= .6
        goal[h.arm[1]] -= .6
        ctl.policy.base = lambda *args: goal
        assert ctl.pose("policy:block", then="policy") == "to policy:block"
        curves.append(ctl.blend[0])
        assert ctl.blend[2] == pytest.approx(1.96)
    old, new = curves
    for t in (0., .25, .50, 1., 1.25, 1.96):
        np.testing.assert_array_equal(new(t), old(t))
    expected = old(.75)
    expected[h.free[:4]] += 8. * CarryStep.walking_pad[:, 2]
    np.testing.assert_allclose(new(.75), expected)


def test_v26_right_middle_lift_does_not_change_grip_or_final_stance():
    refs = []
    for version in (24, 26):
        h = Handover(dict(metadata(), task="grasp-block-stride", carry_rotation="lowered",
                          carry_step=f"alternating-v{version}"))
        h.phase = "lifting"
        h.source = h.shut.copy()
        samples = []
        for u in (0., .32, .66, 1.):
            h.t = 1.1*u
            samples.append(h.advance(.02, h.shut, True, False).copy())
        refs.append(np.array(samples))
    expected, actual = refs
    expected[2, ROBOT["joints"].index("RM_J1_joint")] -= .18
    np.testing.assert_allclose(actual, expected)


def test_v27_left_claw_unloads_only_on_left_strokes():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{i}")).step for i in (26, 27)]
    for phase in (0., np.pi/2, np.pi, 1.5*np.pi):
        for y in (-1., 0., .5, 1.):
            for step in (old, new):
                step.mix = .75
                step.steer[:] = [0., y, 0.]
                step.phase = phase
                step.side_stance_mix = .6
            expected = old.walking_claw()
            correction = [0., -4.*np.sin(phase)*y, 5.*max(0., -np.cos(phase))**2]
            expected[:4] += .75*.6*max(0., y)*(new.walking_pad @ correction)
            expected[3] = max(-1.45, expected[3])
            np.testing.assert_allclose(new.walking_claw(), expected)


@pytest.mark.parametrize("command", [(1.,0.,0.), (0.,-1.,0.), (0.,0.,1.), (-1.,0.,0.)])
def test_v27_loaded_knee_corrections_are_directional(command):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered")
    a,b = [Handover(dict(meta, carry_step=f"alternating-v{i}")) for i in (26,27)]
    for _ in range(60):
        expected, actual = a.carry.copy(), b.carry.copy()
        for h,q in ((a,expected),(b,actual)):
            h.step.apply(q, h.carry, np.array(command), 0., .02)
        step = b.step
        lm = ROBOT["joints"].index("LM_J2_joint")
        lr = ROBOT["joints"].index("LR_J2_joint")
        lift = ROBOT["joints"].index("LR_J1_joint")
        if command[0] > 0.:
            expected[lm] += .08*step.forward_stance_mix*(b.carry[lm]-expected[lm])
        if command[1] < 0.:
            scale = step.side_stance_mix*min(1., -step.steer[1])
            expected[lr] += .12*scale*(b.carry[lr]-expected[lr])
            expected[lift] += .06*step.mix*scale*max(0., -np.cos(step.phase))**2
        np.testing.assert_allclose(actual, expected)


def test_v28_turn_relief_preserves_wrist_and_grip_and_fades_for_sidestep():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_offer="ramp-right")
    a,b = [Handover(dict(meta, carry_step=f"alternating-v{i}")) for i in (27,28)]
    np.testing.assert_array_equal(a.carry, b.carry)
    for steer in (-1., -.5, 0., .5, 1.):
        for weight in (0., .5, 1.):
            for h in (a,b):
                h.step.mix = .75
                h.step.steer[:] = [.65, .12, steer]
                h.step.phase = 1.2
                h.step.side_stance_mix = weight
            expected = a.step.walking_claw()
            expected[0] += (a.step.walking_pose[0]-expected[0])*.20*abs(steer)*(1.-weight)
            np.testing.assert_allclose(b.step.walking_claw(), expected)


def test_v28_foot_corrections_follow_stance_and_decay_on_braking():
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_offer="ramp-right")
    a,b = [Handover(dict(meta, carry_step=f"alternating-v{i}")) for i in (27,28)]
    for cmd in ((1.,0.,0.), (0.,1.,0.), (0.,-1.,0.), (0.,0.,0.)):
        for _ in range(32):
            expected, actual = a.carry.copy(), b.carry.copy()
            for h,q in ((a,expected),(b,actual)):
                h.step.apply(q, h.carry, np.array(cmd), 0., .02)
            for name, gain in (("LM_J2",.085), ("LR_J0",.04), ("RR_J0",.07), ("RM_J2",.06)):
                j = ROBOT["joints"].index(name+"_joint")
                expected[j] += (a.carry[j]-expected[j])*gain*a.step.forward_stance_mix
            rr = ROBOT["joints"].index("RR_J2_joint")
            side = a.step.side_stance_mix*min(1.,max(0.,a.step.steer[1]))
            expected[rr] += (a.carry[rr]-expected[rr])*.12*side
            np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, b.carry)


@pytest.mark.parametrize("turn,earlier", [(0.,0.), (.4,0.), (.575,.01), (.8,.02)])
def test_v28_reach_timing_keeps_jaw_opening_and_withdrawal_interlock(turn, earlier):
    meta = dict(metadata(), task="grasp-block-stride", carry_rotation="lowered", carry_offer="ramp-right")
    old, new = [Handover(dict(meta, carry_step=f"alternating-v{i}")) for i in (27,28)]
    for h in (old,new):
        h.phase = "carry"
        h.reference = h.carry.copy()
        h.idle, h.leg_gain, h.auto_delivery = 1., 0., True
        h.offset[3] = turn / TRAVEL[3]
        assert h.request("drop_return")
    assert new.reach_s == pytest.approx(old.reach_s-earlier)
    assert new.open_at == old.open_at
    np.testing.assert_array_equal(new.drop_pose, old.drop_pose)
    q = new.carry.copy()
    q[new.finger] = .21
    for _ in range(35):
        for h in (old,new):
            h.advance(.02, q, True, False)
        assert new.reference[new.finger] == old.reference[old.finger]
        assert new.phase == "dropping"
    q[new.finger] = .55
    new.advance(.02, q, False, False)
    assert new.phase == "dropping"
    new.advance(.02, q, True, False)
    assert new.phase == "returning"


def test_reopen_before_lift_allows_reloading_without_moving_arm():
    ctl,h,owner = active()
    advance(h,100)
    for action,phase in (("grip","gripped"), ("open","ready"), ("grip","gripped")):
        assert ctl.grasp_action(action,owner)==action
        for _ in range(100):
            advance(h,1)
            np.testing.assert_allclose(h.reference[h.arm], h.offer[h.arm])
        assert h.phase==phase
    assert ctl.grasp_action("lift",owner)=="lift"
