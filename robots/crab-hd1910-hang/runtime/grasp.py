"""Supervised right-claw handover for Snappy's 25 g block policy."""
from math import acos, asin, atan2, copysign, cos, hypot, pi, sin

import numpy as np

TASK = "grasp-block-drive"
TASKS = (TASK, "grasp-block-stride")
RUN = f"crab-hang3-{TASK}-7v4-s0"
# Bound the closing target relative to the measured finger, even when a
# thicker object blocks the motion. This is a position margin, not a force sensor.
CLOSE_GAP = .023
# Position error in the loaded claw, independent of the walking network.
# 19 encoder counts after Lift. A 21-count steady error exceeds the modeled
# continuous torque at 8.4 V with +10% gain. Keep the 15-count initial grip.
CARRY_GAP = 19 * (2*pi / 4096)
# A warning can use a large closure after Lift. A nearly closed grip at Lift
# leaves too little encoder travel to distinguish a thin prop from an empty jaw.
GRIP_WARNING_START_RAD = .12
GRIP_WARNING_CLOSED_RAD = .05
GRIP_WARNING_S = .16
# In Snappy's base frame, distances in metres and the item's projected angle in radians.
# The centre bends the wrist enough to allow travel in both directions. The three
# tip axes are right, up and forward. J4 is always controlled separately.
CENTER = np.array([.035, .055, .166, .55])
# A 72 mm sweep from centre reached the moving left claw on diagonals.
TRAVEL = np.array([.050, .020, .030, .45])
ARM_LO = np.array([.66, -3.11, -1.20, .22])
ARM_HI = np.array([1.98, -1.67, 1.41, 1.65])
# Clockwise as viewed from in front. Keep the existing radians/second,
# counterclockwise endpoint and other three axes. The extra arc needs the
# right middle hip to move away from the upper arm first.
CLOCKWISE = .82
LOWERED_CLOCKWISE = 45.6*pi/180.
FIXED_CENTER_TURN = .65
TURN_YAW_MIN = .20
# Keep the free upper arm clear of the middle hip while the loaded claw moves.
# The 16 Dec encoder trace crossed the two model meshes at the old targets.
FREE_ARM = (-.86,-2.95,-1.40,-.65,-.02)


def rotated_fraction(turn):
    """Blend in the loaded wrist corrections over 0.40 to 0.75 radians."""
    return ease(0., 1., (turn - .40) / .35)


def grip_target(offset, *, lowered=False, smooth_hip=False):
    """Shape the clockwise turn to keep the wrist inside its workspace.

    The elbow runs out of reach with a fixed centre. The usual turn moves the
    grip by 6.7 mm at neutral reach and 9.7 mm when fully retracted. The optional
    walking profile lowers it by 50 mm to make room for the middle leg. Absolute
    offsets let reversing or centring undo either displacement.
    """
    goal = CENTER + TRAVEL*offset
    turn = goal[3]-CENTER[3]
    continuous = lowered and smooth_hip
    onset = .34 if continuous else FIXED_CENTER_TURN
    if lowered and offset[2] > 0.:
        # At longer reach the wrist hits its limit before the usual lowering starts.
        onset = ease(onset, .10, offset[2])
    if turn > onset:
        endpoint = LOWERED_CLOCKWISE if lowered else CLOCKWISE
        u = min(1., (turn-onset)/(endpoint-onset))
        weight = u*u*(3.-2.*u)
        if continuous:
            # At neutral reach the late drop drove the shoulder past its
            # endpoint, reversing the loaded middle hip. This cubic starts
            # with zero slope and keeps shoulder yaw monotone to the stop.
            # Blend back to the original path at maximum forward reach.
            slope = 1.2 * (1. - max(0., offset[2]))
            weight -= slope*u*u*(1.-u)
        if lowered:
            # Lower the grip as it turns to give the right middle hip more
            # room to swing. Ease a retracted grip forward as well so the
            # wrist has room to complete the turn.
            reach = .010 + .012*max(0.,-offset[2])
            goal[:3] += np.array([-.010,-.050,reach])*weight
        else:
            goal[0] += .002*weight
            goal[1] -= .005*weight
            goal[2] += (-.004 + .40*max(0.,CENTER[2]-goal[2]))*weight
    return goal


def hip_limit(yaw):
    return .51 + .60*(yaw-.66)


def clear_hip(yaw):
    # A planted toe lagged its command by the full 0.04 rad clearance
    # allowance. Ask the hip for a small lead as the shoulder approaches.
    # The measured-position check in _step_tip still takes priority.
    return hip_limit(max(TURN_YAW_MIN,yaw)) - .032*min(1.,max(0.,(.66-yaw)/.1))


def solve_tip(target, *, extended=False):
    """Right grip centre and item angle -> J0..J3, bent-wrist branch only.
    Geometry from model 1dc788e9c9f3d029. Check against MuJoCo in grasp_replay.
    Yaw and roll orient the palm axis through the item. The last two hinges
    solve the resulting planar triangle. Reject unreachable combinations."""
    right, up, forward, angle = target
    x, y, z = forward - .062, .041 - right, up + .0335
    sa, ca = sin(angle), cos(angle)
    radius = hypot(x*ca, z*sa-y*ca)
    if radius <= .0009:
        return None
    a0 = atan2(x*ca, z*sa-y*ca)
    a = a0
    for _ in range(3):  # 17.4 mm shoulder offset minus 16.5 mm to the grip centre
        a = a0 + asin(.0009 * hypot(ca, sa*sin(a)) / radius)
    b = -pi + atan2(sa*sin(a), ca)
    r = x*sin(a) - y*cos(a) - .040
    h = -(sin(b)*(x*cos(a)+y*sin(a)) + cos(b)*z)
    length = hypot(.08562296, .00035618)
    u = (r*r + h*h - .050**2 - length**2) / (.1*length)
    if abs(u) >= 1:
        return None
    wrist = acos(u)
    elbow = atan2(h, r) - atan2(length*sin(wrist), .05+length*cos(wrist))
    q = np.array([a, b, elbow, wrist-atan2(.00035618, .08562296)])
    yaw_min = TURN_YAW_MIN if extended else ARM_LO[0]
    return q if a >= yaw_min and (q[1:] >= ARM_LO[1:]).all() and (q <= ARM_HI).all() else None


def ease(a, b, u):
    u = min(1., max(0., u))
    return a + (b-a)*u*u*(3-2*u)


def bounded(v):
    return v / max(1., np.linalg.norm(v))


class CarryStep:
    """Experimental leg targets for the stride policy. Opt in via metadata.
    One continuous phase survives reversals and changes in direction.
    """
    # Inverse toe Jacobians about the carry pose in rad/mm for forward,
    # sideways and up. Reflect for the right side. Order LM, LR, RM, RR.
    middle = np.array([[-.0069,-.0032,.0075],[.0033,-.0066,.0155],[0.,.0188,-.0133]])
    rear = np.array([[-.0128,-.0016,-.0019],[-.0033,.0061,.0073],[0.,.0315,-.0198]])
    # Shift the middle supports during lift, so the operator can turn
    # the loaded claw without holding the wide offer stance. These are
    # linearized toe displacements. The actual toe path is curved.
    stance = np.array([14.,-26.,-2.]) @ middle
    rear_ik_damping = np.eye(3)*.000025

    def __init__(self,joints, *, curved_side=False, eased_push=False, eased_return=False,
                 side_heading_gain=0., diagonal_curve_gain=0., relieve_diagonal_load=False,
                 longer_forward_stance=False, rear_side_ik=False, longer_side_stance=False,
                 adapt_side_stroke=False, lateral_entry_phase=0., rear_push_phase=0., forward_balance=False,
                 longer_straight_step=False, longer_reverse_step=False, forward_support_step=False):
        self.shoulder = joints.index("RF_J0_joint")
        self.curved_side = curved_side
        self.eased_push = eased_push
        self.eased_return = eased_return
        self.side_heading_gain = side_heading_gain
        self.diagonal_curve_gain = diagonal_curve_gain
        self.relieve_diagonal_load = relieve_diagonal_load
        self.longer_forward_stance = longer_forward_stance
        self.rear_side_ik = rear_side_ik
        self.longer_side_stance = longer_side_stance
        self.adapt_side_stroke = adapt_side_stroke
        self.lateral_entry_phase = lateral_entry_phase
        self.rear_push_phase = rear_push_phase
        self.forward_balance = forward_balance
        self.longer_straight_step = longer_straight_step
        self.longer_reverse_step = longer_reverse_step
        self.reverse_step_mix = 0.
        self.forward_support_step = forward_support_step
        self.forward_support_mix = 0.
        self.ease_rear = False
        self.five_walk = False
        self.reverse_claw = False
        self.delayed_lift = False
        self.lateral_claw = False
        self.share_load = False
        self.ease_loaded_turn = False
        self.fifth = False
        self.deploy = 0.
        self.rear_right_hip = joints.index("RR_J0_joint")
        self.forward_stance_mix = 0.
        self.side_stance_mix = 0.
        self.axes = [([joints.index(f"{leg}_J{i}_joint") for i in range(3)],side,pair,leg[1]=="M")
                     for leg,side,pair in (("LM",1,1),("LR",1,-1),("RM",-1,-1),("RR",-1,1))]
        self.mix = self.trim = self.phase = 0.
        self.hip_symmetry = 0.
        self.steer = np.zeros(3)
        self.brake_reverse = False
        self.reverse_fade = 0.
        self.middle_knees = [ids[2] for ids,_,_,middle in self.axes if middle]
        self.diagonal_direction = np.zeros(2)
        self.diagonal_time = self.knee_error_sq = self.cadence_mix = 0.
        self.ease_cadence = False
        self.side_tracking_s = self.side_tracking_mix = 0.
        self.side_knee_error = np.zeros(2)
        self.ease_side_stroke = False

    def set_stance(self, pose):
        for ids,side,_,middle in self.axes:
            if middle:
                pose[ids] += side*self.stance

    def update_cadence(self, command, q, previous_target, valid, dt):
        if not self.relieve_diagonal_load:
            return
        fwd, side, turn = command
        magnitude = np.linalg.norm(command[:2])
        knees = self.middle_knees
        fresh_knees = valid[knees].all()
        if self.adapt_side_stroke:
            lateral = abs(side) >= .4 and max(abs(fwd), abs(turn)) <= .07 and fresh_knees
            if lateral:
                self.side_tracking_s += dt
                left, right = abs(q[knees] - previous_target[knees])
                error = np.array([abs(left-right), left+right])
                self.side_knee_error += (error-self.side_knee_error)*dt/(.55+dt)
                # Common tracking error changes with write timing. The
                # unequal part rose when one planted knee resisted a stroke.
                difference, total = self.side_knee_error
                self.ease_side_stroke |= self.side_tracking_s >= .9 and total >= .035 and difference >= .35*total
            else:
                self.side_tracking_s = 0.
                self.side_knee_error[:] = 0.
                self.ease_side_stroke = False
            self.side_tracking_mix += float(np.clip(float(self.ease_side_stroke)-self.side_tracking_mix,-dt/.45,dt/.45))
        diagonal = (fwd > .1 and abs(side) > .1 and abs(turn) < .2 and magnitude > .5 and fresh_knees)
        direction = command[:2]/max(.001,magnitude)
        self.diagonal_time = self.diagonal_time+dt if diagonal and direction @ self.diagonal_direction > .9 else 0.
        self.diagonal_direction = direction
        if diagonal and self.diagonal_time >= 1.:
            # Use sustained encoder lag as evidence that the toes are working
            # against the floor. Start-up errors can be large on either surface.
            error = float(abs(q[knees]-previous_target[knees]).max())
            self.knee_error_sq += (error**2-self.knee_error_sq)*dt/(.45+dt)
            self.ease_cadence |= self.knee_error_sq**.5 >= .095
        else:
            self.knee_error_sq = 0.
            self.ease_cadence = False
        self.cadence_mix += float(np.clip(float(self.ease_cadence)-self.cadence_mix,-dt/.45,dt/.45))

    @staticmethod
    def _rear_push(swing):
        """Keep the stroke endpoints and ease acceleration at both ends of stance."""
        edge = .27
        progress = .5 - asin(np.clip(swing, -1., 1.)) / pi
        half = min(progress, 1. - progress)
        travelled = (.5 * (half - edge / pi * sin(pi * half / edge))
                     if half < edge else half - edge / 2.)
        return copysign(1. - 2. * travelled / (1. - edge), .5 - progress)

    @staticmethod
    def _rear_toe(q, side, *, with_jacobian=False):
        """Rear toe relative to the hip in metres, for model 1dc788e9c9f3d029."""
        yaw, thigh, knee = q
        c0,s0 = cos(yaw),sin(yaw)
        c1,s1 = cos(thigh),sin(thigh)
        c12,s12 = cos(thigh+knee),sin(thigh+knee)
        upper = side*.05
        lower = side*.08854999
        # The toe in the compiled model is almost directly in the pitch plane.
        pitch_plane_x = -.00000005
        toe_z = -.00000001
        y = side*.055 + upper*c1 + lower*c12 - toe_z*s12
        z = upper*s1 + lower*s12 + toe_z*c12
        xyz = np.array([c0*pitch_plane_x-s0*y,s0*pitch_plane_x+c0*y,z])
        if not with_jacobian:
            return xyz
        dy2 = -lower*s12-toe_z*c12
        dz2 = lower*c12-toe_z*s12
        dy1 = dy2-upper*s1
        dz1 = dz2+upper*c1
        return xyz,np.array([[-xyz[1],-s0*dy1,-s0*dy2],
                              [xyz[0],c0*dy1,c0*dy2],[0.,dz1,dz2]])

    def _rear_side_target(self, target, side, lateral_mm, strength):
        lateral = np.array([0.,self.mix*lateral_mm,0.])
        base = target - side*(lateral @ self.rear)
        lateral[1] *= side*1.18
        desired = self._rear_toe(base,side) + lateral*.001
        revised = target.copy()
        for _ in range(2):
            position,jac = self._rear_toe(revised,side,with_jacobian=True)
            correction = jac.T @ np.linalg.solve(jac @ jac.T + self.rear_ik_damping,desired-position)
            revised += np.clip(correction,-.10,.10)
        return target + strength*(revised-target)

    @staticmethod
    def _moderate_step_mix(previous, command, direction, dt):
        requested = 0.
        if command is not None:
            stick = direction * command[0]
            axial = min(1., max(0., (stick - .24) / .20), max(0., (.72 - stick) / .16))
            requested = axial * max(0., 1. - (abs(command[1]) + abs(command[2]))/.20)
        return previous + float(np.clip(requested - previous, -dt/.20, dt/.20))

    # Move the empty left claw past the right fingers before unfolding.
    # Direct interpolation through this corner hit the prop at 45 degrees.
    elbow_clear = np.array([-.80,-2.4,-.44,-1.1,-.02])
    brace = np.array([-1.02,-.87873,.123,-1.21,-.02])
    # Local inverse Jacobian at the supporting claw, in radians/mm.
    pad = np.array([[-.0092,.00386,.00419],[.00158,.00163,-.01173],
                    [-.00082,.00269,.00489],[.01481,.00198,-.00783]])

    def prepare_turn(self, command, dt):
        turn = abs(command[2]) if command is not None else 0.
        # Ignore the small yaw component of a nominally straight stick.
        requested = turn >= (.10 if self.deploy else .16)
        self.deploy = min(1., self.deploy+1.55*dt) if requested else max(0., self.deploy-1.05*dt)
        if requested:
            command = command.copy()
            command[2] *= ease(0., 1., (self.deploy-.95)/.05)
        return command

    def supporting_claw(self, folded):
        u = self.deploy
        pose = ease(ease(folded,self.elbow_clear,u*2.7),self.brace,(u-.34)/.66)
        if u > .8:
            f,y,r = self.steer
            swing = -sin(self.phase)
            stroke = [swing*(12*f-4*r),swing*(10*y+14*r),9*max(0.,-cos(self.phase))**2]
            pose[:4] += (5*u-4.)*self.mix*(self.walking_pad @ stroke)
        pose[3] = max(-1.45, pose[3])
        return pose

    walking_pose = np.array([-1.02,-.855,.123,-1.30,-.18])
    walking_pad = np.array([[-.0083,.00529,.00406],[.00327,.00165,-.01213],
                            [-.00136,.00254,.00665],[.01629,-.00069,-.00917]])

    def lift_phase(self):
        # The reverse swing occupies the first 30% of each cycle, so
        # its lift apex is 0.15 turns after the forward lift apex.
        return self.phase - .30*pi*self.reverse_step_mix if self.ease_rear else self.phase

    @staticmethod
    def rear_yaw(yaw):
        # Round into the inward yaw stop instead of hitting it at full
        # speed. The outer branches meet the quadratic with matching slope.
        stop, width = -.10, .20
        if yaw >= stop + width:
            return yaw
        return stop + max(0., yaw-stop+width)**2 / (4.*width)

    def walking_claw(self):
        f,y,r = self.steer
        pose = self.walking_pose.copy()
        p = self.lift_phase()
        # Match the free pad's lateral sweep to the loaded sidestep.
        # Use the same ramp as the legs and leave pure yaw unchanged.
        lateral = 9. + 14.*self.side_stance_mix if self.lateral_claw else 9.
        stroke = [-sin(p)*(14*f-4*r),-sin(p)*(lateral*y+13*r),10*max(0.,-cos(p))**2]
        pose[:4] += self.mix*(self.walking_pad @ stroke)
        pose[3] = max(-1.45, pose[3])
        if self.reverse_claw and f < 0.:
            # Match the reverse diagonal's 30% swing and 70% push.
            # Delay the horizontal sweep by 5% of a cycle so the pad
            # can unload before moving back. Keep the original lift.
            cycle = (self.phase/(2*pi) + .5 - .05) % 1.
            sweep = -cos(pi*cycle/.30) if cycle < .30 else 1.-2.*(cycle-.30)/.70
            dx = (sweep + sin(p))*(14*f-4*r)
            pose[:4] += self.mix*ease(0.,1.,-f)*(self.walking_pad[:,0]*dx)
            pose[3] = max(-1.45, pose[3])
        if self.share_load:
            # When moving left the pad can stay planted during the outward
            # sweep. Raise it in swing and match the wider lateral stroke.
            scale = self.mix*self.side_stance_mix*min(1., max(0., y))
            pose[:4] += scale*(self.walking_pad @ [0., -4.*sin(p)*y, 5.*max(0., -cos(p))**2])
            pose[3] = max(-1.45, pose[3])
        if self.ease_loaded_turn:
            # Reduce shoulder sweep while pivoting on the planted pad.
            # Fade out as the lateral step takes over.
            turn = min(1., abs(r))*(1.-self.side_stance_mix)
            pose[0] += (self.walking_pose[0]-pose[0])*.20*turn
        return pose

    def apply(self, target, reference, command, yaw_rate, dt, *, rotated_forward=0.):
        active = command is not None and command.any()
        # At full clockwise rotation the right hip has a shorter stroke.
        # Counter its yaw bias only when translating along the body axis.
        tucked = float(np.clip((.65-reference[self.shoulder])/.40,0.,1.))
        if active:
            if not self.mix:
                self.phase = pi/2 if command[0] <= 0. or abs(command[2]) > .1 else 3*pi/2
                # Set the first planted pair before the stick ramp reaches
                # full speed. Keep diagonal and turning entries on their own path.
                if abs(command[1]) > 4.*max(abs(command[0]),abs(command[2])):
                    self.phase += self.lateral_entry_phase
            self.trim = float(np.clip(self.trim+2.*dt*(command[2]-yaw_rate),-.55,.55))
            aim = command.copy()
            aim[2] += self.trim - (.36 if self.five_walk and command[0] > 0 else .60 if self.five_walk else .5)*tucked*min(1.,2.*abs(command[0]))
            # Counter the heading drift of a lateral stroke. Fade it out
            # as the operator asks for forward travel or a deliberate turn.
            side_only = max(0., 1. - max(abs(command[0]), abs(command[2])) / .15)
            heading_gain = .5 if self.share_load and command[1] > 0 else self.side_heading_gain
            aim[2] += heading_gain * command[1] * side_only
            if self.brake_reverse:
                # The planted diagonal is still pushing backwards at a
                # reversal. Restore both trim axes together after braking.
                self.reverse_fade = (1. if self.steer[0] < -.05 else
                                     max(0., self.reverse_fade - dt/.65))
            if rotated_forward:
                # With the load rotated, turning alone corrects heading but
                # increases rightward drift. Pair it with a lateral stroke
                # before normalisation and the existing steering slew limit.
                weight = rotated_forward * max(0., command[0]) * max(
                    0., 1. - abs(command[2]) - abs(command[1]))
                weight *= 1. - self.reverse_fade
                aim[2] += .25 * weight
                aim[1] += .22 * weight
            aim = 2.*aim/max(1.,1.65*np.linalg.norm(aim))
            if self.brake_reverse and rotated_forward and command[0] > .55 and self.steer[0] < 0.:
                # Only brake the negative command faster. Acceleration past
                # zero, joint speed limits and torque ceilings stay unchanged.
                self.steer[0] = min(0., self.steer[0] + 4.*dt*rotated_forward)
            self.steer += np.clip(aim-self.steer,-7.*dt,7.*dt)
        self.mix = min(1.,max(0.,self.mix + (2. if active else -3.)*dt))
        if not self.mix:
            self.steer[:] = 0.
            self.trim = 0.
            self.reverse_fade = 0.
        fwd,sideways,turn = self.steer
        if self.forward_support_step:
            self.forward_support_mix = self._moderate_step_mix(self.forward_support_mix, command, 1., dt)
            sideways += (.13 if self.five_walk else .03) * self.forward_support_mix
        hz = 1.65 + .45*min(1.,abs(fwd))
        if self.curved_side:
            hz += .17*min(1.,abs(sideways))
        diagonal_weight = min(1., max(0.,fwd)*abs(sideways)/.40)
        hz *= 1. + diagonal_weight*self.cadence_mix*(.90-1.)
        forward_weight = max(0., 1. - 2. * (abs(sideways) + abs(turn))) if self.eased_push and fwd > 0. else 0.
        if self.longer_forward_stance:
            requested = 0.
            if active and command[0] > .55:
                straight = max(0., 1. - 2. * (abs(command[1]) + abs(command[2])))
                requested = min(1., (command[0]-.55)/.30) * straight
            # Keep the planted stroke through the first part of braking
            # when the operator releases the stick or changes direction.
            self.forward_stance_mix = max(requested, self.forward_stance_mix-dt/.18)
        strong_forward = self.forward_stance_mix
        hz *= 1. + strong_forward * min(1.,max(0.,fwd)) * (.99590-1.)
        forward_blend = strong_forward * forward_weight
        forward_stride = 21. * (1. + forward_blend * (.99785-1.))
        if self.longer_straight_step:
            # Increase sweep and reduce cadence together for a longer step at the same requested speed.
            stroke_scale = 1. + .06 * strong_forward
            reach = self.forward_support_mix if self.fifth else 0.
            forward_stride *= stroke_scale + .25*reach
            hz /= stroke_scale + .18*reach
        if self.longer_reverse_step:
            self.reverse_step_mix = self._moderate_step_mix(self.reverse_step_mix, command, -1., dt)
            # Ease in a slightly longer, slower step over the moderate reverse range.
            reverse_scale = 1. + .03*self.reverse_step_mix
            forward_stride *= reverse_scale
            hz /= reverse_scale
        if self.five_walk:
            forward_stride *= 1.21
            hz *= .83
        self.phase = (self.phase + 2*pi*hz*dt) % (2*pi)
        sine,cosine = sin(self.phase),cos(self.phase)
        lift_cosine = cos(self.lift_phase())
        middle_lift = (cos(self.lift_phase() - .35*ease(0.,1.,fwd))
                       if self.delayed_lift else lift_cosine)
        reverse = float(np.clip(-2.5*fwd,0.,1.))
        # During reverse the sinusoidal path spent too little of each
        # cycle pushing on planted feet. Blend into a 70% stance cycle
        # without resetting phase when the stick crosses zero.
        # Compensate for the shortened right hip stroke only when the
        # arm intrudes on that stroke. With the arm centred, this bias
        # caused lateral drift in the recorded reverse and turn.
        sideways -= .15*reverse*tucked
        load_share = 0.
        if self.forward_balance:
            # Bias a strong forward stroke left and shift some support
            # from the left middle foot to the left rear.
            sideways += .09*forward_blend
            load_share = strong_forward * min(1., abs(fwd)+abs(sideways)) * (1.-.7*min(1.,abs(turn)))
        diagonal = 0.
        if active and command[0] > 0. and command[1]:
            # At strong input the existing arc makes better forward progress.
            magnitude = hypot(command[0], command[1])
            fade = max(0., min(1., (.75-magnitude)/.17))
            diagonal = min(1., command[0]*abs(command[1])/.10) * fade
        rear_ik_strength = 0.
        if self.rear_side_ik and active and abs(command[1]) > .12:
            lateral_strength = min(1., (abs(command[1])-.12)/.28)
            pure_side = max(0., 1.-2.*(abs(command[0])+abs(command[2])))
            rear_ik_strength = lateral_strength*pure_side*self.mix
        if self.longer_side_stance:
            requested = 0.
            if active:
                requested = min(1., max(0., (abs(command[1])-.12)/.28))
                requested *= max(0., 1.-2.*(abs(command[0])+abs(command[2])))
            step = dt/.18
            self.side_stance_mix += float(np.clip(requested-self.side_stance_mix,-step,step))
            if sideways < 0. or self.lateral_claw or self.share_load:
                sideways *= 1. + self.side_stance_mix*(1.12-1.)
        for ids,side,pair,middle in self.axes:
            # Yaw is tangent to the foot's arc about the body. The rear
            # pair is behind the centre so its lateral term reverses.
            swing = pair*sine
            z = 4.*max(0.,pair*lift_cosine)**2
            lifting, planted = pair*cosine > 0., pair*cosine < 0.
            if forward_blend:
                # Lengthen ground contact without changing which diagonal
                # leads. This profile was fit with a held 60 g prop.
                cycle = (self.phase/(2*pi) + (.25 if pair > 0 else .75)) % 1.
                swing_fraction = .50 - forward_blend*(.61046-.50)
                lifting = cycle < swing_fraction
                planted = not lifting
                if lifting:
                    u = cycle/swing_fraction
                    swing,z = -cos(pi*u),4.*sin(pi*u)**2
                else:
                    swing,z = cos(pi*(cycle-swing_fraction)/(1.-swing_fraction)),0.
            if reverse:
                cycle = (self.phase/(2*pi) + (.5 if pair < 0 else 0.)) % 1.
                if cycle < .30:
                    u = cycle/.30
                    sweep = -cos(pi*u)
                    lift = 3.3*sin(pi*u)**2
                else:
                    sweep = 1.-2.*(cycle-.30)/.70
                    lift = 0.
                swing += reverse*(sweep-swing)
                z += reverse*(lift-z)
            if self.side_stance_mix:
                # The diagonal pairs spend longer planted during a pure
                # sidestep, with a shorter unloaded return.
                cycle = (self.phase/(2*pi) + (.25 if pair > 0 else .75)) % 1.
                if middle and self.side_tracking_mix:
                    cycle = (cycle + .05*self.side_tracking_mix) % 1.
                swing_fraction = 1.-.66
                if cycle < swing_fraction:
                    u = cycle/swing_fraction
                    side_swing,side_lift = -cos(pi*u),4.*sin(pi*u)**2
                else:
                    u = (cycle-swing_fraction)/.66
                    side_swing,side_lift = cos(pi*u),0.
                swing += self.side_stance_mix*(side_swing-swing)
                z += self.side_stance_mix*(side_lift-z)
            x = swing*(forward_stride*fwd - side*(14. if middle else 10.)*turn)
            if self.eased_return and forward_weight and active and command[0] > .1 and middle and lifting:
                # Retain the stroke endpoints while moving the toe most quickly near its lift apex.
                u = .5 + asin(np.clip(swing, -1., 1.)) / pi
                travel = u**3 * (10. + u*(-15. + 6.*u))
                x += forward_stride*fwd * forward_weight * (2.*travel - 1. - swing)
            width = 13. if self.curved_side else 12.
            y = swing*side*(width*sideways + (7.7 if middle else -7.)*turn)
            if self.ease_rear and not middle:
                # The trailing rear knee loads up against a planted toe
                # on forward diagonals. Ease its lateral reach only.
                y *= 1. - .65 * diagonal_weight * max(0., -side*sideways)
            if self.curved_side and middle:
                # Bring the sideways step closer to the hip's arc. A purely
                # lateral stroke takes more knee motion while the toe is loaded.
                curve = .56 + .28*self.side_tracking_mix*self.side_stance_mix
                if planted:
                    # During a forward diagonal, follow the arc more closely
                    # on the planted stroke. Keep the return path unchanged.
                    curve += self.diagonal_curve_gain * cosine**2 * diagonal
                x -= curve*swing*side*width*sideways
            if forward_weight and not middle:
                # Shorten rear reach during forward travel and fade the
                # change as turn or sidestep input increases.
                z += (4. - strong_forward*.74335) * min(fwd, 1.) * forward_weight
                if planted:
                    push_input = swing
                    if self.rear_push_phase and forward_blend:
                        u_plant = (cycle - swing_fraction) / (1. - swing_fraction)
                        # Shift the strongest part of the rear push while keeping both endpoints.
                        u_shift = u_plant - side*self.rear_push_phase*forward_blend*sin(pi*u_plant)**2
                        push_input = cos(pi*u_shift)
                    stroke = swing + forward_weight * (self._rear_push(push_input) - swing)
                    x = stroke*forward_stride*fwd - swing*side*10.*turn
            if middle and side < 0:
                z += tucked
            z += forward_blend * (-2.41104 if middle else 2.41104)
            if not middle and side > 0.:
                z -= load_share
            if self.longer_straight_step:
                z -= 2. * strong_forward
            if self.forward_support_step:
                # Move the rear supports back slightly and bias height toward the middle pair.
                z -= (1. if middle else -1.) * self.forward_support_mix
                if not middle:
                    x -= 3. * self.forward_support_mix
            if self.five_walk:
                z += (10. if middle else 4.)*max(0.,pair*(middle_lift if middle else lift_cosine))**2
            offset = ((x+13., y-34., z-1.) if middle else (x+10.,y,z))
            delta = side*(offset @ self.middle - self.stance if middle else offset @ self.rear)
            # On release land back at the carry reference. Do not feed the
            # full network residual back into a nearly stationary foot.
            residual = target[ids]-reference[ids]
            target[ids] = reference[ids]+self.mix*(delta+.02*residual)
            if self.ease_rear and not middle:
                target[ids[0]] = side*self.rear_yaw(side*target[ids[0]])
            if rear_ik_strength and not middle:
                target[ids] = self._rear_side_target(target[ids],side,swing*side*width*sideways,rear_ik_strength)
        if self.share_load:
            # The loaded left knees start their return while still bearing
            # weight. Ease just the affected stroke toward the carry pose.
            lm, lr = self.axes[0][0][2], self.axes[1][0][2]
            rightward = self.side_stance_mix*min(1., max(0., -self.steer[1]))
            target[lm] += (reference[lm]-target[lm])*.08*self.forward_stance_mix
            target[lr] += (reference[lr]-target[lr])*.12*rightward
            target[self.axes[1][0][1]] += .06*self.mix*rightward*max(0., -cosine)**2
        if self.ease_loaded_turn:
            # Ease the forward reversal at the knees and rear hips. Keep
            # all timing and drive settings independent of supply voltage.
            lm, lr, rm, rr = (ids for ids, _, _, _ in self.axes)
            for joint, scale in ((lm[2], .085), (lr[0], .04), (rr[0], .07), (rm[2], .06)):
                target[joint] += (reference[joint]-target[joint])*scale*self.forward_stance_mix
            leftward = self.side_stance_mix*min(1., max(0., self.steer[1]))
            target[rr[2]] += (reference[rr[2]]-target[rr[2]])*.12*leftward
        if self.curved_side:
            # Match the fore-aft reach of the two middle hips for straight
            # travel. Fade the correction away during sidesteps and turns.
            straight = 0.
            if active and abs(command[0]) > .05:
                straight = max(0.,1.-(abs(command[1])+abs(command[2]))/.15)
            self.hip_symmetry += float(np.clip(straight-self.hip_symmetry,-7.*dt,7.*dt))
            left = self.axes[0][0][0]
            cap = -clear_hip(reference[self.shoulder])
            target[left] += .65*self.mix*self.hip_symmetry*max(0.,cap-target[left])


class Handover:
    """The operator advances each step. No timer can request grip, lift or release."""
    def __init__(self, meta):
        if (meta["task"] not in TASKS or meta["stages"] != ["offer", "grip"]
                or meta.get("model_hash") != "1dc788e9c9f3d029"):
            raise ValueError("unsupported staged policy")
        self.arm = [meta["joints"].index(f"RF_J{i}_joint") for i in range(4)]
        self.finger = meta["joints"].index("RF_J4_joint")
        self.hip = meta["joints"].index("RM_J0_joint")
        self.right_middle_lift = meta["joints"].index("RM_J1_joint")
        self.yaw = None
        self.hip_angle = None
        self.finger_angle = None
        self.long_step = meta["task"] == "grasp-block-stride"
        offer_timing = meta.get("carry_offer")
        if offer_timing is not None and (offer_timing not in ("paced-right", "ramp-right") or not self.long_step):
            raise ValueError("unsupported Carry offer timing")
        self.paced_offer = offer_timing is not None
        self.ramped_offer = offer_timing == "ramp-right"
        profile = meta.get("carry_step")
        split_push = profile == "alternating-v9"
        self.drop_straight = solve_tip([.100, -.020, .221, .8])
        # A rolling handle can catch the empty palm during the v21 return.
        # Place it 6 mm farther forward at full rotation, keeping the
        # straight wrist endpoint and jaw opening time unchanged.
        self.drop_wide = solve_tip([.155, -.020, .185, .8])
        lateral_claw = profile == "alternating-v25"
        self.clear_offer = profile in ("alternating-v26", "alternating-v27", "alternating-v28")
        self.support_history = [] if self.clear_offer or lateral_claw or profile == "alternating-v24" else None
        self.smooth_hip = self.support_history is not None or profile in ("alternating-v22", "alternating-v23")
        brake_reverse = self.smooth_hip or profile == "alternating-v21"
        self.drop_extended = solve_tip([.155, -.020, .191, .8]) if brake_reverse else None
        self.drop_pose = self.drop_straight
        self.drop_mix = 0.
        self.auto_delivery = False
        self.correct_heading = brake_reverse or profile == "alternating-v20"
        self.planted_offer = self.correct_heading or profile == "alternating-v19"
        self.early_support = self.planted_offer or profile == "alternating-v18"
        self.unload_pad = self.early_support or profile in ("alternating-v16", "alternating-v17")
        self.five_walk = self.unload_pad or profile == "alternating-v15"
        self.fifth = self.five_walk or profile == "alternating-v14"
        forward_support_step = self.fifth or profile == "alternating-v13"
        longer_reverse_step = forward_support_step or profile == "alternating-v12"
        longer_straight_step = longer_reverse_step or profile == "alternating-v11"
        forward_balance = longer_straight_step or profile == "alternating-v10"
        adaptive_side = split_push or forward_balance or profile in ("alternating-v7", "alternating-v8")
        longer_side = adaptive_side or profile == "alternating-v6"
        forward_stance = longer_side or profile in ("alternating-v4", "alternating-v5")
        eased_push = forward_stance or profile in ("alternating-v2", "alternating-v3")
        fine_steering = forward_stance or profile == "alternating-v2"
        if profile is not None and (not self.long_step or (profile != "alternating-v1" and not eased_push)):
            raise ValueError("unsupported carry step")
        rotation = meta.get("carry_rotation")
        if rotation is not None and (rotation != "lowered" or not self.long_step):
            raise ValueError("unsupported carry rotation")
        self.lowered_rotation = rotation == "lowered"
        if eased_push and not self.lowered_rotation:
            raise ValueError(f"{profile} requires the lowered carry rotation")
        # Allow finer steering for the eased profile tested with quarter-stick input.
        self.steering_deadband = .18 if fine_steering else .30
        self.fine_steering_time = 0.
        self.step = (CarryStep(meta["joints"], curved_side=self.lowered_rotation, eased_push=eased_push,
                               eased_return=profile == "alternating-v3",
                               side_heading_gain=.55 if lateral_claw else .4 if fine_steering else 0.,
                               diagonal_curve_gain=.18 if fine_steering else 0.,
                               relieve_diagonal_load=fine_steering,
                               longer_forward_stance=forward_stance,
                               rear_side_ik=longer_side or profile == "alternating-v5",
                               longer_side_stance=longer_side,
                               adapt_side_stroke=adaptive_side,
                               lateral_entry_phase=-1.2 if split_push or forward_balance or profile == "alternating-v8" else 0.,
                               rear_push_phase=.06 if split_push else 0., forward_balance=forward_balance,
                               longer_straight_step=longer_straight_step, longer_reverse_step=longer_reverse_step,
                               forward_support_step=forward_support_step)
                     if profile else None)
        if self.step:
            self.step.ease_rear = self.early_support or profile == "alternating-v17"
            self.step.fifth = self.fifth
            self.step.five_walk = self.five_walk
            self.step.delayed_lift = self.support_history is not None
            self.step.lateral_claw = lateral_claw
            self.step.share_load = profile in ("alternating-v27", "alternating-v28")
            self.step.ease_loaded_turn = profile == "alternating-v28"
            self.step.reverse_claw = self.step.delayed_lift or profile == "alternating-v23"
            self.step.brake_reverse = brake_reverse
        self.free = [meta["joints"].index(f"LF_J{i}_joint") for i in range(5)]
        # Keep the free pad off the floor until the shoulder has swung into place.
        self.offer_arc = (self.free[:4], 8. * CarryStep.walking_pad[:, 2]) if self.clear_offer else None
        self.finger_valid = False
        self.last_grip = None
        self.grip_warning_enabled = False
        self.grip_nearly_closed = False
        self.closed_time = 0.
        self.inward_limit = -1.
        self.legs = [i for i,joint in enumerate(meta["joints"]) if joint[1] in "MR"]
        self.leg_gain = self.braking = 0.
        self.home = np.array(meta["home"], float)
        keys = meta["stage_keys"]
        offer, = keys["offer"]
        shut, wait, carry = keys["grip"]
        self.offer, self.shut, self.carry = [np.array(x["pose"],float) for x in (offer, shut, carry)]
        self.carry[self.arm] = solve_tip(CENTER)
        if self.long_step:
            self.carry[self.free] = self.step.walking_pose if self.five_walk else FREE_ARM
        if self.step is not None:
            self.step.set_stance(self.carry)
        self.walk_at = float(meta["walk_after_s"])
        self.reverse_limit = .75 if meta["task"] == TASK else 1.6/2.6
        if ([k["at"] for k in (offer,shut,wait,carry)] != [1.,.35,1.3,2.4]
                or self.walk_at != 2.8 or self.offer[self.finger] != .6
                or not np.array_equal(self.shut,wait["pose"])
                or not all(a.shape == self.home.shape and np.isfinite(a).all()
                           for a in (self.offer,self.shut,self.carry))):
            raise ValueError("unknown handover schedule")
        self.reference = self.home.copy()
        self.owner = None
        self.phase = "offering"
        self.retry_offer = False
        self.t = self.idle = self.stage_time = 0.
        self.offset = np.zeros(4)
        self.speed = np.zeros(4)
        self.velocity = np.zeros(4)
        self.centering = False

    def plant_for_handover(self):
        """Use one supported stance for offer, grip and handback from claws-down."""
        if not self.planted_offer or self.phase != "offering" or self.t:
            raise ValueError("supported offer needs a fresh v19 handover")
        # Keep the offer stance wide enough for the right upper arm.
        # Move the middle pair only during Lift, after the arm clears.
        for pose in (self.home, self.offer, self.shut):
            pose[self.free] = self.carry[self.free]
        self.reference = self.home.copy()

    def accepts_steering(self, magnitude, dt):
        if self.steering_deadband <= magnitude < .30:
            # Confirm a light input before stepping. Passing through this range
            # on release or reversal must not start another loaded step.
            self.fine_steering_time = min(.30, self.fine_steering_time + dt)
            return self.fine_steering_time >= .30
        self.fine_steering_time = 0.
        return magnitude >= .30

    @property
    def observation(self):
        return [float(self.phase not in ("offering","ready","opening","open")), min(1., self.stage_time / 3.)]

    @property
    def actions(self):
        if self.phase == "carry":
            return ["center"] + (["present", "drop_return" if self.auto_delivery else "drop"] if self.idle >= .4 and not self.leg_gain and not self.centering
                                  and not (self.fifth and self.step.deploy) else [])
        return {"ready":["grip","finish"], "gripped":["lift","open"], "presented":["open"],
                "dropped":["clear"], "open":["finish"]}.get(self.phase, [])

    def start_toss(self, target):
        # Only from the stationary fifth-foot carry. Do not silently drop
        # an offset, open, or unconfirmed grip into the throwing trajectory.
        if (not self.five_walk or not self.auto_delivery or "drop_return" not in self.actions
                or self.grip_nearly_closed or not self.finger_valid or self.finger_angle < .08
                or np.max(np.abs(self.offset)) > .005 or self.speed.any()):
            return False
        self.toss_source = target.copy()
        self.toss_frame = 0
        self.phase = "throwing"
        return True

    def toss_target(self, last):
        """Forward race throw at 50 Hz. The controller applies its normal limits."""
        frame = self.toss_frame - 31
        target = self.toss_source.copy()
        wind = np.array([0.62117475, -3.55093703, 1.38978334, 1.02208379])
        follow = np.array([0.50564167, -3.06715792, .04462897, .08608824])
        arm = ease(target[self.arm], wind, (frame + 32) / 27)
        if frame >= 0:
            arm = ease(follow, target[self.arm], (frame - 18) / 32)
        target[self.arm] = last[self.arm] + np.clip(arm - last[self.arm], -.127095, .127095)
        if frame >= 3:
            jaw = .973991 if frame < 18 else .6
            target[self.finger] = last[self.finger] + np.clip(jaw-last[self.finger], -.19, .19)
        return target

    def delivery_curve(self, start, goal):
        """Overlap the empty right arm swing and stance change around a planted left pad."""
        right = self.arm + [self.finger]
        # Match the empty-claw arc to the actual reach. A wider drop
        # needs more lift and less yaw to clear a rolling handle.
        yaw = ease(.08, .06, self.drop_mix)
        lift = ease(.20, .28, self.drop_mix)
        # Spread the same middle-leg lift around the 0.74 s apex as
        # the rotated load moves farther forward. Keep both endpoints.
        rotation = rotated_fraction(self.offset[3]*TRAVEL[3]) if self.drop_extended is not None else 0.
        extra = .04*rotation
        knees = [ids[1] for ids,_,_,middle in self.step.axes if middle]
        def curve(t):
            q = ease(start, goal, (t-.32)/.72)
            q[right] = ease(start[right], goal[right], t/.67)
            q[self.finger] = ease(start[self.finger], goal[self.finger], (t-.12)/.40)
            q[self.free] = ease(start[self.free],goal[self.free],(t-.16)/.50)
            # Unload the middle legs while the second diagonal replants.
            # Too little lift leaves the middle knees loaded into Hold.
            amplitude = .09 if self.planted_offer else .07
            u = (t-(.49-extra))/(.50+2.*extra)
            if 0. < u < 1.:
                q[knees] += np.array([amplitude,-amplitude])*sin(pi*u)**2
            if self.planted_offer:
                # The stance change alone moves the body 36–46 mm onto
                # the delivered prop. Draw back while lifting the empty
                # palm clear of the right middle calf, then replant in pairs.
                if t < .44:
                    q[self.arm[0]] += yaw*sin(pi*t/.44)**2
                if t < .40:
                    q[self.arm[2]] += lift*sin(pi*t/.40)**2
                # With the v22 wrist path the palm can brush the falling
                # handle around 0.1 s. Clear it before swinging home.
                if self.smooth_hip and rotation and 0. < t < .24:
                    clearance = rotation*sin(pi*t/.24)**2
                    q[self.arm[0]] -= .045*clearance
                    q[self.arm[2]] += .03*clearance
                shift = ease(0., 1., t/.26)
                for ids, side, pair, middle in self.step.axes:
                    phase = (t - .26 - (.26 if pair == 1 else 0.))/.28
                    forward_mm = 18.*(shift - ease(0., 1., phase))
                    lift_mm = 3.*sin(pi*phase)**2 if 0. < phase < 1. else 0.
                    jac = self.step.middle if middle else self.step.rear
                    q[ids] += side*(np.array([forward_mm, 0., lift_mm]) @ jac)
            return q
        return curve, 1.14

    def request(self, action):
        if action not in self.actions:
            return False
        if action == "center":
            self.centering = True
            self.idle = 0.
            self.speed[:] = 0.
            self.velocity[:] = 0.
            return True
        if action == "drop_return":
            # A clockwise rotation lowers the grip by up to 50 mm. Give
            # the reach more time. On v16 start opening earlier while the arm
            # is still extending so the prop clears the returning pad.
            turn = self.offset[3] * TRAVEL[3]
            # At full clockwise rotation an upright prop can lever the
            # returning palm up. Keep the original reach for a straight wrist.
            if self.planted_offer:
                # Start widening early enough to clear the prop at
                # partial wrist turns. Keep both endpoint poses exact.
                fraction = min(1., max(0., turn / FIXED_CENTER_TURN))
                self.drop_mix = fraction + .6*fraction*(1.-fraction)
                wide = self.drop_wide
                if self.drop_extended is not None:
                    extension = rotated_fraction(turn)
                    wide = (self.drop_extended if extension >= 1. else
                            wide + extension*(self.drop_extended - wide))
                self.drop_pose = (wide if self.drop_mix >= 1. else
                                  ease(self.drop_straight, wide, self.drop_mix))
            self.reach_s = ease(.48, .56, turn / FIXED_CENTER_TURN)
            if self.step and self.step.ease_loaded_turn:
                # Finish the wide reach one control frame sooner. Keep the
                # opening schedule and the encoder check before withdrawal.
                self.reach_s -= .02*rotated_fraction(turn)
            self.open_at = ease(.26, .22 if self.unload_pad else .29, turn / FIXED_CENTER_TURN)
        self.source = self.reference.copy()
        # Reopening before lift returns to the same offer. Handback and
        # floor release still terminate in open, with Finish as sole action.
        self.retry_offer = action == "open" and self.phase == "gripped"
        self.phase = {"grip":"closing","lift":"lifting","present":"presenting","open":"opening", "drop":"dropping", "drop_return":"dropping", "clear":"opening",
                      "finish":"finished"}[action]
        self.t = 0.
        if action in ("grip","open","drop","drop_return"):
            self.stage_time = 0.
            self.grip_warning_enabled = self.grip_nearly_closed = False
            self.closed_time = 0.
        elif action == "lift":
            self.stage_time = 1.3
            self.grip_warning_enabled = bool(self.finger_valid and self.finger_angle >= GRIP_WARNING_START_RAD)
        return True

    def _aim(self, dt):
        """Integrate only commanded axes. Empty stick holds the exact last target.
        Reduce a step near a workspace edge or a joint-speed limit. Never bank
        unreachable motion that the user would have to undo on reversal."""
        if self.centering:
            step = -self.offset * min(1., (dt/.50)/max(abs(self.offset).max(), .001))
        elif self.speed.any():
            # A reversal must not keep pushing the prop the old way while
            # the rate limiter ramps through zero.
            self.velocity[self.velocity * self.speed < 0.] = 0.
            self.velocity += np.clip(self.speed - self.velocity, -dt/.08, dt/.08)
            self.velocity[self.speed == 0.] = 0.
            step = self.velocity * (dt/.50)
        else:
            self.velocity[:] = 0.
            return
        if not self._step_tip(step,dt) and self.centering:
            # At the inner bend limit a straight line to centre can require
            # folding the wrist further. Restore one axis at a time until the
            # straight line is feasible again. No change on an idle stick.
            for axis in (1,2,3,0):
                if step[axis] and self._step_tip(np.eye(4)[axis]*step[axis],dt):
                    break
        if self.centering and not self.offset.any():
            self.centering = False
            self.velocity[:] = 0.

    def _step_tip(self, step, dt):
        requested = np.clip(self.offset + step, -1., 1.)
        if self.long_step:
            endpoint = LOWERED_CLOCKWISE if self.lowered_rotation else CLOCKWISE
            requested[3] = np.clip(self.offset[3]+step[3], -1., endpoint/TRAVEL[3])
        requested[0] = max(requested[0], self.inward_limit)
        previous = self.reference[self.arm]
        for _ in range(8):
            goal = grip_target(requested, lowered=self.lowered_rotation,
                               smooth_hip=self.smooth_hip)
            target = solve_tip(goal, extended=self.long_step)
            # Never advance into the extra arc on stale hip feedback. Always
            # allow a retreat, including when a foot is stuck or lagging.
            if target is None:
                requested = .5*(requested+self.offset)
                continue
            if (target[0] < min(ARM_LO[0], previous[0]) and
                    (self.hip_angle is None or not self.hip_angle <= hip_limit(target[0]) + .04)):
                requested = .5*(requested+self.offset)
                continue
            change = abs(target - previous).max()
            if change <= 2.8*dt:
                self.offset = requested
                self.reference[self.arm] = target
                return True
            # Keep velocity continuous as the Jacobian changes along the reach.
            requested = self.offset + (requested-self.offset)*(2.78*dt/change)
        return False

    def advance(self, dt, q, valid, moving):
        """Advance the trained reference after inference. The observation uses its previous value."""
        t = self.t
        phase = self.phase
        self.finger_valid = valid
        self.hip_angle = float(q[self.hip]) if valid else None
        if valid:
            self.finger_angle = float(q[self.finger])
            self.yaw = float(q[self.arm[0]])
        if self.grip_warning_enabled and not self.grip_nearly_closed:
            closed = valid and self.finger_angle <= GRIP_WARNING_CLOSED_RAD
            self.closed_time = self.closed_time + dt if closed else 0.
            self.grip_nearly_closed = self.closed_time >= GRIP_WARNING_S
        if phase in ("opening","dropping") and t == 0. and self.finger_angle is not None:
            # The trained shut reference is zero. Starting there would squeeze
            # the object harder for the first part of the release.
            self.source[self.finger] = self.finger_angle
        # A stationary handover needs planted feet. A gait at zero command
        # oscillates the middle knees. Allow braking before easing out the gait.
        self.braking = .4 if moving else max(0., self.braking-dt)
        if self.braking:
            self.leg_gain = min(1., self.leg_gain+dt/.2)
        else:
            self.leg_gain = max(0., self.leg_gain-dt/.4)
        if phase == "offering":
            self.reference = ease(self.home,self.offer,t)
        elif phase == "dropping":
            # Complete the reach as the jaw opens. Wait for encoder feedback before returning.
            if self.auto_delivery:
                # Move clear of the returning stance while opening.
                u = min(1., t/self.reach_s)
                self.reference[self.arm] = ease(self.source[self.arm], self.drop_pose, u)
                self.reference[self.free] = self.source[self.free]
                self.reference[self.free[0]] += .18*ease(0.,1.,u)
                self.reference[self.free[1]] -= .08*sin(pi*u)**2
            self.reference[self.finger] = ease(self.source[self.finger], self.offer[self.finger], (t-self.open_at)/.24 if self.auto_delivery else t/.6)
            if t >= (.60 if self.auto_delivery else .65) and valid and q[self.finger] > .45:
                self.phase = "returning" if self.auto_delivery else "dropped"
        elif phase == "opening":
            self.reference = ease(self.source,self.offer,t/.6)
        elif phase == "closing":
            self.reference = ease(self.source,self.shut,t/.35)
            if t >= 1. and valid:
                self.phase = "gripped"
        elif phase == "lifting":
            self.reference = ease(self.source,self.carry,t/1.1)
            if self.early_support:
                # The middle feet resist being drawn inward on grippy floors.
                # Bring down the free pad first so it shares the load during
                # the main knee stroke. Keep the grasped arm on its own path.
                u = t / 1.1
                self.reference[self.free] = ease(self.source[self.free], self.carry[self.free], 1.8*u)
                for ids, _, _, middle in self.step.axes:
                    if middle:
                        self.reference[ids] = ease(self.source[ids], self.carry[ids], (u-.32)/.68)
                # Unweight the right middle foot as it moves inward. Dragging
                # it across a grippy surface leaves the knee loaded at rest.
                if self.clear_offer and .32 < u < 1.:
                    self.reference[self.right_middle_lift] -= .18*sin(pi*(u-.32)/.68)**2
            if self.stage_time >= self.walk_at and valid:
                # The fingers can meet on a retracted diagonal even on a narrow
                # block. Blend from the empty to the wide-grip margin, latched
                # here so encoder noise cannot steer the arm.
                if self.long_step:
                    width = np.clip((self.finger_angle-.06)/.19, 0., 1.)
                    self.inward_limit = -1. + .60*width
                self.phase = "carry"
        elif phase == "carry":
            self._aim(dt)
            self.idle = 0. if moving or self.speed.any() or self.centering else self.idle + dt
        elif phase == "presenting":
            self.reference = ease(self.source,self.shut,t/1.3)
            if t >= 1.6 and valid and max(abs(q[self.arm]-self.shut[self.arm])) < .15:
                self.phase = "presented"
        if phase in ("offering","opening","ready","open"):
            aligned = (valid and q[self.finger] > .45 and max(abs(q[self.arm]-self.offer[self.arm])) < .15)
            if t >= 1.25 and aligned:
                self.phase = "ready" if phase in ("offering","ready") or self.retry_offer else "open"
            elif phase in ("ready","open"):
                self.phase = "offering" if phase == "ready" else "opening"
        self.t += dt
        self.stage_time = min(1.3 if self.phase in ("closing","gripped") else 3., self.stage_time+dt)
        return self.reference

    def target(self, want, *, command=None, yaw_rate=0., dt=.02):
        # The network steers the legs. Long step owns its jaw separately.
        want[self.legs] = ease(self.reference[self.legs],want[self.legs],self.leg_gain)
        if self.phase == "dropping" and self.auto_delivery and self.t <= self.open_at:
            want[self.finger] = self.last_grip if self.last_grip is not None else self.source[self.finger]
        elif self.phase in ("offering","ready","opening","open","dropping","dropped"):
            want[self.finger] = self.reference[self.finger]
        elif self.long_step:
            # Follow the measured angle as an item settles. Freezing the
            # absolute position lost pressure on the round prop. During
            # initial close use the explicit handover ramp. After Lift the
            # closing error stays constant until the operator requests Open.
            if self.finger_valid:
                carrying = self.phase in ("lifting","carry","presenting","presented")
                gap = CARRY_GAP if carrying else CLOSE_GAP
                floor = self.reference[self.finger] if self.phase=="closing" else 0.
                self.last_grip = max(floor, self.finger_angle-gap)
            # Retain the last valid target on a missed reading, including
            # the first frame after the operator asks for Grip or Lift.
            want[self.finger] = self.offer[self.finger] if self.last_grip is None else self.last_grip
        elif self.finger_angle is not None:
            want[self.finger] = max(want[self.finger],self.finger_angle-CLOSE_GAP)
        # Learned corrections on J0..J3 fought the operator and changed the
        # grip direction with gait phase. Keep the operator's target.
        want[self.arm] = self.reference[self.arm]
        if self.long_step or self.phase in ("dropping","dropped"):
            want[self.free] = self.reference[self.free]
        if self.step is not None and self.phase == "carry":
            if self.fifth and not self.five_walk:
                command = self.step.prepare_turn(command,dt)
            rotated = 0.
            if self.correct_heading:
                turn = self.offset[3] * TRAVEL[3]
                rotated = rotated_fraction(turn)
            self.step.apply(want, self.reference, command, yaw_rate, dt, rotated_forward=rotated)
            if self.five_walk:
                want[self.free] = self.step.walking_claw()
            elif self.fifth and self.step.deploy:
                want[self.free] = self.step.supporting_claw(self.reference[self.free])
        cap = None
        if (self.phase in ("carry","dropping","dropped") or (self.long_step and self.phase == "presenting")) and self.yaw is not None:
            # Keep the right middle hip clear of the upper arm using
            # both measured and requested yaw, including while retracting.
            yaw = min(self.yaw, self.reference[self.arm[0]])
            cap = clear_hip(yaw) if self.long_step else hip_limit(max(ARM_LO[0],yaw))
            want[self.hip] = min(want[self.hip],cap)
        if self.support_history is not None and self.phase == "carry":
            # At 50 Hz the six-sample mean adds 50 ms to the walking
            # limbs only. Never delay the operator's right arm or grip.
            ids = self.legs + self.free
            self.support_history.append(want[ids])
            del self.support_history[:-6]
            if self.step.mix:
                want[ids] = np.mean(self.support_history,axis=0)
                # Previously safe samples may exceed today's clearance.
                if cap is not None:
                    want[self.hip] = min(want[self.hip],cap)
        return want
