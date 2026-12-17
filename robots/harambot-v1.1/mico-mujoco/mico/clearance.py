"""Clearance policy: keep the limbs out of each other's way by holding back servo targets.

The joint limits (mico_robot.JOINT_LIMITS) only keep each joint clear of the parts that can't move out of its way.
Within them the limbs can meet: a leg rolling out into its hand, the feet into each other, an arm rolling in onto
the thigh. The model carries a guard box round every link of the arms and legs (mico_robot.CLEARANCE_LIMBS, class
"guard") and a contact pair for every two boxes on different limbs, with the clearance as its margin. In the
simulation those contacts keep the limbs apart; on the robot, where a contact is a clash, ClearanceGuard does it in
the targets: a target that would bring a pair closer than the clearance is held back, on the joints that move one
box of the pair against the other only, as far toward the last safe target as it takes. So a hip that wants more
roll than the hand leaves room for stops at the hand, and gets it once the arm has moved out of the way.

    guard = ClearanceGuard(model, ACT_JOINTS)
    targets = guard.filter(targets)      # every control step, before the targets go to the servos
"""

from __future__ import annotations

import mujoco
import numpy as np


class ClearanceGuard:
    """Holds back servo targets that would bring two guard boxes on different limbs closer than their pair's margin.

    joints: the joint names the targets are given for (in that order); the other joints stay at the model's qpos0.
    tol: m, how far under the margin a pair may come before it counts (the boxes already include the parts).
    """

    def __init__(self, model: mujoco.MjModel, joints: list[str], tol: float = 1e-4, steps: int = 10):
        self.m, self.d = model, mujoco.MjData(model)
        self.joints = list(joints)
        self.qadr = np.array([model.joint(j).qposadr[0] for j in self.joints])
        self.tol, self.steps = tol, steps
        self.g1 = model.pair_geom1.copy()
        self.g2 = model.pair_geom2.copy()
        self.margin = model.pair_margin.copy()
        idx = {model.joint(j).id: k for k, j in enumerate(self.joints)}

        def chain(body):  # the joints between a body and the world, as indices into self.joints
            out = set()
            while body > 0:
                for jid in range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body]):
                    if jid in idx:
                        out.add(idx[jid])
                body = model.body_parentid[body]
            return out

        # per pair: the joints that move one of its boxes against the other (not those that move both together)
        self.pair_joints = [np.array(sorted(chain(model.geom_bodyid[a]) ^ chain(model.geom_bodyid[b])), int)
                            for a, b in zip(self.g1, self.g2)]
        self.last = None

    def reset(self, targets=None):
        """Forget the last safe targets (an episode's start); the next filter takes its targets' clear joints as is."""
        self.last = None if targets is None else np.array(targets, float)

    def distances(self, q) -> np.ndarray:
        """Signed distance (m) of every guarded pair with the joints at q (capped at margin + 5 cm)."""
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return np.array([mujoco.mj_geomDistance(self.m, d, a, b, mg + 0.05, None)
                         for a, b, mg in zip(self.g1, self.g2, self.margin)])

    def violations(self, q) -> np.ndarray:
        """Indices of the pairs closer than their margin at q."""
        return np.flatnonzero(self.distances(q) < self.margin - self.tol)

    def filter(self, targets) -> np.ndarray:
        """The targets, held back where they would break the clearance; remembered as the next step's safe targets.

        Pairs already too close at the last safe targets (a start in contact) may stay so, but not come closer."""
        targets = np.asarray(targets, float)
        if self.last is None:
            self.last = targets.copy()
            return targets
        safe = self.last
        base = self.distances(safe)
        # how close each pair may come: its clearance, or where it already is when it starts closer (no nearer)
        floor = np.minimum(base - 1e-7, self.margin - self.tol)

        def bad(q):
            return np.flatnonzero(self.distances(q) < floor)

        viol = bad(targets)
        if not len(viol):
            self.last = targets.copy()
            return targets
        held = np.zeros(len(targets), bool)
        q = targets.copy()
        for _ in range(4):  # holding some joints back can bring other pairs into play: widen and try again
            for p in viol:
                held[self.pair_joints[p]] = True
            lo, hi = 0.0, 1.0  # fraction of the way from the safe targets to the targets, on the held joints
            for _ in range(self.steps):
                a = (lo + hi) / 2
                q = targets.copy()
                q[held] = safe[held] + a * (targets[held] - safe[held])
                lo, hi = (a, hi) if not len(bad(q)) else (lo, a)
            q = targets.copy()
            q[held] = safe[held] + lo * (targets[held] - safe[held])
            viol = bad(q)
            if not len(viol):
                break
        else:
            q = safe.copy()  # nothing short of standing still keeps the clearance
        self.last = q.copy()
        return q
