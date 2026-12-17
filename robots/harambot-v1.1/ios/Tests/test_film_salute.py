"""Simulated phone worker only. A salute on its own must never schedule a roll."""
import io
import json
from types import SimpleNamespace
import unittest

from simulated_pi import Controller, ControlSession, JOINTS, StandPose


class FilmSaluteTests(unittest.TestCase):
    def setUp(self):
        self.ctl = Controller()
        self.out = io.StringIO()
        self.worker = ControlSession(-1, self.out)
        self.worker.guard = lambda: None
        self.pose = self.worker.stand_pose = StandPose(JOINTS, range(len(JOINTS)))
        self.worker.ready(SimpleNamespace(ctl=self.ctl))
        self.start = self.pose.session
        self.q = [0.] * len(JOINTS)
        self.step()

    def step(self, follow=True, gravity=(0., 0., -1.)):
        self.worker.update(self.ctl, self.q, gravity)
        next_q = self.pose.apply(self.ctl.state, self.q, [0.] * len(self.q), gyro=(0., 0., 0.), gravity=gravity)
        if follow:
            self.q = next_q

    def events(self):
        return [json.loads(line) for line in self.out.getvalue().splitlines()]

    def test_completed_salute_reports_only_its_original_stand(self):
        self.worker.policy = "salute"
        self.step()
        self.assertEqual(self.events()[-1]["state"], "salute")
        self.worker.policy = "reverse_somersault"
        for _ in range(150):
            self.step()
        self.assertEqual(self.ctl.state, "stand")
        self.assertIsNone(self.worker.policy)
        self.assertIsNone(self.pose.salute)
        self.assertNotEqual(self.start, self.pose.session)
        self.assertEqual([e["salute_from"] for e in self.events() if "salute_from" in e], [self.start])

    def test_lost_contact_or_missed_temple_cannot_authorize_roll(self):
        for fault in ("link", "stuck", "tilt"):
            with self.subTest(fault=fault):
                self.worker.policy = "salute"
                self.step()
                for i in range(180):
                    self.worker.forced_neutral = fault == "link" and i == 30
                    gravity = (0., .4, -.92) if fault == "tilt" and i == 20 else (0., 0., -1.)
                    self.step(fault != "stuck", gravity)
                self.assertIsNone(self.pose.salute)
                self.assertFalse(any("salute_from" in e for e in self.events()))
                self.assertEqual(self.ctl.state, "stand")

    def test_non_neutral_pose_refuses_salute(self):
        self.pose.levels = (1., 0., 0., 0., 0., 0.)
        self.worker.policy = "salute"
        self.step()
        self.assertIsNone(self.pose.salute)
        self.assertFalse(self.events()[-1]["accepted"])
