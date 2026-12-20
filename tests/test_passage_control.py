"""Native prefix sharing, failure-aware ranking and feedback semantics."""
import unittest

import numpy as np

from fidelity_lab.native import Verifier
from passage_lab import branch, planner, robot, servo
from reach_lab.robot import V33_WEIGHTS
from refine_lab import servo as old


class Shared(unittest.TestCase):
    def setUp(self):
        self.engine = Verifier(V33_WEIGHTS, workers=2)
        self.addCleanup(self.engine.close)
        self.state, goal, _ = robot.protocol('paired')[2]('dev')[0]
        self.origin = self.state.copy()
        self.origin[1:, :2] -= [.002, .001]
        self.layout = robot.arm_layout('dev')
        self.point = np.linspace(-.7, .7, 24).reshape(3, 8)
        self.stats = {}
        self.tree = branch.Branch(self.engine, self.state, self.origin,
                                  self.layout, self.point, self.stats)
        x, y = self.state[0, :2]
        self.actions = np.array([[x-.065, y, x+.075, y, .40],
                                 [x-.057, y-.015, x+.063, y+.004, .47],
                                 [x-.062, y+.012, x+.062, y-.009, .44]])

    def test_four_strokes_with_repeated_and_permuted_parents(self):
        layer = None
        for depth in range(1, 5):
            commands = self.actions + [.036*(depth-1), 0., .036*(depth-1), 0., 0.]
            layer = self.tree.extend(commands, [0, 1, 2] if depth == 1 else [2, 0, 2], layer)
            raw, counters, peaks = self.engine.predict(
                self.state, layer.commands, self.layout, self.point[None],
                reset_xy=self.origin[:, :2])
            np.testing.assert_allclose(layer.raw, raw, rtol=0., atol=1.e-13)
            np.testing.assert_array_equal(layer.peaks, peaks)
            self.assertEqual(self.stats['ticks'], depth*3*60)
            self.assertEqual(counters['ticks'], depth*3*60)
            if depth == 1:
                self.assertGreater(np.linalg.norm(raw[:, 0, 0, 0, :2]-self.state[0, :2]), .001)
        np.testing.assert_array_equal(layer.bodies, [2, 2, 2])

    def test_invalid_indices_and_commands_never_call_native(self):
        for indices in ([0, 1, 3], [0, -1, 0], [0]):
            with self.assertRaises(ValueError):
                self.tree.extend(self.actions, indices)
        for value in (0., np.nan, -1.):
            a = self.actions.copy()
            a[0, 4] = value
            with self.assertRaises(ValueError):
                self.tree.extend(a, [0, 0, 0])
        self.assertFalse(self.stats)


class Routing(unittest.TestCase):
    def test_horizon_limits(self):
        self.assertEqual([planner.horizon(d, 4) for d in (.019, .02, .045, .075)], [1, 2, 3, 4])
        self.assertEqual(planner.horizon(.12, 2), 2)

    def test_policy_cannot_lower_a_peak_or_mark_a_breach_as_success(self):
        start, goal, _ = robot.protocol('paired')[2]('dev')[0]
        paths = np.broadcast_to(start, (2, 5, 3, 3, 7)).copy()
        paths[:, :, -1, 0, :2] = goal
        peaks = np.zeros((2, 5, 3))
        peaks[0, 4, 1] = .021
        rank, worst, hit = planner.assess(paths, peaks, start, goal,
                                          np.array([-.012, .012]), np.array([1., 0.]))
        self.assertLess(rank[0], rank[1])
        np.testing.assert_allclose(worst, [.021, 0.])
        self.assertLess(hit[0], hit[1])
        self.assertAlmostEqual(hit[1], 1.)

    def test_actions_for_explicit_routes(self):
        s, goal, _ = robot.protocol('paired')[2]('low')[0]
        g = planner.contact.frame(s, robot.arm_layout('low'))
        cache = dict(follow=None, moves=0)
        self.assertTrue(len(planner.bypass(s, goal, g)))
        full, bodies = planner.initial(s, goal, g, cache, 4, False)
        direct, only = planner.initial(s, goal, g, cache, 4, True)
        self.assertGreater(len(full), len(direct))
        self.assertTrue(bodies.any())
        self.assertFalse(only.any())
        cache.update(moves=1)
        self.assertFalse(planner.initial(s, goal, g, cache, 4, False)[1].any())


class Feedback(unittest.TestCase):
    def test_current_contact_controls_rate(self):
        cmd = np.array([.3, 0., .4, 0., .5])
        peaks = np.array([[10., 18.]]*5)
        h = dict(body=0, stage='align', selected=0, finalists=[dict(raw_peaks_mm=peaks)])
        p = dict(commands=[cmd.tolist()], sigma_mm=2., horizon=h)
        self.assertIsNone(servo.select('full', 0, p))
        self.assertIsNone(servo.select('v38', 1, p))
        self.assertEqual(list(servo.select('full', 1, p).schedule(cmd)), [48, 80, 112])
        self.assertEqual(list(servo.select('fixed', 1, p).schedule(cmd)), [48, 64, 80, 96, 112])
        peaks[4, 0] = 11.
        self.assertIs(servo.select('full', 1, p), servo.Feedback)
        peaks[4, 0] = 9.
        self.assertIs(servo.select('full', 1, dict(p, sigma_mm=4.)), servo.Feedback)
        h.update(stage='finish')
        self.assertIs(servo.select('full', 1, p), servo.Feedback)
        h.update(body=1)
        self.assertIsNone(servo.select('full', 1, p))
        self.assertIsNone(servo.select('full', 1, dict(commands=[])))

    def test_brake_on_new_drift_while_preserving_old_braking(self):
        reset = np.zeros((3, 7))
        start = reset.copy()
        start[1, 0] = .017
        cmd = np.array([0., 0., .1, 0., .5])
        goal = np.array([.09, 0.])
        args = (start, reset, goal, cmd, start, 64, np.zeros(2))
        self.assertLess(old.feedback(start, *args)[0], 0.)
        self.assertEqual(servo.Feedback.feedback(start, *args)[0], 0.)
        moved = start.copy()
        moved[1, 0] += .002
        q = servo.Feedback.feedback(moved, *args)
        self.assertLess(q[0], 0.)
        np.testing.assert_allclose(servo.Feedback.feedback(start, *args[:-1], q), q)
        moved[0] = np.nan
        self.assertLess(servo.Feedback.feedback(moved, *args)[0], 0.)
        self.assertLessEqual(np.linalg.norm(q), .01)


if __name__ == '__main__':
    unittest.main()
