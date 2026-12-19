"""Trajectory peaks, variable-length frontiers and distinct reset protocols."""
from pathlib import Path
import shutil
import unittest

import numpy as np

from fidelity_lab.native import Verifier
from pose_lab.audit import read
from reach_lab import residual
from reach_lab.robot import V33_WEIGHTS
from horizon_lab import planner, robot


class PlanningTests(unittest.TestCase):
    def test_samples_are_distinct(self):
        seen = set()
        for block in (*robot.BLOCKS, 'reserve'):
            modes, _, layouts = robot.protocol(block)
            self.assertIn('full', modes)
            for split in ('low', 'high'):
                for initial, goal, _ in layouts(split):
                    key = tuple(initial[:, :2].ravel())+tuple(goal)
                    self.assertNotIn(key, seen)
                    seen.add(key)
            if block == 'holdout':
                self.assertEqual(len(seen), 108)
        self.assertEqual(len(seen), 120)

    def test_adapt_to_range_and_remaining(self):
        s = np.zeros((3, 7))
        for distance, expected in [(12,1), (32,2), (67,3), (101,4)]:
            goal = np.array([distance/1000, 0.])
            self.assertEqual(planner.ceiling(4, s, goal, 'full'), expected)
            self.assertEqual(planner.ceiling(2, s, goal, 'full'), min(2, expected))
            self.assertEqual(planner.ceiling(4, s, goal, 'short'), 1)

    def test_hidden_peak_beats_terminal_success(self):
        path = np.zeros((3, 5, 3, 3, 7))
        path[1, 4, 1, 2, 0] = .021
        peak = np.zeros((3, 5, 3))
        peak[0, 2, 1] = .023
        peak[2, 1, 0] = .020
        _, bound, _ = planner.assess(path, peak, np.zeros((3, 7)), np.zeros(2),
                                     np.array([1., 1., -1.]), np.zeros(3), 3)
        np.testing.assert_allclose(bound, [.023, .021, .020])
        np.testing.assert_array_equal(bound <= planner.LIMIT, [False, False, True])

    def test_pose_score_uses_neighbor_yaw(self):
        _, _, layouts = robot.protocol('paired')
        state, goal, _ = layouts('low')[0]
        angles = np.zeros((2, 3, 3))
        angles[1, 1, 2] = 1.31
        samples = residual.apply(np.repeat(state[None], 2, axis=0), angles)
        gap = planner.placement(samples, state, goal, robot.arm_layout('low'))
        self.assertGreater(abs(gap[1]-gap[0]), 1.e-5)

    def test_cost_and_limit_have_independent_roles(self):
        src = Path(__file__).resolve().parents[1]/'reference/horizon/paired/low'
        for plan in read(src/'full-000.json')['plans'][1:]:
            if 'horizon' not in plan:
                continue
            log = plan['horizon']
            permitted = [x for x in log['finalists'] if x['peak_mm'] <= 20.]
            if not permitted:
                self.assertFalse(plan['commands'])
            else:
                self.assertEqual(plan['commands'], min(permitted, key=lambda x: x['cost_m'])['commands'])


@unittest.skipUnless(shutil.which('g++'), 'Native forecast requires g++')
class PeakVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = Verifier(V33_WEIGHTS, workers=2)
        cls.layout = robot.arm_layout('low')
        cls.state = robot.protocol('paired')[2]('low')[0][0]
        cls.commands = np.tile([.355, 0., .51, .0, .45], (1, 4, 1))
        cls.points = np.random.default_rng(400).uniform(-.5, .5, (5, 3, 8))

    @classmethod
    def tearDownClass(cls):
        cls.solver.close()

    def test_legacy_prefix_and_scenario_parallelism(self):
        q = self.commands
        x, stats, peak = self.solver.predict(self.state, q, self.layout, self.points,
                                               reset_xy=self.state[:, :2])
        short, _ = self.solver.predict(self.state, q[:, :2], self.layout, self.points)
        np.testing.assert_allclose(x[:, :, :2], short, atol=1.e-10)
        self.assertEqual(peak.shape, (1, 5, 4))
        self.assertEqual(stats['ticks'], 4*5*60)
        displacement = np.linalg.norm(x[..., 1:, :2]-self.state[1:, :2], axis=-1).max(-1)
        self.assertTrue(np.all(peak+1.e-10 >= displacement))
        batch, _, peaks = self.solver.predict(self.state, np.repeat(q, 6, axis=0), self.layout,
                                                self.points, reset_xy=self.state[:, :2])
        np.testing.assert_allclose(batch[:1], x, atol=1.e-10)
        np.testing.assert_allclose(peaks[:1], peak, atol=1.e-10)

    def test_reset_is_global_and_finite(self):
        reset = self.state[:, :2].copy()
        reset[2, 0] += .040
        _, _, peaks = self.solver.predict(self.state, self.commands, self.layout,
                                           self.points, reset_xy=reset)
        self.assertTrue(np.all(peaks[:, :, 0] > .039))
        reset[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.solver.predict(self.state, self.commands, self.layout, self.points, reset_xy=reset)
