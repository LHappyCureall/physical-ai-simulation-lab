"""Contact geometry and MPC invariants on procedural poses."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from reach_lab import contact, planner
from reach_lab.robot import LATERAL, lateral_robot
from spatial_lab.robot import robot as generate


def scene():
    state = np.zeros((3, 7))
    state[:, 0] = [.47, .63, .32]
    state[:, 1] = [0., .07, -.065]
    state[:, 2], state[:, 6] = .116, 1.
    tiles = tuple(np.zeros((1, 2)) for _ in range(3))
    return state, tiles


class Geometry(unittest.TestCase):
    def test_axial_intersection_and_parallel_miss(self):
        s, tiles = scene()
        a, b = contact.intervals(contact.frame(s, tiles), np.array([[.4, 0.], [.4, .05]]),
                                 np.array([[1., 0.], [1., 0.]]))
        np.testing.assert_allclose([a[0, 0, 0], b[0, 0, 0]], [.045, .095])
        self.assertTrue(np.isinf(a[1, 0, 0]))

    def test_descent_and_neighbor_protection(self):
        s, tiles = scene()
        commands = np.array([[.40, 0., .49, 0., .38], [.46, 0., .52, 0., .40],
                             [.41, .08, .52, .08, .4], [.41, .0, .67, .0, .4]])
        self.assertEqual(contact.screen(contact.frame(s, tiles), commands).tolist(), [True, False, False, False])
        s[1, :2] = [.512, 0.]
        self.assertFalse(contact.screen(contact.frame(s, tiles), commands[:1])[0])

    def test_contact_directions_and_rotated_square(self):
        s, tiles = scene()
        s[0, 3:] = Rotation.from_euler('z', 45., degrees=True).as_quat()
        g = contact.frame(s, tiles)
        cmd, mask = contact.rays(g, s[0, :2], np.arange(4)*np.pi/2, np.zeros(4), np.full(4, .040))
        self.assertTrue(mask.all())
        self.assertEqual([contact.primitive(c) for c in cmd], ['forward', 'side', 'reverse', 'side'])
        self.assertAlmostEqual(cmd[0, 0], .47-.013*np.sqrt(2)-.012-.023)

    def test_oriented_goal_conflict(self):
        s, tiles = scene()
        s[1, :2] = [.490, 0.]
        self.assertAlmostEqual(planner._goal_depth(s[None], s[0, :2], tiles)[0], .006)
        self.assertAlmostEqual(planner._goal_depth(s[None], [.55, 0.], tiles)[0], 0.)

    def test_rotated_challenge_keeps_clearances(self):
        for key in ('low', 'high'):
            for (s, goal, props), (t, dest, other) in zip(generate(key, splits=LATERAL), lateral_robot(key)):
                p, q = np.vstack((s[:, :2], goal)), np.vstack((t[:, :2], dest))
                norm = lambda a: np.linalg.norm(a[:, None]-a[None], axis=-1)
                np.testing.assert_allclose(norm(p), norm(q), atol=1.e-10)
                np.testing.assert_array_equal(props, other)

    def test_terminal_cost_remembers_prior_breach(self):
        s, _ = scene()
        p = np.tile(s, (2, 5, 2, 1, 1))
        p[0, :, 0, 1, 0] += .030
        p[1, :, -1, 0, 0] -= .006
        loss = planner._terminal_cost(p, s, s[0, :2])
        self.assertGreater(loss[0], loss[1])

    def test_ranking_masks(self):
        q = np.array([1., 0.])
        r = np.array([.98, .02])
        np.testing.assert_allclose(planner._adjust(q, r, 'reach'), 0.)
        np.testing.assert_allclose(planner._adjust(q, r, 'value'), -.013*q)
        np.testing.assert_allclose(planner._adjust(q, r, 'full'), -.013*q+.009*r)

    def test_stop_clears_stale_actions_at_next_reset(self):
        s, tiles = scene()
        models = (([None],), None, dict(continuation='stale'))
        with patch.object(planner.prior.fast, 'plan', return_value=dict(commands=[])):
            planner.plan(s, np.array([.52, 0.]), 3, models, tiles, 'full', [])
        self.assertIsNone(models[2]['continuation'])
        with patch.object(planner.beam, 'update', return_value=(np.zeros((1, 3, 8)), np.ones(1))):
            result = planner.plan(s, s[0, :2], 2, models, tiles, 'full', [(s, None, s, 0.)])
        self.assertEqual(result['commands'], [])


if __name__ == '__main__':
    unittest.main()
