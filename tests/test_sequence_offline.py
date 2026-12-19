"""Counterfactual search and geometric endpoint tests. No simulator required."""
import unittest
from unittest.mock import patch

import numpy as np

from reach_lab import contact
from sequence_lab import offline as search
from sequence_lab import offline_geometry as static


def scene():
    state = np.zeros((3, 7))
    state[:, 0] = [.47, .59, .345]
    state[:, 1] = [0., .071, -.065]
    state[:, 2], state[:, 6] = .116, 1.
    return state, tuple(np.zeros((1, 2)) for _ in range(3))


class TestEndpointGeometry(unittest.TestCase):
    def test_all_pairs_and_rotated_extents(self):
        _, layout = scene()
        xy = np.array([[[0., 0.], [.05, 0.], [.08, 0.]]]*3)
        xy[2, 2, 0] = .065
        angles = np.zeros((3, 3))
        angles[1, 2] = np.pi/4
        gap = static.clearance(xy, angles, layout)
        np.testing.assert_allclose(gap, [.004, .030-.013*(1+np.sqrt(2)), -.011])

    def test_every_tile_counts(self):
        state, layout = scene()
        layout = (np.array([[0., 0.], [.12, .071]]), *layout[1:])
        gap = static.clearance(state[None, :, :2], np.zeros((1, 3)), layout)
        self.assertAlmostEqual(gap[0], -.026)

    def test_witness_obeys_each_intervention(self):
        state, layout = scene()
        goal = [.60, .03]
        with patch.object(static, 'POWER', 7):
            trial = static.sample(state, layout, goal)
        self.assertEqual(trial['near'], 1)
        for kind in static.KINDS:
            row = trial[kind]
            xy = np.array(row['best_xy_m'])
            yaw = np.array(row['best_yaw_rad'])
            self.assertLessEqual(np.linalg.norm(xy[0]-goal), search.TARGET)
            self.assertLessEqual(np.linalg.norm(xy[1]-state[1, :2]), search.LIMIT)
            np.testing.assert_array_equal(xy[2], state[2, :2])
            self.assertEqual(yaw[2], 0.)
            if kind in ('fixed', 'turn'):
                np.testing.assert_array_equal(xy[1], state[1, :2])
            if kind in ('fixed', 'shift'):
                self.assertEqual(yaw[1], 0.)
            self.assertAlmostEqual(row['best_gap_mm'], 1000*static.clearance(xy[None], yaw[None], layout)[0])


class TestOfflineSearch(unittest.TestCase):
    def test_alternatives_respect_contact_on_intended_body(self):
        state, layout = scene()
        for body in range(3):
            commands = search._rays(state, layout, [.57, 0.], 7, body, stage=True)
            self.assertGreater(len(commands), 0)
            for target in range(3):
                order = [target]+[k for k in range(3) if k != target]
                geom = contact.frame(state[order], [layout[k] for k in order])
                np.testing.assert_array_equal(contact.screen(geom, commands), target == body)

    def test_intermediate_breach_cannot_be_erased_by_recovery(self):
        state, layout = scene()
        q = np.tile([.4, 0., .455, 0., .40], (1, 2, 1))
        paths = np.tile(state, (1, 5, 2, 1, 1))
        paths[0, 2, 0, 2, 0] += .021
        row = search._inspect(q, paths, state, state[0, :2], layout, [0])
        self.assertEqual(row['nominal'], 1)
        self.assertEqual(row['all_five'], 0)
        self.assertEqual(row['selected']['passes'], [True, True, False, True, True])

    def test_contact_access_is_rechecked_for_each_material(self):
        state, layout = scene()
        q = np.tile([.4, 0., .455, 0., .40], (1, 2, 1))
        paths = np.tile(state, (1, 5, 2, 1, 1))
        paths[0, 4, 0, 0, 0] = .40  # second descent blocked
        row = search._inspect(q, paths, state, state[0, :2], layout, [0])
        self.assertEqual(row['nominal'], 1)
        self.assertEqual(row['all_five'], 0)
        self.assertFalse(row['selected']['contact_clear'][4])
        self.assertEqual(row['selected']['miss_mm'], [0.]*5)

    def test_failure_subset_never_counts_prior_breach_as_empty(self):
        step = dict(original_screened=2, original_hits=0, added=10, added_hits=2,
                    obstacle_first=7, obstacle_first_hits=1, solver=dict(ticks=100),
                    original=dict(nominal=0, all_five=0), expanded=dict(nominal=1, all_five=0))
        rows = [dict(outcome=name, post_probe=step, last=step)
                for name in ('no_reviewed_hit', 'prior_breach', 'execution_miss')]
        totals = search.summarize(rows)
        self.assertEqual(totals['all']['last']['expanded']['nominal'], 3)
        self.assertEqual(totals['no_reviewed_hit']['last']['expanded']['nominal'], 1)
        self.assertEqual(totals['no_reviewed_hit']['last']['added'], 10)
        self.assertEqual(totals['solver']['ticks'], 600)


if __name__ == '__main__':
    unittest.main()
