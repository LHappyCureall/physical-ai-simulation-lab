"""Analytic tests for V13 impact and command labels, independent of Isaac Sim."""
import unittest

import numpy as np

from impact_lab.events import event_masks
from impact_lab.protocol import DRAG, HZ


class Fixture:
    """Fixed contact geometry with prescribed impulses and external commands."""

    def __init__(self, worlds=1, ticks=60):
        self.attrs = np.zeros((worlds, 4, 3), np.float32)
        self.attrs[..., 0] = [.2, .3, .4, .5]
        self.attrs[..., 1] = .05
        self.actions = np.zeros((worlds, ticks, 4, 2), np.float32)
        self.impulse = np.zeros_like(self.actions)
        self.state = np.zeros((worlds, ticks+1, 4, 4), np.float32)
        self.state[..., :2] = [[0, 0], [.1, 0], [.1, .1], [.2, .1]]

    def hit(self, world, tick, pair):
        # Pairs 01, 12 and 23 are respectively horizontal, vertical and horizontal.
        self.impulse[world, tick, pair, pair % 2] -= .03
        self.impulse[world, tick, pair+1, pair % 2] += .03

    def measure(self):
        m = self.attrs[..., :1]
        for t in range(self.actions.shape[1]):
            free = self.state[:, t, :, 2:] + self.actions[:, t] / (m*HZ)
            self.state[:, t+1, :, 2:] = free * (1 - DRAG/HZ) + self.impulse[:, t] / m
        return event_masks(self.state, self.attrs, self.actions)


class ImpactEventTests(unittest.TestCase):
    def test_force_drag_wall_and_geometry(self):
        f = Fixture(6)
        f.actions[0, 0, :2, 0] = [-3, 3]          # known external force
        f.state[0, 0, :2, 2] = [3, -3]
        f.impulse[1, 0, 0, 0] = -.03              # wall only
        f.impulse[2, 0, :2, 0] = [.03, -.03]     # closing impulse
        f.impulse[3, 0, :2, 1] = [-.03, .03]     # tangential impulse
        for w, gap in ((4, .0011), (5, .001)):
            f.state[w, 0, 1, 0] += gap
            f.hit(w, 0, 0)
        result = f.measure()
        np.testing.assert_array_equal(np.argwhere(result["pair"]), [[5, 0]])
        self.assertFalse(result["reversal"].any())
        for mask in result.values():
            self.assertEqual((mask.dtype, mask.shape), (np.dtype(bool), (6, 60)))

    def test_ordered_distinct_pairs_and_window(self):
        f = Fixture(5)
        for world in range(5):
            f.hit(world, 0, 0)
        f.hit(0, 1, 0)   # sustained contact
        f.hit(0, 3, 0)   # same pair again
        f.hit(1, 0, 1)   # simultaneous
        f.hit(2, 1, 2)   # disjoint
        f.hit(3, 48, 1)
        f.hit(4, 49, 1)
        result = f.measure()
        np.testing.assert_array_equal(np.flatnonzero(result["pair"][0]), [0, 3])
        np.testing.assert_array_equal(np.argwhere(result["chain"]), [[3, 48]])
        self.assertFalse(result["joint"].any())

    def test_direct_reversal_needs_same_body_and_opposite_direction(self):
        f = Fixture()
        f.actions[0, :3, 0] = [[1, 2], [-2, -3], [1, 1.5]]
        f.actions[0, 4, 0] = [-1, -1.5]  # after coast
        f.actions[0, 5, 1] = [1, 1.5]    # different target
        np.testing.assert_array_equal(np.flatnonzero(f.measure()["reversal"]), [2])

    def test_joint_includes_all_three_participants_and_no_future_reversals(self):
        f = Fixture(6)
        for w, (tick, body) in enumerate(((10, 0), (40, 1), (30, 2), (15, 3), (9, 0), (41, 2))):
            f.hit(w, 2, 0)
            f.hit(w, 40, 1)
            f.actions[w, tick-1:tick+1, body] = [[.3, .4], [-.3, -.4]]
        result = f.measure()
        self.assertTrue(result["chain"][:, 40].all())
        np.testing.assert_array_equal(np.argwhere(result["joint"]), [[0, 40], [1, 40], [2, 40]])

    def test_inputs(self):
        f = Fixture()
        with self.assertRaises(ValueError):
            event_masks(f.state[:, 1:], f.attrs, f.actions)
        f.attrs[0, 0, 0] = 0
        with self.assertRaises(ValueError):
            event_masks(f.state, f.attrs, f.actions)
