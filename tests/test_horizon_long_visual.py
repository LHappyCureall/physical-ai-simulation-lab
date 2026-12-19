"""Causality of archived RGB-D updates and matched prediction frames."""
import unittest
from unittest.mock import patch

import numpy as np

from horizon_lab.long_visual import before_bursts, trajectories
from horizon_lab.long_visual_inputs import FRAMES, segment_groups, segments


def fixture():
    start = np.zeros((8, 5, 13))
    start[..., 6] = 1.
    updates = np.tile(start[:, None], (1, FRAMES//2-1, 1, 1))
    updates[..., 0] = np.arange(1, 120)[None, :, None]*.001
    command = np.zeros((8, 12*FRAMES, 5, 3))
    command[..., 0] = np.arange(12*FRAMES)[None, :, None]
    return start, command, np.zeros((8, 5, 8)), updates


def held(updates, hz):
    start, command, z, _ = fixture()
    state = np.zeros((8, FRAMES, 5))
    seen = np.zeros((8, FRAMES))
    for initial, u, _, at in segments(start, command, z, updates, hz):
        state[at] = initial[:, None, :, 0]
        seen[at] += 1
        np.testing.assert_array_equal(u[:, ::12, 0, 0], at[1]*12)
    np.testing.assert_array_equal(seen, 1)
    return state


class CausalCamera(unittest.TestCase):
    def test_observation_becomes_visible_strictly_after_forecast(self):
        _, _, _, updates = fixture()
        five = held(updates, 5)
        np.testing.assert_allclose(five[0, :5, 0], [0., 0., .001, .001, .002])
        one = held(updates, 1)
        np.testing.assert_allclose(one[0, 9:12, 0], [0., .005, .005])
        np.testing.assert_array_equal(held(updates, 0), 0)
        updates[:, 36:, :, 0] += 1.
        np.testing.assert_array_equal(five[:, :74], held(updates, 5)[:, :74])

    def test_failed_burst_extends_all_five_bodies(self):
        _, _, _, updates = fixture()
        updates[0, 1, 2, 5] = np.nan
        five = held(updates, 5)
        np.testing.assert_allclose(five[0, 2:6], .001)
        np.testing.assert_allclose(five[0, 6:8], .003)
        np.testing.assert_allclose(five[1, 4:6], .002)
        one = held(updates, 1)
        updates[:, ::5] = np.nan
        np.testing.assert_array_equal(one, held(updates, 1))

    def test_all_missing_matches_open_loop(self):
        _, _, _, updates = fixture()
        updates[:] = np.nan
        self.assertEqual(segment_groups(updates, 5), segment_groups(updates, 0))
        with self.assertRaises(ValueError):
            segment_groups(updates[:, :-1], 1)

    def test_pre_burst_selection_keeps_exact_endpoints(self):
        truth = np.zeros((8, FRAMES, 5, 7))
        truth[..., 6] = 1.
        path = truth.copy()
        path[:, 9:-1:10, :, 0] = .001
        path[:, -1, :, 0] = 1.
        np.testing.assert_allclose(before_bursts(path, truth, 1)['boundary_1hz_mm'], 1.)
        np.testing.assert_allclose(before_bursts(path, truth, 5)['boundary_5hz_mm'], 23/119)

    def test_recurrent_readouts_share_every_refresh(self):
        initial, force, z, updates = fixture()
        updates[3, 1] = np.nan
        raw = np.tile(initial[:, None, :, :7], (1, FRAMES, 1, 1))
        physical = {f'{key}_5': raw for key in ('v31', 'full')}

        def mock(heads, state, *args):
            repeated = np.broadcast_to(state[:, None, :, :7], heads['full'].shape)
            return dict(equal=repeated, memory=repeated, graph=repeated)

        with patch('horizon_lab.long_visual.forecast', side_effect=mock):
            paths = trajectories(None, updates, physical, initial, force, z, 5, None, None)
        for key in ('equal', 'memory', 'graph'):
            np.testing.assert_array_equal(paths[key], paths['hold'])
        np.testing.assert_allclose(paths['hold'][..., 0], held(updates, 5))


if __name__ == '__main__':
    unittest.main()
