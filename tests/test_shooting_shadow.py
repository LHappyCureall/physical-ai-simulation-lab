"""Causality, endpoint indexing, replay checks and layout-level pairing."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shooting_lab.shadow import METHODS, _check_logged, _labels, _metrics, _post_probe, _summary


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.actions = np.array([[.31, 0., .41, 0., .42], [.33, .01, .42, -.01, .41]])
        self.obs = np.zeros((3, 3, 7))
        self.obs[..., 6] = 1.
        self.obs[:, 0, 0] = [.41, .47, .53]
        self.plans = [dict(commands=self.actions[:1]),
                      dict(commands=self.actions[1:], shooting=dict(calibrated=True),
                           predicted=self.obs[1:2],
                           coupled=dict(selected=0, points=np.arange(10).reshape(5, 2)/10,
                                        queues=self.actions[None, 1:],
                                        selected_paths=self.obs[None, 1:2]))]

    def test_excludes_probe_and_unexecuted_tail(self):
        self.plans.append({'commands': []})
        self.obs[-1] = np.nan
        rows = _post_probe(self.plans, self.obs, self.actions)
        self.assertEqual(len(rows), 1)
        start, command, material, _ = rows[0]
        np.testing.assert_array_equal(start, self.obs[1])
        np.testing.assert_array_equal(command, self.actions[1])
        np.testing.assert_array_equal(material, [0., .1])
        self.assertEqual(_post_probe(self.plans[:1], self.obs[:2], self.actions[:1]), [])

    def test_invalid_command_or_hidden_material_rejected(self):
        actions = self.actions.copy()
        actions[1, 1] += .005
        with self.assertRaises(AssertionError):
            _post_probe(self.plans, self.obs, actions)
        self.plans[1]['coupled']['points'][0, 0] = 2.
        with self.assertRaises(ValueError):
            _post_probe(self.plans, self.obs, self.actions)

    def test_endpoint_from_next_recorded_tick(self):
        class Capture(dict):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        frames = np.zeros((15, 3, 13))
        frames[:, 0, 0] = np.arange(15)
        capture = Capture(ticks=np.array([0, 5, 11]), actions=self.actions,
                          observed=self.obs, state=frames)
        for k in ('command_id', 'q', 'hz', 'tcp', 'paddle', 'contact', 'phase'):
            capture[k] = None
        log = dict(plans=self.plans, planner_ticks=[0, 5])
        with patch('shooting_lab.shadow.base._load', return_value=log), \
                patch('shooting_lab.shadow.base._evidence'), patch('numpy.load', return_value=capture):
            rows = _labels(Path('fake'))
        self.assertEqual(len(rows), 1)
        end, start, origin, _ = rows[0]
        self.assertEqual((end[0, 0], start[0, 0], origin[0, 0]), (11., 5., 0.))

    def test_forecast_consistency_checks_all_bodies_and_wraps_yaw(self):
        p = np.zeros((2, 3, 3))
        logged = p.copy()
        logged[0, 2, 2] = 2.*np.pi
        mm, yaw = _check_logged(p, logged)
        self.assertLess(mm.max()+yaw.max(), 1.e-9)
        logged[0, 1, 0] = .001
        with self.assertRaises(ValueError):
            _check_logged(p, logged)

    def test_drift_uses_largest_displacement_and_own_origin(self):
        p, t, rgb, actual, reset, scan = np.zeros((6, 1, 3, 3))
        p[0, 1:, 0] = [.007, .023]
        t[0, 1:, 0] = [.012, .024]
        rgb[0, 1:, 0] = [.002, .012]
        actual[0, 1:, 0] = [.003, .015]
        scan[0, 1:, 0] = [0., .004]
        v = _metrics(p, t, rgb, actual, reset, scan)
        self.assertAlmostEqual(v['neighbor_mm'][0], 3.)
        self.assertAlmostEqual(v['drift_mm'][0], 5.)
        self.assertAlmostEqual(v['stroke_drift_mm'][0], 2.)

    def test_layout_has_equal_weight_even_with_two_commands(self):
        rows = []
        for split, x in [('low', 1.), ('low', 3.), ('high', 10.)]:
            row = {k: dict(target_mm=x if k == 'v29' else 0.) for k in METHODS}
            rows.append(dict(row, split=split, case=0))
        means, pairs, n = _summary(rows)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(means['v29']['target_mm'], 14./3.)
        self.assertEqual(means['v29']['layout_mean']['target_mm'], 6.)
        self.assertEqual(pairs['v29_vs_full']['target_mm']['mean'], 6.)
        self.assertEqual(pairs['v29_vs_full']['target_mm']['ci95'], [2., 10.])


if __name__ == '__main__':
    unittest.main()
