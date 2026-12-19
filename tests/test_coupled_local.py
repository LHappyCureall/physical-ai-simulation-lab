"""CPU fixtures for independent impact restarts and V27 solver work accounting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from coupled_lab import local


def counts(mode, intervals):
    outer, inner = {'v25': (3, 15), 'scalar': (3, 15), 'block': (3, 15),
                    'tight': (7, 70)}.get(mode, (2, 7))
    return dict(steps=intervals, refined=0, solves=intervals, outer=outer*intervals,
                inner=inner*intervals, initial_mean=.1, residual_mean=.002,
                unconverged=1, loose=2, pair_points=3, multi_pairs=1)


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class CoupledLocalTests(unittest.TestCase):
    def test_recorded_state_and_probe_only(self):
        with TemporaryDirectory() as temp:
            src = Path(temp)
            path = src/'i27five.npz'
            s = np.zeros((1, 65, 5, 13))
            s[..., 0] = np.arange(65)[None, :, None]
            s[..., 6] = 1.
            s[..., 9] = -s[..., 0]
            pair = np.zeros((1, 64, 5, 5))
            pair[0, [4, 6, 16, 30], 1, 2] = .002
            np.savez(path, state=s, force=s[:, :-1, :, :3], pair=pair, ids=np.arange(5)[None],
                     probe_state=np.zeros((1, 121, 5, 13)), probe_force=np.zeros((1, 120, 5, 3)))
            manifest = {'files': {path.name: {'sha256': local._digest(path)}}}
            (src/'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
            with patch.object(local, 'load_weights', return_value={}), patch.object(
                    local, 'identify', return_value=np.zeros((1, 5, 8))):
                _, worlds, events, start, hit, force, _, _, truth = local._sample(src)
            np.testing.assert_array_equal(worlds, [0, 0])
            np.testing.assert_array_equal(events, [1, 2])
            np.testing.assert_array_equal(start[:, 0, 0], [2, 28])
            np.testing.assert_array_equal(hit[:, 0, 9], [-4, -30])
            np.testing.assert_array_equal(force[:, 2, 0, 0], [4, 30])
            np.testing.assert_array_equal(truth[:, 1, 0, 0], [6, 32])
            np.testing.assert_array_equal(truth[:, -1, 0, 0], [26, 52])
            path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                local._sample(src)

    def test_impact_restart_is_independent_of_recursive_forecast(self):
        initial = np.zeros((2, 5, 13))
        initial[..., 6] = 1.
        hit = initial.copy()
        hit[..., 0] = .004
        hit[..., 8] = .9
        force = np.zeros((2, 24, 5, 3))
        force[..., 0] = np.arange(24)[None, :, None]
        truth = np.repeat(hit[:, None, :, :7], 12, axis=1)
        z = np.ones((2, 5, 8))
        calls = []

        def stub(s, f, layout, weights, code, mode, *, stride, stats):
            calls.append((mode, weights['id']))
            self.assertTrue(stats)
            self.assertEqual(stride, 2)
            index = int(f[0, 0, 0, 0])
            np.testing.assert_array_equal(s, hit if index == 2 else initial)
            np.testing.assert_array_equal(f, force[:, index:index+f.shape[1]])
            np.testing.assert_array_equal(code, z)
            t = f.shape[1]//stride
            pred = np.repeat(s[:, None, :, :7], t, axis=1)
            s.fill(-1.)
            code.fill(-1.)
            f.fill(-1.)
            return pred, counts(mode, len(s)*t)

        report = local._compare(stub, np.array([1, 2]), initial, hit, force, (None,)*5,
                                z, truth, {'id': 'main'}, {'id': 'ctrl'})
        self.assertEqual(calls.count(('adaptive', 'main')), 3)
        self.assertEqual(calls.count(('adaptive', 'ctrl')), 3)
        self.assertEqual(len(calls), 21)
        for mode in local.MODES:
            self.assertEqual(report['first_step_solver'][mode]['steps'], 2)
            self.assertEqual(report['impact_step_solver'][mode]['steps'], 2)
            self.assertAlmostEqual(report['impact_step_error'][mode]['xyz_mm'], 0.)
            self.assertAlmostEqual(report['methods'][mode]['step_2']['xyz_mm'], 4.)
            self.assertEqual(report['methods'][mode]['solver']['steps'], 24)
        json.dumps(report, allow_nan=False)

    def test_false_diagnostics_rejected(self):
        for mode, change in [('scalar', {'inner': 3}), ('adaptive', {'inner': 1000}),
                             ('control', {'loose': 0}), ('tight', {'outer': 4})]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                local._info({**counts(mode, 4), **change}, 4, mode)


if __name__ == '__main__':
    unittest.main()
