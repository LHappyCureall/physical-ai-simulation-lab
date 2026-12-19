"""Synthetic V29 archive and blind rollout scoring checks. No held-out states required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from adjoint_lab import predict, score
    from implicit_lab import predict as base
    from recursive_lab.engine import Residual


def series(ticks=60):
    data = np.zeros((2, ticks, 2, 7))
    data[..., 0] = [-.12, .12]
    data[..., 2] = .15
    data[..., 6] = 1.
    return data


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class AdjointForecastTests(unittest.TestCase):
    def test_blind_inputs_and_archive_integrity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'data').mkdir()
            (root/'model').mkdir()
            w = Residual()
            np.savez(root/'model/weights.npz', **{k: t.numpy() for k, t in w.state_dict().items()})
            # Only the probe, initial state, IDs and commands are present.
            source = root/'data/a29five.npz'
            s = np.zeros((2, 2, 13))
            s[..., :7] = series(1)[:, 0]
            np.savez(source, state0=s, ids=np.tile([11, 3], (2, 1)), force=np.zeros((2, 12, 2, 3)),
                     probe_state=np.repeat(s[:, None], 121, axis=1), probe_force=np.zeros((2, 120, 2, 3)))
            with patch.object(base.prior, 'load', return_value={}), patch.object(
                    base, 'identify', return_value=np.zeros((2, 2, 8))), patch.object(
                    predict, 'WEIGHTS', root/'model/weights.npz'):
                predict.generate(root, 'a29five', 'full', 'cpu')
                out, rec = predict.archived(root, 'a29five', 'full', (2, 1, 2, 7))
                self.assertEqual(rec['stats']['steps'], 12)
                self.assertTrue(np.isfinite(out).all())
                row = root/'predictions/a29five_full.json'
                bad = json.loads(row.read_text(encoding='utf8'))
                bad['stats']['inner'] = 9999
                row.write_text(json.dumps(bad), encoding='utf8')
                with self.assertRaisesRegex(ValueError, 'iteration'):
                    predict.archived(root, 'a29five', 'full', out.shape)
                source.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    predict.archived(root, 'a29five', 'full', out.shape)

    def test_secant_angular_momentum_uses_world_frame_and_sign_invariance(self):
        start = series(1)[:, 0]
        yaw = Rotation.from_rotvec([0., 0., np.pi/2])
        start[..., 3:7] = yaw.as_quat()
        future = series(6)
        for k in range(6):
            # World y coincides with local x after the initial yaw.
            spin = Rotation.from_rotvec([0., .2*(k+1), 0.])
            future[:, k, :, 3:7] = (-1)**k*(spin*yaw).as_quat()
        I = np.broadcast_to(np.diag([.003, .001, .002]), (2, 2, 3, 3))
        L = score.secant_momentum(start, future, I)
        np.testing.assert_allclose(L[..., 1], .006, atol=1.e-12)
        np.testing.assert_allclose(L[..., [0, 2]], 0., atol=1.e-12)

    def test_equal_readout_does_not_mutate_or_use_control(self):
        first, second = series(3), series(3)
        second[..., 0] += .02
        second[..., 3:7] *= -1
        copies = first.copy(), second.copy()
        layout = [np.zeros((1, 2))]*2
        out = score.equal_readout({'v27': first, 'full': second}, layout, np.zeros((2, 2, 8)))
        np.testing.assert_allclose(out[..., 0], first[..., 0]+.01)
        np.testing.assert_allclose(abs(out[..., 6]), 1.)
        np.testing.assert_array_equal(first, copies[0])
        np.testing.assert_array_equal(second, copies[1])

    def test_impact_windows_world_pairing_and_tail(self):
        truth, pred = series(120), series(120)
        pred[0, 1:11, :, 0] += .002
        pred[1, 2:12, :, 0] += .004
        pred[:, -60:, :, 0] += .009
        events = {'2': [(0, 1), (1, 2)]}
        inertia = np.broadcast_to(np.eye(3), (2, 2, 3, 3))
        start = truth[:, 0]
        reference = score.secant_momentum(start, truth, inertia)
        rows = {}
        for name in ('v27', 'control', 'full', 'equal'):
            row = {'impacts': {'2': {'by_world_deg': [0., 0.]}},
                   'xyz_mm': {'per_world': [0., 0.]}, 'angle_deg': {'per_world': [0., 0.]}}
            forecast = pred if name == 'v27' else truth
            score._free(row, forecast, truth, events, start, inertia, reference)
            rows[name] = row
        self.assertAlmostEqual(rows['v27']['last_six']['xyz_mm']['mean'], 9.)
        comparison = score._paired(rows)['v27_vs_full']['impact_2_mm']
        self.assertAlmostEqual(comparison['mean'], 3.)
        np.testing.assert_allclose(comparison['ci95'], [2., 4.])
        self.assertEqual(comparison['worlds'], 2)
        rows['full']['impacts']['2']['world_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'cohorts'):
            score._paired(rows)

    def test_paddle_scores_contact_subset(self):
        truth, pred = series(10), series(10)
        pred[:, -1, 0, 0] += [.001, .003]
        hit = np.array([True, False])
        row = {}
        score._arm(row, pred, truth, hit)
        self.assertAlmostEqual(row['contact_target_mm'], 1.)
        np.testing.assert_allclose(row['target_per_world_mm'], [1., 3.])


if __name__ == '__main__':
    unittest.main()
