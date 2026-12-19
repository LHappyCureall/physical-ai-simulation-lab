"""Synthetic V33 archive and blind rollout scoring checks. No held-out states required."""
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
    from fidelity_lab import predict, score, local
    from implicit_lab import predict as base
    from recursive_lab.model import SpinResidual


def series(ticks=60):
    data = np.zeros((2, ticks, 2, 7))
    data[..., 0] = [-.12, .12]
    data[..., 2] = .15
    data[..., 6] = 1.
    return data


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class FidelityForecastTests(unittest.TestCase):
    def test_confirmation_changes_only_recording_source(self):
        root = Path('reference/fidelity')
        self.assertEqual(predict.source(root, 'f33five'), root)
        self.assertEqual(predict.source(root, 'f33eight'), root)
        self.assertEqual(predict.source(root, 'f33confirm'), root/'confirm')
        with patch.object(predict, 'digest', side_effect=str):
            for method in predict.METHODS:
                first = predict.hashes(root, 'f33eight', method)
                repeat = predict.hashes(root, 'f33confirm', method)
                self.assertEqual(repeat.pop('source'), str(root/'confirm/data/f33confirm.npz'))
                self.assertEqual(first.pop('source'), str(root/'data/f33eight.npz'))
                self.assertEqual(first, repeat)

    def test_blind_inputs_and_archive_integrity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'data').mkdir()
            (root/'model').mkdir()
            w = SpinResidual()
            np.savez(root/'model/weights.npz', **{k: t.numpy() for k, t in w.state_dict().items()})
            # Only the probe, initial state, IDs and commands are present.
            source = root/'data/f33five.npz'
            s = np.zeros((2, 2, 13))
            s[..., :7] = series(1)[:, 0]
            np.savez(source, state0=s, ids=np.tile([11, 3], (2, 1)), force=np.zeros((2, 12, 2, 3)),
                     probe_state=np.repeat(s[:, None], 121, axis=1), probe_force=np.zeros((2, 120, 2, 3)))
            with patch.object(base.prior, 'load', return_value={}), patch.object(
                    base, 'identify', return_value=np.zeros((2, 2, 8))), patch.object(
                    predict, 'WEIGHTS', root/'model/weights.npz'):
                predict.generate(root, 'f33five', 'full', 'cpu')
                out, rec = predict.archived(root, 'f33five', 'full', (2, 1, 2, 7))
                self.assertEqual(rec['stats']['steps'], 12)
                self.assertTrue(np.isfinite(out).all())
                row = root/'predictions/f33five_full.json'
                bad = json.loads(row.read_text(encoding='utf8'))
                bad['stats']['inner'] = 9999
                row.write_text(json.dumps(bad), encoding='utf8')
                with self.assertRaisesRegex(ValueError, 'iteration'):
                    predict.archived(root, 'f33five', 'full', out.shape)
                source.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    predict.archived(root, 'f33five', 'full', out.shape)

    def test_equal_readout_does_not_mutate_or_use_control(self):
        first, second = series(3), series(3)
        second[..., 0] += .02
        second[..., 3:7] *= -1
        copies = first.copy(), second.copy()
        layout = [np.zeros((1, 2))]*2
        out = score.equal_readout({'v31': first, 'full': second}, layout, np.zeros((2, 2, 8)))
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
        for name in ('v31', 'control', 'full', 'equal'):
            row = {'impacts': {'2': {'by_world_deg': [0., 0.]}},
                   'xyz_mm': {'per_world': [0., 0.]}, 'angle_deg': {'per_world': [0., 0.]}}
            forecast = pred if name == 'v31' else truth
            score._free(row, forecast, truth, events, start, inertia, reference)
            rows[name] = row
        self.assertAlmostEqual(rows['v31']['last_six']['xyz_mm']['mean'], 9.)
        comparison = score._paired(rows)['v31_vs_full']['impact_2_mm']
        self.assertAlmostEqual(comparison['mean'], 3.)
        np.testing.assert_allclose(comparison['ci95'], [2., 4.])
        self.assertEqual(comparison['worlds'], 2)
        rows['full']['impacts']['2']['world_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'cohorts'):
            score._paired(rows)

    def test_integrated_spin_error_honors_reversals(self):
        errors = np.zeros((2, 25, 3, 3))
        # Linear reversal in world y. Its integral vanishes after 24 steps.
        errors[0, :, :, 1] = np.linspace(1., -1., 25)[:, None]
        errors[1, :, :, 0] = 2.
        drift = local._drift(errors, np.zeros_like(errors))
        self.assertAlmostEqual(drift[0, 11], .1)
        self.assertAlmostEqual(drift[0, 23], 0.)
        self.assertAlmostEqual(drift[1, 11], .4)
        self.assertAlmostEqual(drift[1, 23], .8)

    def test_branch_labels_and_checkpoint_ablation(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            for folder in ('model', 'control'):
                (root/folder).mkdir()
                net = SpinResidual()
                with torch.no_grad():
                    net.contact[4].bias.fill_(.3 if folder == 'model' else -.4)
                    net.spin[4].bias.fill_(.6)
                np.savez(root/folder/'weights.npz', **{k: t.numpy() for k, t in net.state_dict().items()})
            main = predict.weights(root, 'full')
            control = predict.weights(root, 'control')
            self.assertFalse(np.array_equal(main['contact.4.bias'], control['contact.4.bias']))
            with self.assertRaises(ValueError):
                predict.checkpoint(root, 'unknown')
            with self.assertRaises(ValueError):
                predict.run(root, 'arm34test', 'full', 'cpu')

    def test_local_window_uses_two_recorded_impacts_per_world(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src = root/'data'
            src.mkdir()
            path = src/'f33five.npz'
            pair = np.zeros((48, 96, 2, 2))
            pair[:, [3, 6, 13, 31], 0, 1] = .01
            state = np.zeros((48, 97, 2, 13))
            state[..., 7] = np.arange(97)[None, :, None]
            state[..., 6] = 1.
            commands = state[:, :-1, :, 7:10].copy()
            np.savez(path, pair=pair, state=state)
            meta = {'physics_hz': 120, 'files': {path.name: {'sha256': local._digest(path)}}}
            (src/'manifest.json').write_text(json.dumps(meta), encoding='utf8')
            with patch.object(local, 'inputs', return_value=(
                    state[:, 0], commands, (None, None), {}, np.zeros((48, 2, 8)))):
                _, event, truth, force, _, _ = local._sample(root)
            self.assertEqual(len(event), 96)
            np.testing.assert_array_equal(event[:4], [1, 2, 1, 2])
            np.testing.assert_array_equal(truth[:2, 0, 0, 7], [1., 29.])
            np.testing.assert_array_equal(force[:2, 0, 0, 0], [1., 29.])
            np.testing.assert_array_equal(truth[:2, -1, 0, 7], [49., 77.])


if __name__ == '__main__':
    unittest.main()
