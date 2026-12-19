"""CPU checks for V33 fine-tuning, the rotation objective and its control."""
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
    from fidelity_lab import train, selection
    from recursive_lab.engine import rotation
    from recursive_lab.pack import load_weights


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class FidelityTrainingTests(unittest.TestCase):
    def test_rotation_increments_are_invariant_to_independent_origins(self):
        p = torch.tensor([[[.2, -.3, .5]]], dtype=torch.double)
        a, b = rotation(p), rotation(p.roll(1, -1))
        motion = rotation(p.roll(2, -1))
        zero = torch.zeros_like(p)
        self.assertAlmostEqual(train.rotation_loss(a, motion@a, b, motion@b, zero).item(), 0.)
        self.assertGreater(train.rotation_loss(a, a@motion, b, motion@b, zero), .01)
        drift = zero.clone()
        drift[..., 0] = .1
        actual = train.rotation_loss(a, a, b, b, drift)
        self.assertAlmostEqual(actual.item(), .06*(np.sqrt(.01+.001**2)-.001))

    def test_smooth_angle_values_and_gradients_at_zero_and_pi(self):
        v = torch.zeros(3, 1, 3, dtype=torch.double)
        v[:, 0, 2] = torch.tensor([0., np.pi/2, np.pi], dtype=v.dtype)
        v.requires_grad_()
        identity = torch.eye(3, dtype=v.dtype).expand(3, 1, 3, 3)
        cost = train.rotation_loss(identity, rotation(v), identity, identity, torch.zeros_like(v))
        self.assertAlmostEqual(cost[0].item(), 0.)
        self.assertAlmostEqual(cost[1].item(), train.ANGLE*(np.pi/2-.001), places=8)
        self.assertGreater(cost[2], cost[1])
        grad, = torch.autograd.grad(cost.sum(), [v])
        self.assertTrue(torch.isfinite(grad).all())
        self.assertAlmostEqual(grad[1, 0, 2].item(), train.ANGLE, places=5)

    def test_initialization_and_frozen_hidden_layers(self):
        net = train.pretrained()
        checkpoint = load_weights(train.BASE)
        self.assertEqual(sum(t.numel() for t in net.parameters() if t.requires_grad), 2567)
        for k, v in net.named_parameters():
            np.testing.assert_array_equal(v.detach().numpy(), checkpoint[k])
            self.assertEqual(v.requires_grad, not k.startswith(('spin.0.', 'spin.2.')))
        with patch.object(train, 'BASE_SHA', 'unexpected'), self.assertRaisesRegex(ValueError, 'frozen'):
            train.pretrained()

    def test_selection_rejects_changes_to_protocol_or_frozen_parameters(self):
        history = []
        for step in [*range(100, 1401, 100), 1440]:
            decays = sum(step >= int(1440*f) for f in (.4, .7, .9))
            history.append(dict(step=step, mm=1., deg=2., spin=3., score=6.,
                                rate=float(np.float32(.00015/4**decays))))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            weights = load_weights(train.BASE)
            np.savez(path/'weights.npz', **weights)
            trace = dict(seed=27028, dt=1/60, horizon=24, streams=48, crops=24, reset=False,
                         train_worlds=192, seconds=72, steps=1440, parameters=3519, lags=[1, 3, 6, 12, 24],
                         weights=[1., 2., .10, .012], manifest_sha256=train.MANIFEST,
                         spin_widths=[22, 24, 16, 3], pretrained_sha256=train.BASE_SHA,
                         trainable=2567, frozen=['spin.0','spin.2'], rotation_ramp=[3,6,12,24],
                         momentum_weight=10., energy_weight=.25, selected=100, history=history,
                         selection='200 ms validation mm + degrees + rad/s')
            log = path/'train.json'
            for control in [False, True]:
                row = dict(trace, control=control, angle_weight=0. if control else .22,
                           drift_weight=0. if control else .06)
                log.write_text(json.dumps(row), encoding='utf8')
                self.assertEqual(selection._checkpoint(path, control)[1]['step'], 100)
                for field, bad in [('rotation_ramp', [24]), ('selected', 500), ('drift_weight', .03)]:
                    log.write_text(json.dumps({**row, field: bad}), encoding='utf8')
                    with self.assertRaises(ValueError):
                        selection._checkpoint(path, control)
            log.write_text(json.dumps(row), encoding='utf8')
            weights['spin.0.bias'][0] += .5
            np.savez(path/'weights.npz', **weights)
            with self.assertRaisesRegex(AssertionError, 'Frozen layer'):
                selection._checkpoint(path, True)

    def test_paired_sampling_and_drift_loss_with_detached_carry(self):
        def dataset(src, key, device):
            worlds = 192 if key == 'i27train' else 24
            xyz = torch.zeros(1, 1, 4, 3).expand(worlds, 4321, 4, 3)
            rot = torch.eye(3).expand(worlds, 4321, 4, 3, 3)
            force = torch.arange(4320.).reshape(1, -1, 1, 1).expand(worlds, -1, 4, 3)
            mass = torch.ones(worlds, 4, 1)
            shape = (mass, mass, mass, mass, rot[:, 0], rot[:, 0])
            hits = torch.stack((torch.arange(240)%worlds, torch.full((240,), 120)), 1)
            return (xyz, rot, xyz, xyz, force), shape, hits

        class Engine:
            def __init__(self, *args):
                pass

            def step(self, state, force, shape, net):
                p, r, v, L = state
                if len(p) == 72:
                    calls.append((L.detach().clone(), force.clone()))
                return p, r, v, L+net.spin[4].bias[0]*.001+.01

        def optimize(out, net, loss, validate, meta, device, steps, lr):
            self.assertEqual(steps*meta['horizon']*meta['streams'], 192*4320*2)
            self.assertEqual(meta['control'], control)
            self.assertEqual(meta['trainable'], 2567)
            for _ in range(2):
                net.zero_grad(set_to_none=True)
                cost = loss()
                cost.backward()
                self.assertGreater(net.spin[4].bias.grad.norm(), 0.)
                losses.append(cost.item())

        logs, losses = [], []
        with torch.random.fork_rng(devices=[]), patch.object(train, '_digest', side_effect=lambda p: train.BASE_SHA if p == train.BASE else train.MANIFEST), \
                patch.object(train, 'init', side_effect=lambda _, seed: torch.manual_seed(seed)), \
                patch.object(train, 'dataset', side_effect=dataset), patch.object(train, 'Engine', Engine), \
                patch.object(train, 'optimize', side_effect=optimize):
            for control in (False, True):
                calls = []
                train.train('.', None, device='cpu', control=control)
                self.assertEqual(len(calls), 48)
                L, f = calls[24]
                self.assertGreater(L[:48].norm(), 0.)
                self.assertEqual(L[48:].norm().item(), 0.)
                self.assertTrue((f[:48] == 24).all())
                self.assertTrue(((f[48:60] >= 97) & (f[48:60] <= 120)).all())
                logs.append(torch.stack([x for _, x in calls]))
        torch.testing.assert_close(logs[0], logs[1], atol=0., rtol=0.)
        self.assertGreater(losses[0], losses[2])


if __name__ == '__main__':
    unittest.main()
