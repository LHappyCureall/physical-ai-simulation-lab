"""Tests of V29 work balance, impulse targets, carried streams and checkpoint audits."""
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
    from adjoint_lab import train, selection
    from recursive_lab.engine import rotation


def state():
    p = torch.zeros(1, 2, 3, dtype=torch.double)
    R = torch.eye(3, dtype=p.dtype).expand(1, 2, 3, 3).clone()
    return p, R, p.clone(), p.clone(), p.clone()


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class AdjointTrainingTests(unittest.TestCase):
    def test_impacts_transfer_energy_between_bodies(self):
        a, b = state(), state()
        mass = a[0].new_tensor([1., 2.]).view(1, 2, 1)
        force = torch.zeros_like(a[0])
        a[2][0, 0, 0] = 2.
        # Transfer two joules from body 0 translation to body 1 rotation.
        b[3][0, 1, 2] = 2.
        b[4][0, 1, 2] = 2.
        self.assertEqual(train.excess_energy(a, b, force, mass).item(), 0.)
        self.assertEqual(train.excess_energy(a, state(), force, mass).item(), 0.)
        b[2][0, 1, 0] = 1.
        b[2].requires_grad_()
        created = train.excess_energy(a, b, force, mass)
        self.assertAlmostEqual(created.item(), 1.)
        self.assertAlmostEqual(torch.autograd.grad(created, b[2])[0][0, 1, 0].item(), 2.)

    def test_gravity_and_signed_drive_work(self):
        a, b = state(), state()
        force = torch.zeros_like(a[0])
        mass = force.new_full((1, 2, 1), .5)
        a[0][0, 0, 2] = 1/9.81
        b[2][0, 0, 2] = -2.**.5
        self.assertAlmostEqual(train.excess_energy(a, b, force, mass).item(), 0.)
        b[0][0, 1, 0] = .25
        b[2][0, 1, 0] = 2.**.5
        self.assertAlmostEqual(train.excess_energy(a, b, force, mass).item(), .5)
        force[0, 1, 0] = 2.
        self.assertAlmostEqual(train.excess_energy(a, b, force, mass).item(), 0.)
        self.assertAlmostEqual(train.excess_energy(a, b, -force, mass).item(), 1.)

    def test_increments_cancel_offsets_and_use_world_rotations(self):
        anchor, target = state(), state()
        anchor[0][..., 0] = .21
        anchor[1].copy_(rotation(anchor[0].new_tensor([.3, .7, -.1])))
        delta = rotation(anchor[0].new_tensor([-.1, .2, .6]))
        target[0][..., 1] = .015
        target[1].copy_(delta)
        end = (anchor[0]+target[0], delta@anchor[1], *target[2:])
        torch.testing.assert_close(train.increment(anchor, end)[1], target[1])
        cost = train.supervision(anchor, end, state(), target, False)
        self.assertAlmostEqual(cost.item(), 0.)
        reversed_product = (end[0], anchor[1]@delta, *end[2:])
        self.assertGreater(train.supervision(anchor, reversed_product, state(), target, True), 0.)

    def test_inferred_inertia_and_momentum_ablation(self):
        p, R, v, _, L = state()
        R.copy_(rotation(p.new_tensor([0., 0., np.pi/2])))
        inv = torch.diag(p.new_tensor([.5, 1., 2.])).expand_as(R)
        L[..., 1] = 4.
        end = train.expanded((p, R, v, L), inv)
        torch.testing.assert_close(end[3][..., 1], torch.full_like(p[..., 1], 2.))
        # A measured contact impulse is allowed. Only a mismatch should cost.
        target = (*end[:4], L*.5)
        self.assertEqual(train.supervision(state(), end, state(), end, False).item(), 0.)
        self.assertEqual(train.supervision(state(), end, state(), target, True).item(), 0.)
        self.assertGreater(train.supervision(state(), end, state(), target, False), 0.)

    def test_stream_detach_sampling_and_paired_training(self):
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

            def step(self, s, f, shape, net):
                p, R, v, L = s
                if len(s[0]) == 96:
                    log.append((p.detach().clone(), f.clone()))
                return p+.003+.001*net[4].bias[0], R, v, L

        def optimize(out, net, loss, validate, meta, device, steps, lr):
            self.assertEqual(steps, 1440)
            self.assertEqual(meta['lags'], [1, 3, 6, 12])
            self.assertEqual(meta['streams']*meta['horizon']*steps, 192*4320)
            self.assertEqual(meta['control'], control)
            for _ in range(2):
                net.zero_grad(set_to_none=True)
                loss().backward()
                self.assertGreater(net[4].bias.grad.norm(), 0.)

        logs = []
        with torch.random.fork_rng(devices=[]), patch.object(train, '_digest', return_value=train.MANIFEST), \
                patch.object(train, 'init', side_effect=lambda _, seed: torch.manual_seed(seed)), \
                patch.object(train, 'dataset', side_effect=dataset), patch.object(train, 'Engine', Engine), \
                patch.object(train, 'optimize', side_effect=optimize):
            for control in (False, True):
                log = []
                train.train('.', None, device='cpu', control=control)
                self.assertEqual(len(log), 24)
                p, force = log[12]
                torch.testing.assert_close(p[:48], torch.full_like(p[:48], .036))
                self.assertEqual(p[48:].norm().item(), 0.)
                self.assertTrue((force[:48] == 12).all())
                self.assertTrue(((force[48:72] >= 109) & (force[48:72] <= 120)).all())
                logs.append(torch.stack([f for _, f in log]))
        torch.testing.assert_close(logs[0], logs[1], atol=0., rtol=0.)

    def test_frozen_archive_and_checkpoint_protocol(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path/'manifest.json').write_text('{}', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'manifest'):
                train.train(path, None, device='cpu')
            with patch.object(selection, 'TRAINING', path), self.assertRaisesRegex(ValueError, 'manifest'):
                selection.selection(path)
            net = train.Residual()
            np.savez(path/'weights.npz', **{k: v.numpy() for k, v in net.state_dict().items()})
            rows = []
            for step in [*range(100, 1401, 100), 1440]:
                decays = sum(step >= int(1440*f) for f in (.4, .7, .9))
                rows.append(dict(step=step, mm=1., deg=2., spin=3., score=6.,
                                 rate=float(np.float32(.0015/4**decays))))
            trace = dict(seed=27028, dt=1/60, streams=48, crops=48, horizon=12, steps=1440,
                         reset=False, train_worlds=192, seconds=72, history=rows, selected=100,
                         weights=[1., 2., .10, .012], lags=[1, 3, 6, 12], control=False,
                         momentum_weight=10., energy_weight=.25, manifest_sha256=train.MANIFEST,
                         parameters=2516, selection='200 ms validation mm + degrees + rad/s')
            file = path/'train.json'
            file.write_text(json.dumps(trace), encoding='utf8')
            self.assertEqual(selection._checkpoint(path, False)[1]['step'], 100)
            with self.assertRaisesRegex(ValueError, 'control'):
                selection._checkpoint(path, True)
            for field, value in [('selected', 200), ('lags', [12]), ('momentum_weight', 0.),
                                 ('manifest_sha256', 'changed'), ('history', rows[:-1])]:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    file.write_text(json.dumps({**trace, field: value}), encoding='utf8')
                    selection._checkpoint(path, False)


if __name__ == '__main__':
    unittest.main()
