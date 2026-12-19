"""Spin correction, event weighting, checkpoint loading and compatibility checks."""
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
    from coupled_lab.engine import Engine
    from coupled_lab.model import rollout
    from recursive_lab.model import inputs, network, without_spin
    from recursive_lab.pack import load_weights
    from shooting_lab import train, selection
    from unified_lab.shapes import catalog, offsets


def scene():
    # One airborne off-centre pair, one airborne free-flight control.
    s = np.zeros((2, 2, 13))
    s[..., 6] = 1.
    s[..., 0] = [-.034, .034]
    s[..., 2] = .25
    s[..., 7] = [1., -1.]
    s[..., 8] = [.3, -.1]
    s[..., 10] = [1., -8.]
    s[..., 12] = [2., -3.]
    s[1, :, 0] = [-.19, .19]
    return s, (offsets(catalog()[11]), offsets(catalog()[3])), np.zeros((2, 2, 8))


def weights(net):
    return {k: v.numpy().copy() for k, v in net.state_dict().items()}


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class ShootingTrainingTests(unittest.TestCase):
    def test_onsets_sustained_groups_and_window_priority(self):
        # Hits 0 and 6 have five quiet bins between them. The hit at 13
        # follows six consecutive quiet bins and begins a second episode.
        events = torch.tensor([[0, 0], [0, 6], [0, 13], [0, 14], [1, 19]])
        one = train.event_classes(events, 3, 20, 1)
        self.assertEqual(one[0, [0, 6, 7, 12, 13, 14]].tolist(), [1, 1, 0, 0, 2, 2])
        self.assertEqual(one[1, 19].item(), 1)
        self.assertEqual(one[2].sum().item(), 0)
        labels = train.event_classes(events, 3, 20, 12)
        self.assertEqual(labels[0].tolist(), [1, 1, 2, 2, 2, 2, 2, 2, 2])
        self.assertEqual(labels[1].tolist(), [0]*8+[1])
        self.assertEqual(labels[2].sum().item(), 0)

    def test_control_is_uniform_and_weights_preserve_scale(self):
        q = torch.tensor([2., 4., 8.], requires_grad=True)
        w = torch.tensor(train.EVENT_WEIGHTS)
        control = train.weighted(q, torch.ones_like(q))
        full = train.weighted(q, w)
        torch.testing.assert_close(control, q.mean())
        torch.testing.assert_close(full, train.weighted(q, 5*w))
        self.assertGreater(full, control)
        torch.testing.assert_close(torch.autograd.grad(full, q)[0], w/w.sum())

    def test_identity_and_disabled_head_reproduce_previous_rollout(self):
        s, layout, z = scene()
        force = np.zeros((2, 12, 2, 3))
        base = load_weights(train.BASE)
        model = weights(train.pretrained())
        self.assertEqual(sum(v.size for v in model.values()), 3519)
        expected = rollout(s, force, layout, base, z, stride=2)
        for candidate in (model, without_spin(model)):
            pred = rollout(s, force, layout, candidate, z, stride=2)
            np.testing.assert_array_equal(pred, expected)
        model['contact.4.bias'][0] += .1
        plain = without_spin(model)
        self.assertFalse(np.array_equal(plain['4.bias'], base['4.bias']))
        with self.assertRaises(ValueError):
            without_spin(base)
        del model['spin.4.bias']
        with self.assertRaises(RuntimeError):
            network(model)

    def test_internal_couple_no_flight_torque_and_finite_gradients(self):
        state, shape = inputs(*scene())
        net = train.pretrained().double()
        base = network(without_spin(weights(net)))
        sim = Engine(2, 'cpu', torch.double)
        force = torch.zeros_like(state[0])
        before, info = sim.step(state, force, shape, base, diagnostics=True)
        self.assertGreater(info['pair_points'][0], 0)
        self.assertEqual(info['pair_points'][1], 0)
        with torch.no_grad():
            net.spin[4].bias.fill_(.6)
        after = sim.step(state, force, shape, net)
        difference = after[3]-before[3]
        self.assertGreater(difference[0].norm(), 1.e-8)
        self.assertLess(difference[0].sum(0).abs().max(), 1.e-13)
        self.assertEqual(difference[1].norm(), 0.)
        torch.testing.assert_close(after[2], before[2], atol=0., rtol=0.)
        self.assertGreater((after[1][0]-before[1][0]).norm(), 1.e-6)
        after[3].square().sum().backward()
        self.assertGreater(net.spin[4].bias.grad.norm(), 0.)
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_control_only_changes_event_priorities(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path/'weights.npz', **weights(train.pretrained()))
            history = []
            for step in [*range(100, 1401, 100), 1440]:
                decays = sum(step >= int(1440*f) for f in (.4, .7, .9))
                history.append(dict(step=step, mm=1., deg=2., spin=3., score=6.,
                                    rate=float(np.float32(.0005/4**decays))))
            trace = dict(seed=27028, dt=1/60, horizon=12, streams=48, crops=48, reset=False,
                         train_worlds=192, seconds=72, steps=1440, parameters=3519, lags=[1, 3, 6, 12],
                         weights=[1., 2., .10, .012], manifest_sha256=train.MANIFEST,
                         spin_widths=[22, 24, 16, 3], pretrained_sha256=train.BASE_SHA,
                         quiet_bins=6, momentum_weight=10., energy_weight=.25, selected=100,
                         history=history, selection='200 ms validation mm + degrees + rad/s')
            log = path/'train.json'
            for control, rates in [(True, [1.]*3), (False, [.65, 1.4, 1.8])]:
                metadata = dict(trace, control=control, event_weights=rates)
                log.write_text(json.dumps(metadata), encoding='utf8')
                _, best = selection._checkpoint(path, control)
                self.assertEqual(best['step'], 100)
                for field, bad in [('energy_weight', 0.), ('event_weights', [1., 1., .5]),
                                   ('pretrained_sha256', 'bad'), ('selected', 500)]:
                    log.write_text(json.dumps({**metadata, field: bad}), encoding='utf8')
                    with self.assertRaises(ValueError):
                        selection._checkpoint(path, control)
            with patch.object(train, 'BASE', path/'weights.npz'), self.assertRaises(ValueError):
                train.pretrained()


if __name__ == '__main__':
    unittest.main()
