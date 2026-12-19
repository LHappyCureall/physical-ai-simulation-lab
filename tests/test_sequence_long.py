"""V37–V38 long rollout causality, body order and validation-only selection."""
import unittest

import numpy as np
import torch
from torch.nn.functional import normalize

from object_lab.protocol import DEV, POOL, SPLITS, TEST
from sequence_lab.long_blind import KEY
from sequence_lab.long_model import INPUTS, Fusion, combine, cost, features, flatten
from sequence_lab.long_score import chosen, estimate, metrics
from sequence_lab.long_train import examples


def fixture():
    gen = torch.Generator().manual_seed(381)
    a, b = torch.randn(2, 2, 13, 5, 7, generator=gen).unbind()
    for x in (a, b):
        x[..., :3].mul_(.1)
        x[..., 3:] = normalize(x[..., 3:], dim=-1)
    z = torch.randn(2, 5, 8, generator=gen)
    impulse = torch.randn(2, 13, 5, 3, generator=gen)*.1
    return a, b, a[:, 0].clone(), z, impulse


def network(memory=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(382)
        net = Fusion(memory)
        torch.nn.init.xavier_uniform_(net.head.weight)
        return net


class Readout(unittest.TestCase):
    def test_fresh_split(self):
        self.assertEqual(SPLITS[KEY], (8, 8, 84, 38408))
        self.assertEqual([k for k, spec in SPLITS.items() if spec[-1] == 38408], [KEY])
        self.assertFalse(set(TEST).intersection(POOL+DEV))

    def test_event_window_and_all_frame_overlap(self):
        path = np.zeros((2, 60, 2, 7))
        path[..., 6] = 1.
        path[:, :, 1, 0] = .2
        truth = path.copy()
        truth[1, 17:27, :, 0] += .001
        repeated = np.array([1]), np.array([17])
        result = metrics(path, truth, [np.zeros((1, 2))]*2, repeated)
        self.assertAlmostEqual(result['xyz_mm']['second_impact_1s'], 1.)
        self.assertAlmostEqual(result['xyz_mm']['mean'], 1./12.)
        self.assertEqual(result['overlap']['pair_samples'], 120)

    def test_prefix_and_chunked_inference(self):
        a, b, initial, z, impulse = fixture()
        x = features(a, b, initial, z, impulse)
        prefix = features(a[:, :6], b[:, :6], initial, z, impulse[:, :6])
        self.assertEqual(x.shape, (10, 13, INPUTS))
        torch.testing.assert_close(x[:, :6], prefix)
        net = network()
        u, v = flatten(a), flatten(b)
        path, _ = net(x, u, v)
        first, carry = net(prefix, u[:, :6], v[:, :6])
        tail, _ = net(x[:, 6:], u[:, 6:], v[:, 6:], carry)
        torch.testing.assert_close(torch.cat((first, tail), 1), path)
        self.assertGreater(float((net(x[:, 6:], u[:, 6:], v[:, 6:])[0]-tail).detach().abs().max()),
                           1.e-5)

    def test_reset_control_forgets_hidden_state(self):
        a, b, initial, z, impulse = fixture()
        x, u, v = features(a, b, initial, z, impulse), flatten(a), flatten(b)
        recurrent, reset = network(), network(False)
        path, _ = reset(x, u, v)
        separate = [recurrent(x[:, i:i+1], u[:, i:i+1], v[:, i:i+1])[0] for i in range(13)]
        torch.testing.assert_close(path, torch.cat(separate, 1))

    def test_body_permutation_and_batch_isolation(self):
        a, b, initial, z, impulse = fixture()
        net = network()
        def result(ix, w):
            u, v = a[w, :, ix], b[w, :, ix]
            x = features(u, v, initial[w, ix], z[w, ix], impulse[w, :, ix])
            return estimate(net, (x, flatten(u), flatten(v)), u.shape)

        perm = [3, 0, 1, 4, 2]
        reference = result(slice(None), slice(None))
        np.testing.assert_allclose(reference[:1, :, perm], result(perm, slice(1)), atol=1.e-6)

    def test_quaternion_invariance_including_pi_tie(self):
        a, b, initial, z, impulse = fixture()
        a[0, 0, 0, 3:] = torch.tensor([0., 0., 0., 1.])
        b[0, 0, 0, 3:] = torch.tensor([0., 1., 0., 0.])
        c = b.clone()
        c[..., 3:] *= -1
        torch.testing.assert_close(features(a, b, initial, z, impulse), features(a, c, initial, z, impulse))
        output = torch.full_like(a[..., :3], .3)
        merged = combine(a, b, output)
        torch.testing.assert_close(merged, combine(a, c, output))
        torch.testing.assert_close(merged[..., 3:].norm(dim=-1), torch.ones_like(a[..., 0]))
        torch.testing.assert_close(combine(a, a, output), a)
        torch.testing.assert_close(cost(merged, b), cost(merged, c))

    def test_force_resampling_and_gradients(self):
        a, b, initial, z, impulse = fixture()
        commands = (10.*impulse).repeat_interleave(12, dim=1)
        data = examples(a, b, initial, z, commands.numpy(), 120)
        sixty = examples(a, b, initial, z, commands[:, ::2].numpy(), 60)
        torch.testing.assert_close(data[0], sixty[0])
        torch.testing.assert_close(data[0], features(a, b, initial, z, impulse))
        with self.assertRaises(ValueError):
            examples(a, b, initial, z, commands[:, 1:].numpy(), 120)
        net = network()
        cost(net(*data)[0], flatten(a)).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_validation_selection_and_completeness(self):
        row = dict(updates=2880, selected=720, history=[
            dict(step=k, validation=dict(objective=abs(k-720))) for k in range(0, 2881, 120)])
        self.assertEqual(chosen(row)['step'], 720)
        with self.assertRaises(ValueError):
            chosen(dict(row, selected=2880))
        with self.assertRaises(ValueError):
            chosen(dict(row, history=row['history'][:-1]))


if __name__ == '__main__':
    unittest.main()
