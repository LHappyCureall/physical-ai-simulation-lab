"""Physics, causality and cohort integrity for V47 and V48."""
import unittest
from pathlib import Path

import numpy as np
import torch

from adjoint_lab.score import secant_momentum
from horizon_lab.long_model import exponential
from object_lab.protocol import SPLITS
from passage_lab.long_filter import filter_pose
from return_lab.long_blind import KEY
from return_lab.long_memory import confidence, stabilize, verify
from return_lab.long_rate import measured
from return_lab.long_score import HISTORY, metrics
from return_lab.long_train import (MODES, SEEDS, STEPS, SpinMemory, augment,
                                   checkpoints, inertia, momentum)


def sample():
    g = torch.Generator().manual_seed(48408)
    q = torch.nn.functional.normalize(torch.randn((2, 15, 3, 4), generator=g, dtype=torch.float64), dim=-1)
    ids = np.array([[2, 5, 6], [7, 4, 9]])
    tensor = inertia(ids, np.zeros((2, 3, 8)))
    return q, tensor


class AngularMomentum(unittest.TestCase):
    def test_torch_momentum_matches_independent_scipy_oracle(self):
        q, tensor = sample()
        pose = np.zeros((2, 15, 3, 7))
        pose[..., 3:] = q.numpy()
        reference = secant_momentum(pose[:, 0], pose[:, 1:], tensor.numpy().reshape(2, 3, 3, 3))
        values = momentum(q.transpose(1, 2).flatten(0, 1), tensor)
        expected = reference.transpose(0, 2, 1, 3).reshape(6, 14, 3)
        np.testing.assert_allclose(values.numpy(), expected, rtol=1.e-8, atol=1.e-10)
        q[:, ::2] *= -1
        torch.testing.assert_close(momentum(q.transpose(1, 2).flatten(0, 1), tensor), values)

    def test_constant_principal_spin_and_differentiability(self):
        phi = torch.zeros((1, 10, 3), dtype=torch.float64)
        phi[0, :, 2] = .2*torch.arange(10, dtype=torch.float64)
        q = exponential(phi).requires_grad_(True)
        tensor = torch.diag(torch.tensor([.0001, .0002, .0003], dtype=q.dtype))[None]
        value = momentum(q, tensor)
        expected = torch.zeros_like(value)
        expected[..., 2] = .0006
        torch.testing.assert_close(value, expected)
        self.assertTrue(torch.autograd.gradcheck(lambda u: momentum(u, tensor), (q,)))

    def test_velocity_audit_uses_exact_twelve_tick_intervals(self):
        state = np.zeros((1, 37, 1, 13))
        state[..., 6] = 1.
        state[0, :, 0, 12] = np.arange(37)
        state[0, :12, 0, 12] = 1000.
        tensor = torch.eye(3, dtype=torch.float64)[None]*.0001
        value = measured(state, tensor)
        np.testing.assert_allclose(value[0, :, 2], [.0018, .003])
        np.testing.assert_array_equal(value[0, :, :2], 0.)
        with self.assertRaises(ValueError):
            measured(state[:, :-1], tensor)

    def test_shapes_scale_with_probe_mass_and_preserve_products_of_inertia(self):
        ids = np.array([[2, 2]])
        z = np.zeros((1, 2, 8))
        z[0, :, 0] = [-1., 1.]
        moment = inertia(ids, z)
        torch.testing.assert_close(moment[0]/.12, moment[1]/.33)
        self.assertTrue((torch.linalg.eigvalsh(moment) > 0.).all())
        torch.testing.assert_close(moment.transpose(1, 2), moment)
        self.assertGreater(abs(float(moment[0, 0, 1])), 0.)

    def test_causal_features_and_recurrent_state(self):
        q, tensor = sample()
        q = q.float()
        path = torch.cat((torch.zeros_like(q[..., :3]), q), -1)
        g = torch.Generator().manual_seed(4811)
        x = torch.randn(6, 14, 44, generator=g)
        full = augment(x, path[:, 1:], path[:, 1:], path[:, 0], tensor.float())
        half = augment(x[:, :7], path[:, 1:8], path[:, 1:8], path[:, 0], tensor.float())
        torch.testing.assert_close(half, full[:, :7])
        base = path[:, 1:].transpose(1, 2).flatten(0, 1)
        gain = torch.rand(6, 14, 1, generator=g)
        model = SpinMemory()
        torch.nn.init.xavier_uniform_(model.head.weight)
        expected = model(full, base, gain)[0]
        a, h = model(half, base[:, :7], gain[:, :7])
        b, _ = model(full[:, 7:], base[:, 7:], gain[:, 7:], h)
        torch.testing.assert_close(torch.cat((a, b), 1), expected)
        torch.testing.assert_close(stabilize(expected, full, gain, 3., .98)[:, :7],
                                   stabilize(a, half, gain[:, :7], 3., .98))

    def test_uncertainty_reduces_trust_and_zero_recovers_old_filter(self):
        q, _ = sample()
        v = q.transpose(1, 2).flatten(0, 1)
        x = torch.zeros((*v.shape[:-1], 56), dtype=v.dtype)
        gain = torch.full_like(v[..., :1], .75)
        torch.testing.assert_close(confidence(x, 3.), torch.ones_like(gain))
        x[:, 2:, 44:47] = 1.
        self.assertTrue((confidence(x, 3.).diff(dim=1) <= 0.).all())
        torch.testing.assert_close(stabilize(v, x, gain, 0., .98), filter_pose(v, x, gain, .98))

    def test_momentum_score_distinguishes_static_from_perfect(self):
        q, tensor = sample()
        pred = q.transpose(1, 2).flatten(0, 1)
        measure, support = metrics(q, np.ones(q.shape[:-1], bool), tensor)
        self.assertTrue(min(support) > 0)
        perfect = measure(pred)
        held = measure(pred[:, :1].expand_as(pred))
        for k in ('angle_deg', 'repeat_momentum_mNms', 'rapid_momentum_mNms'):
            np.testing.assert_allclose(perfect[k], 0., atol=1.e-9)
            self.assertTrue((held[k] > 0.).all())

    def test_split_and_selected_checkpoints(self):
        self.assertEqual(SPLITS[KEY], (8, 8, 84, 48408))
        self.assertEqual([k for k, v in SPLITS.items() if v[-1] == 48408], [KEY])
        self.assertNotIn(KEY, HISTORY)
        self.assertEqual(sum(SPLITS[k][0] for k in HISTORY), 64)
        self.assertEqual(STEPS*len(SEEDS)*len(MODES), 6480)
        root = Path(__file__).resolve().parents[1]/'reference/return/long'
        self.assertEqual(len(checkpoints(root)), 6)
        self.assertGreaterEqual(verify(root)[0], 0.)


if __name__ == '__main__':
    unittest.main()
