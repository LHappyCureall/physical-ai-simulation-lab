"""Isolate event selection, impulse-stage balance, and free recursion after t-2."""
import unittest

import numpy as np

try:
    import torch
    from recursive_lab import local
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class LocalReplayTests(unittest.TestCase):
    def test_event_ordinal_quiet_gap_and_complete_windows(self):
        pair = np.zeros((4, 80, 2, 2))
        # A gap of 12 tick indices contains only 11 quiet ticks.
        pair[0, [5, 17, 30, 45], 0, 1] = .002
        pair[1, [1, 16], 0, 1] = .002
        pair[2, [58, 78], 0, 1] = .002
        pair[3, 8, 0, 1] = .001
        w, start, event = local._windows(pair)
        np.testing.assert_array_equal(w, [0, 0, 1, 2])
        np.testing.assert_array_equal(start, [3, 28, 14, 56])
        np.testing.assert_array_equal(event, [1, 2, 2, 1])
        with self.assertRaises(ValueError):
            local._windows(pair*0.)

    def test_support_moments_and_internal_pairs(self):
        p = torch.tensor([[[1., 0., 0.], [2., 0., 0.]]], dtype=torch.double)
        mass = torch.ones((1, 2, 1), dtype=p.dtype)
        impulse = torch.zeros((1, 12, 3), dtype=p.dtype)
        point = torch.zeros_like(impulse)
        # External unit impulse at x=1.2 and two half impulses at a shared
        # x=1.5 between bodies, whose action and reaction must cancel.
        impulse[:, 0, 2] = 1.
        point[:, 0, 0] = 1.2
        impulse[:, 8:10, 2] = .5
        point[:, 8:10, 0] = 1.5
        dv, dL = torch.zeros_like(p), torch.zeros_like(p)
        dv[:, 0, 2], dv[:, 1, 2] = 2., -1.
        dL[:, 0, 1], dL[:, 1, 1] = -.7, -.5
        d = dict(load=impulse[..., 2:], impulse=impulse, point=point, dv=dv, dL=dL)
        result = local._diagnostics(p, mass, d)
        self.assertEqual(int(result['pair_steps']), 1)
        self.assertEqual(int(result['multipoint_pair_steps']), 1)
        self.assertEqual(float(result['linear_Ns']), 0.)
        self.assertLess(float(result['angular_Nms']), 1.e-12)
        point[:, 0, 0] = 1.
        self.assertAlmostEqual(float(local._diagnostics(p, mass, d)['angular_Nms']), .2)

    def test_step_targets_do_not_feed_future_states(self):
        class Trace:
            def __init__(self):
                self.inputs = []

            def step(self, state, force, shape, net, single, diagnostics):
                p, r, v, momentum = state
                self.inputs.append(p.clone())
                j = torch.zeros((1, 4, 3), dtype=p.dtype)
                d = dict(load=j[..., :1], impulse=j, point=j, dv=v, dL=momentum)
                return (p+force, r, v, momentum), d

        p = torch.zeros((1, 1, 3), dtype=torch.double)
        r = torch.eye(3, dtype=p.dtype)[None, None]
        shape = (None, None, torch.ones((1, 1, 1), dtype=p.dtype))
        force = torch.zeros((1, 12, 1, 3), dtype=p.dtype)
        force[..., 0] = .001
        truth = np.zeros((1, 2, 1, 7))
        truth[..., 6] = 1.
        truth[:, 0, 0, 0] = .5
        engine = Trace()
        result = local._method(engine, (p, r, p, p), shape, force, truth, np.array([1]), 'multi', None)
        self.assertEqual(len(engine.inputs), 12)
        self.assertAlmostEqual(float(engine.inputs[-1][0, 0, 0]), .011)
        self.assertAlmostEqual(result['step_1']['xyz_mm'], 499.)
        self.assertAlmostEqual(result['step_12']['xyz_mm'], 12.)
        self.assertNotIn('2', result['impacts'])


if __name__ == '__main__':
    unittest.main()
