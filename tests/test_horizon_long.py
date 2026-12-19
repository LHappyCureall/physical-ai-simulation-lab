"""SO(3) convention, contact timing and leakage checks for V39–V40."""
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn.functional import normalize

from horizon_lab.long_blind import KEY
from horizon_lab.long_model import (AngularResidual, LOCAL, MAX_RAD, angles, conjugate, exponential,
                                    local, logarithm, preprocess, product, swept)
from horizon_lab.long_score import average_seeds, selection, world_metrics
from horizon_lab.long_train import PERIOD, SEEDS, STEPS, objective
from object_lab.protocol import SPLITS


def samples():
    g = torch.Generator().manual_seed(40042)
    a, b = torch.randn(2, 2, 14, 4, 7, generator=g).unbind()
    for t in (a, b):
        t[..., :3] *= .12
        t[..., 3:] = normalize(t[..., 3:], dim=-1)
    start = a[:, 0].clone()
    z = torch.randn(2, 4, 8, generator=g)
    u = torch.randn(2, 84, 4, 3, generator=g)
    return a, b, start, z, u


def network(edges=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(40512)
        net = AngularResidual(edges)
        torch.nn.init.xavier_uniform_(net.head.weight)
        return net


class ContactAwareAngles(unittest.TestCase):
    def test_product_and_local_coordinates(self):
        vectors = np.array([[0., 0., 0.], [.27, -.9, .2], [.5, .7, 1.3], [0., math.pi, 0.]])
        q = exponential(torch.tensor(vectors))
        np.testing.assert_allclose(q, Rotation.from_rotvec(vectors).as_quat(), atol=1.e-10)
        np.testing.assert_allclose(logarithm(-q), vectors, atol=1.e-10)
        reference = Rotation.from_rotvec(vectors).inv().apply(vectors[::-1].copy())
        np.testing.assert_allclose(local(q, torch.tensor(vectors[::-1].copy())), reference, atol=1.e-10)
        identity = product(q, conjugate(q))
        np.testing.assert_allclose(identity, [[0., 0., 0., 1.]]*4, atol=1.e-10)

    def test_edges_detect_midstep_passage_but_exclude_self(self):
        p = torch.tensor([[[[-.2, 0., 0.], [.2, .04, 0.], [.7, .3, 0.]]]])
        end = p.clone()
        end[0, 0, :2, 0] *= -1
        q = torch.zeros(1, 1, 3, 4)
        q[..., -1] = 1.
        self.assertFalse(swept(p, p, q).any())
        contacts = swept(p, end, q)
        torch.testing.assert_close(contacts[0, 0, :, 0], torch.tensor([1., 1., 0.]))
        self.assertGreater(float(contacts[0, 0, 0, 6]), .1)

    def test_label_free_prefix_and_chunking(self):
        a, b, s, z, u = samples()
        x, q = preprocess(a, b, s, z, u, 60)
        x0, q0 = preprocess(a[:, :6], b[:, :6], s, z, u[:, :36], 60)
        torch.testing.assert_close(x[:, :6], x0)
        torch.testing.assert_close(q[:, :6], q0)
        net = network()
        first, h = net(x0, q0)
        last, _ = net(x[:, 6:], q[:, 6:], h)
        whole = net(x, q)[0]
        torch.testing.assert_close(whole, torch.cat((first, last), 1))
        self.assertLess(float(angles(q, whole).detach().max()), MAX_RAD+.0001)

    def test_body_permutation_and_sign_invariance(self):
        a, b, s, z, u = samples()
        x, q = preprocess(a, b, s, z, u, 60)
        a[..., 3:] *= -1.
        b[:, ::2, :, 3:] *= -1.
        s[..., 3:] *= -1.
        order = [2, 1, 3, 0]
        xx, qq = preprocess(a[:, :, order], b[:, :, order], s[:, order], z[:, order], u[:, :, order], 60)
        idx = torch.tensor(order+[j+4 for j in order])
        torch.testing.assert_close(xx, x[idx])
        torch.testing.assert_close(qq, q[idx])

    def test_matched_edge_mask_and_finite_backpropagation(self):
        x, q = preprocess(*samples(), 60)
        paired, ablated = network(), network(False)
        blank = x.clone()
        blank[..., LOCAL:] = 0.
        torch.testing.assert_close(paired(blank, q)[0], ablated(x, q)[0])
        self.assertGreater(float((paired(x, q)[0]-ablated(x, q)[0]).abs().detach().max()), 1.e-6)
        zero = AngularResidual()
        prediction = zero(x, q)[0]
        torch.testing.assert_close(prediction, q)
        objective(prediction, q).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in zero.parameters()))

    def test_world_metrics_retain_complete_impact_windows(self):
        q = np.zeros((2, 120, 4, 7))
        q[..., -1] = 1.
        y = q.copy()
        y[1, 60:70, :, 3:] = Rotation.from_rotvec([0., 0., math.pi/2]).as_quat()
        metrics = world_metrics(q, y, {'2': [(1, 60)], '8': []})
        self.assertNotIn('impact_8_deg', metrics)
        np.testing.assert_allclose(metrics['impact_2_deg'], [90.])
        np.testing.assert_allclose(metrics['angle_deg'], [0., 7.5])
        np.testing.assert_allclose(metrics['final_six_deg'], [0., 15.])

    def test_paired_seed_aggregation_retains_world_count(self):
        values = {'equal': {'angle_deg': np.array([0., 0.])}}
        for i, run in enumerate(SEEDS):
            values[run+'_graph'] = {'angle_deg': np.array([5.+i, 6.-i])}
        np.testing.assert_allclose(average_seeds(values, 'graph')['angle_deg'], [6., 5.])

    def test_no_test_selection_or_seed_overlap(self):
        self.assertEqual(SPLITS[KEY], (8, 8, 84, 40408))
        self.assertEqual([k for k, s in SPLITS.items() if s[-1] == 40408], [KEY])
        row = dict(history=[dict(step=i, validation_deg=abs(480-i), loss=0.)
                            for i in range(PERIOD, STEPS+1, PERIOD)], selected=480)
        selection(row)
        with self.assertRaises(ValueError):
            selection(dict(row, selected=STEPS))
        with self.assertRaises(ValueError):
            selection(dict(row, history=row['history'][1:]))


if __name__ == '__main__':
    unittest.main()
