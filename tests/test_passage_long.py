"""Numerical and data-boundary tests for V45 and V46."""
import unittest
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_model import angles, exponential, logarithm
from object_lab.protocol import SPLITS
from passage_lab.long_blind import KEY
from passage_lab.long_camera import fit, study
from passage_lab.long_filter import filter_pose, verify
from passage_lab.long_motion import strata
from passage_lab.long_score import measure
from passage_lab.long_train import MODES, Router, SEEDS, STEPS, checkpoints, repeat_proxy


class PassageDynamics(unittest.TestCase):
    def test_contact_proxy_tracks_bodies_and_skips_incomplete_windows(self):
        state = np.zeros((2, 181, 3, 13))
        state[..., 0] = [0., .05, .3]
        pair = np.zeros((2, 180), bool)
        pair[0, [0, 6, 13, 179]] = True
        # At tick 13 switch nearest pair from (0,1) to (1,2).
        state[0, 14, :, 0] = [0., .25, .3]
        mask = repeat_proxy(pair, state)
        self.assertEqual(mask.shape, (6, 30))
        self.assertEqual(mask.sum().item(), 10)
        self.assertTrue(mask[1, 2:12].all())
        with self.assertRaises(ValueError):
            repeat_proxy(pair[:, :-1], state)

    def test_routing_stays_on_arc_and_obeys_prefix(self):
        g = torch.Generator().manual_seed(46210)
        x = torch.randn(3, 20, 44, generator=g)
        x[..., 9:12] = .7*torch.nn.functional.normalize(x[..., 9:12], dim=-1)
        x[..., -3:] = .45*x[..., 9:12]
        pose = torch.cat((torch.zeros_like(x[..., :3]), exponential(x[..., -3:])), dim=-1)
        gain = torch.rand(3, 20, 1, generator=g)
        net = Router()
        torch.nn.init.xavier_uniform_(net.head.weight)
        q = net(x, pose, gain)[0]
        delta = logarithm(q)
        torch.testing.assert_close(torch.linalg.cross(delta, x[..., 9:12]), torch.zeros_like(delta))
        self.assertTrue((delta.norm(dim=-1) <= .70001).all())
        torch.testing.assert_close(net(x, pose, 0.*gain)[0], pose[..., 3:])
        prefix, h = net(x[:, :8], pose[:, :8], gain[:, :8])
        torch.testing.assert_close(q[:, :8], prefix)
        torch.testing.assert_close(q[:, 8:], net(x[:, 8:], pose[:, 8:], gain[:, 8:], h)[0])
        angles(q, pose[..., 3:]).mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_filter_causality_sign_and_impulse_release(self):
        q = torch.tensor([[[0., 0., 0., 1.], [0., 0., 1., 0.], [0., 1., 0., 0.]]])
        gain = torch.ones_like(q[..., :1])
        x = torch.zeros(1, 3, 44)
        old = filter_pose(q, x, gain, .9)
        torch.testing.assert_close(old, filter_pose(-q, x, gain, .9))
        torch.testing.assert_close(old[:, :2], filter_pose(q[:, :2], x[:, :2], gain[:, :2], .9))
        x[0, 1, 6] = 2.
        released = filter_pose(q, x, gain, .9)
        self.assertLess(angles(released, q)[0, 1], angles(old, q)[0, 1])
        torch.testing.assert_close(filter_pose(q, x, gain, 0.), q)

    def test_hold_can_hide_accumulated_rotation_error(self):
        truth = np.zeros((1, 60, 1, 7))
        truth[..., 6] = 1.
        q = truth[..., 3:].copy()
        q[..., 2], q[..., 3] = 1., 0.
        metrics = measure(q, truth, np.ones(truth.shape[:-1], bool))
        self.assertAlmostEqual(metrics['angle_deg'][0], 180.)
        self.assertLess(metrics['increment_deg'][0], .02)
        with self.assertRaises(ValueError):
            measure(q, truth, np.zeros(truth.shape[:-1], bool))

    def test_rgbd_fit_rejects_held_out_cohorts(self):
        self.assertFalse(set(study.TEST).intersection(study.TRAIN))
        for key in study.TEST:
            with self.assertRaises(ValueError):
                fit([dict(key=key)], 1.)

    def test_camera_weight_uses_only_eligible_training_targets(self):
        row = dict(key=study.TRAIN[0], x=np.zeros((8, 2, 16)), enabled=np.ones((8, 2), bool),
                   slow=np.ones((8, 20, 5)), fast=np.zeros((8, 20, 5)),
                   repeated=np.ones((8, 20, 5), bool))
        row['enabled'][0, 1] = False
        self.assertEqual(fit([row], 0.), study.fit([row]))
        model = fit([row], 1.)
        self.assertAlmostEqual(model['intercept'], np.arcsinh(2.))
        row['slow'][0, 10:] = 2000.
        self.assertEqual(fit([row], 1.), model)

    def test_motion_bins_use_impacted_endpoints_and_ignore_quaternion_sign(self):
        q = torch.tensor([[[[0., 0., 0., 1.]], [[0., 0., 0., -1.]],
                           [[0., 0., 1., 0.]], [[0., 0., 0., 1.]]]])
        mask = np.array([[[False], [True], [True], [False]]])
        result = strata(q, mask)
        np.testing.assert_array_equal(result['slow'].ravel(), [True, False, False])
        np.testing.assert_array_equal(result['rapid'].ravel(), [False, True, False])

    def test_primary_seed_and_checkpoint_protocol(self):
        self.assertEqual(SPLITS[KEY], (8, 8, 84, 46408))
        self.assertEqual([k for k, v in SPLITS.items() if v[3] == 46408], [KEY])
        self.assertEqual(STEPS*len(SEEDS)*len(MODES), 17280)
        root = Path(__file__).resolve().parents[1]/'reference/passage/long'
        self.assertEqual(len(checkpoints(root)), 6)
        self.assertTrue(0. <= verify(root) < 1.)


if __name__ == '__main__':
    unittest.main()
