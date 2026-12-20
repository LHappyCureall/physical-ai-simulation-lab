"""V41 failure replay, gated orientation correction and causal V42 camera selection."""
import unittest

import numpy as np
import torch
from torch.nn.functional import normalize

from object_lab.protocol import SPLITS
from refine_lab.long_blind import KEY
from refine_lab.long_schedule import assign, counts, metric, urgency
from refine_lab.long_score import pooled, repeated_bodies
from refine_lab.long_train import (Correction, SEEDS, STEPS, errors, observations,
                                   priority, repeated_windows)
from sequence_lab.long_model import Fusion


def sample():
    g = torch.Generator().manual_seed(42418)
    a, b = torch.randn(2, 2, 12, 4, 7, generator=g).unbind()
    for v in (a, b):
        v[..., :3] *= .1
        v[..., 3:] = normalize(v[..., 3:], dim=-1)
    z = torch.randn(2, 4, 8, generator=g)
    forces = torch.randn(2, 72, 4, 3, generator=g)
    return a, b, a[:, 0].clone(), z, forces


def models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4215)
        frozen, correction = Fusion(), Correction()
        for net in (frozen, correction):
            torch.nn.init.xavier_uniform_(net.head.weight)
    return frozen, correction


class FailureReplay(unittest.TestCase):
    def test_repeated_scene_events_require_silence_and_complete_windows(self):
        pair = np.zeros((2, 240), bool)
        pair[0, [0, 6, 13, 239]] = True
        pair[1, 10] = True
        mask = repeated_windows(pair)
        self.assertEqual(mask.shape, (8, 40))
        self.assertEqual(int(mask.sum()), 40)
        self.assertTrue(mask[:4, 2:12].all())

    def test_body_events_require_the_same_body_to_be_struck_again(self):
        pair = np.zeros((1, 480, 3, 3))
        pair[0, [4, 16], 0, 1] = .01
        pair[0, [37, 62, 478], 1, 2] = .01
        pair += pair.swapaxes(-1, -2).copy()
        mask = repeated_bodies(pair)
        self.assertFalse(mask[..., 0].any())
        self.assertTrue(mask[0, 3:15, 1].all())
        np.testing.assert_equal(mask.sum((0, 1)), [0, 12, 10])

    def test_ranking_ignores_large_misses_outside_the_event_window(self):
        pose = torch.zeros(5, 24, 7)
        pose[..., -1] = 1.
        truth = torch.zeros(5, 24, 4)
        phi = torch.arange(5)[:, None]*.3
        truth[..., 2], truth[..., 3] = phi.sin(), phi.cos()
        inside = torch.ones(5, 24, dtype=torch.bool)
        inside[4] = False
        ids, info = priority(pose, truth, inside)
        self.assertEqual(ids.tolist(), [3])
        self.assertEqual(info['eligible'], 4)
        with self.assertRaises(ValueError):
            priority(pose, truth, torch.zeros_like(inside))

    def test_blind_seed_is_new_and_replays_match(self):
        self.assertEqual(SPLITS[KEY], (8, 8, 84, 42408))
        self.assertEqual([k for k, v in SPLITS.items() if v[3] == 42408], [KEY])
        self.assertEqual(STEPS, 3600)
        data = {'memory': {'angle_deg': np.zeros(2)}}
        for i, seed in enumerate(SEEDS):
            data[f'hard_{seed}'] = {'angle_deg': np.array([i, 4-i])}
        np.testing.assert_allclose(pooled(data, SEEDS, 'hard')['angle_deg'], [1., 3.])

    def test_rotation_gate_and_backpropagation(self):
        a, b, s, z, force = sample()
        base, model = models()
        x, pose, gain = observations(a, a.clone(), s, z, force, 60, base)
        self.assertTrue(float(gain.max()) < 1.e-6)
        torch.testing.assert_close(model(x, pose, gain)[0], pose[..., 3:])
        x, pose, gain = observations(a, b, s, z, force, 60, base)
        pred = model(x, pose, gain)[0]
        self.assertTrue(float(gain[:, 0].max()) <= .091)
        torch.testing.assert_close(pred.norm(dim=-1), torch.ones_like(gain[..., 0]))
        absolute, step = errors(pred, pose[..., 3:])
        self.assertTrue(torch.all(absolute.detach() <= .6*gain.squeeze(-1)+.001))
        (absolute.mean()+.5*step.mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in base.parameters()))

    def test_camera_reset_needs_no_future_input(self):
        a, b, s, z, force = sample()
        base, model = models()
        full = observations(a, b, s, z, force, 60, base)
        short = observations(a[:, :7], b[:, :7], s, z, force[:, :42], 60, base)
        for v, w in zip(full, short):
            torch.testing.assert_close(v[:, :7], w)
        pred, state = model(*short)
        tail = model(*(v[:, 7:] for v in full), state)[0]
        torch.testing.assert_close(model(*full)[0], torch.cat((pred, tail), 1))

    def test_flipped_quaternion_labels_are_equivalent(self):
        a, b, s, z, force = sample()
        base, model = models()
        reference = observations(a, b, s, z, force, 60, base)
        b[:, ::2, :, 3:] *= -1.
        a[:, 1::2, :, 3:] *= -1.
        changed = observations(a, b, s, z, force, 60, base)
        torch.testing.assert_close(changed[0], reference[0])
        torch.testing.assert_close(changed[2], reference[2])
        absolute, relative = errors(model(*changed)[0], model(*reference)[0])
        self.assertLess(float(absolute.detach().max()), .001)
        self.assertLess(float(relative.detach().max()), .001)


class Schedule(unittest.TestCase):
    def test_no_switch_at_a_missed_observation(self):
        valid = np.ones((8, 3), bool)
        valid[[0, 7], 1] = False
        rank = np.zeros((2, 8, 3))
        rank[:, :, 1] = np.arange(8)
        chosen = assign(rank, valid)
        self.assertTrue(chosen[:, 0, 1].all())
        self.assertFalse(chosen[:, 7, 1].any())
        self.assertTrue((chosen.sum(1) == 4).all())
        next_rank = rank.copy()
        next_rank[:, :, 2] = np.arange(8)
        np.testing.assert_equal(assign(next_rank, valid)[:, :, :2], chosen[:, :, :2])
        updates = np.zeros((8, 14, 5, 13))
        updates[[0, 7], 4] = np.nan
        result = counts(chosen[0], updates)
        self.assertEqual(result['scheduled'], 64)
        self.assertEqual(result['accepted'], 62)

    def test_priority_preview_only_uses_the_current_second(self):
        x = np.zeros((8, 20, 5, 7))
        x[..., -1] = 1.
        y = x.copy()
        y[7, 16:, 2, 3:] = [0., 0., 1., 0.]
        result = urgency({'v31_1': x, 'full_1': y})
        self.assertFalse(result[:, 0].any())
        self.assertGreater(result[7, 1], 0.)

    def test_metrics_weight_worlds_equally(self):
        rank = np.zeros((2, 8, 1))
        rank[1, :, 0] = np.arange(8)
        chosen = assign(rank, np.ones((8, 1), bool))
        x = np.zeros((8, 10, 5))
        x[:4] = 4.
        mask = np.ones_like(x, dtype=bool)
        mask[:4, 2:] = False
        result = metric(x, np.zeros_like(x), chosen, mask)
        self.assertEqual(result['one_hz'], 2.)
        self.assertEqual(result['adaptive'], 0.)
        self.assertEqual(result['randomized_mean'], 2.)


if __name__ == '__main__':
    unittest.main()
