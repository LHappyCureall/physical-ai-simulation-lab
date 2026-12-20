"""V50 free-body event proxy, causal readout and independent scoring boundaries."""
from pathlib import Path
import unittest

import numpy as np
import torch

from continual_lab.long_blind import CONFIRM, KEY
from continual_lab.long_confirm import locked
from continual_lab.long_diagnostic import command_key, onsets, starts
from continual_lab.long_events import average_precision, labels, measure
from continual_lab.long_onset import N_COMMAND, N_PHYSICAL, features, mask
from continual_lab.long_score import HISTORY, verify_splits
from continual_lab.long_train import (FEATURES, MODES, SEEDS, STEPS, EventRotation,
                                       checkpoints, encode, weak_contacts)
from object_lab.protocol import SPLITS
from passage_lab.long_train import Router


def model_inputs(t=24):
    rng = torch.Generator().manual_seed(50008)
    x = torch.randn(6, t, 56, generator=rng)
    base = torch.randn(6, t, 7, generator=rng)
    base[..., 3:] = torch.nn.functional.normalize(base[..., 3:], dim=-1)
    gain = torch.rand(6, t, 1, generator=rng)
    return x, base, gain


class ContinuousRotation(unittest.TestCase):
    def test_proxy_assigns_only_closest_pair_and_preserves_scene_labels(self):
        scene = np.zeros((2, 24), bool)
        scene[0, [0, 1, 6]] = True
        state = np.zeros((2, 25, 3, 13))
        state[..., 0] = [0., .1, .5]
        state[0, 7, :, 0] = [0., .4, .5]
        events = weak_contacts(scene, state)
        self.assertEqual(events.shape, (6, 4))
        np.testing.assert_array_equal(events[:3, :2], [[1, 0], [1, 1], [0, 1]])
        self.assertFalse(events[3:].any())
        with self.assertRaises(ValueError):
            weak_contacts(scene[:, :-1], state)

    def test_score_counts_all_participants_and_exact_tick_boundaries(self):
        pair = np.zeros((1, 24, 4, 4))
        pair[0, 11, 0, 1] = .002
        pair[0, 11, 2, 3] = .002
        pair[0, 12, 0, 2] = .001
        pair[0, 13, 1, 2] = .0011
        with self.assertRaises(ValueError):
            labels(pair)
        pair += pair.swapaxes(-2, -1).copy()
        np.testing.assert_array_equal(labels(pair), [[[1, 1, 1, 1], [0, 1, 1, 0]]])

    def test_onset_needs_twelve_quiet_ticks(self):
        pair = np.zeros((1, 60, 3, 3))
        pair[0, [0, 12, 25], 0, 1] = .005
        pair[0, [37, 38], 1, 2] = .005
        pair += pair.swapaxes(-2, -1).copy()
        expected = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]])
        np.testing.assert_array_equal(onsets(pair)[0], expected)
        hit = np.zeros((1, 18, 1), bool)
        hit[0, [0, 6, 13]] = True
        np.testing.assert_array_equal(starts(hit, 6).ravel(), [1, 0, 1])
        with self.assertRaises(ValueError):
            starts(hit[:, :-1], 6)

    def test_command_control_has_no_access_to_future_pulses(self):
        for hz in (60, 120):
            command = np.zeros((1, 2*hz, 2, 3))
            command[0, hz//2, 0, 2] = -1.
            key = command_key(command, hz)
            np.testing.assert_array_equal(key[0, :, 0]-key[0, :, 1], [0]*5+[19]*9+[0]*6)
            np.testing.assert_array_equal(key[:, :10], command_key(command[:, :hz], hz))
            with self.assertRaises(ValueError):
                command_key(command[:, :-1], hz)

    def test_onset_inputs_are_causal_and_equivariant(self):
        rng = np.random.default_rng(50131)
        state = rng.normal(size=(2, 3, 13))
        z = rng.normal(size=(2, 3, 8))
        command = np.zeros((2, 144, 3, 3))
        command[:, 18:24, 2] = [1., .1, 2.]
        heads = {key: rng.normal(size=(2, 12, 3, 7)) for key in ('v31', 'full')}
        x, category = features(state, command, z, heads, 120)
        self.assertEqual(x.shape, (2, 12, 3, N_PHYSICAL))
        prefix, _ = features(state, command[:, :72], z, {k: v[:, :6] for k, v in heads.items()}, 120)
        torch.testing.assert_close(x[:, :6], prefix)
        index = [2, 0, 1]
        permuted, prior = features(state[:, index], command[:, :, index], z[:, index],
                                   {k: v[:, :, index] for k, v in heads.items()}, 120)
        torch.testing.assert_close(x[:, :, index], permuted)
        np.testing.assert_array_equal(category[:, :, index], prior)
        commands = mask(x, 'commands')
        self.assertFalse(commands[..., N_COMMAND:].any())
        torch.testing.assert_close(commands[..., :N_COMMAND], x[..., :N_COMMAND])
        torch.testing.assert_close(mask(x, 'physics'), x)

    def test_tied_probabilities_do_not_depend_on_object_order(self):
        y = np.array([1, 0, 1, 0, 1, 0], bool)
        p = np.array([.8, .8, .7, .5, .5, .1])
        self.assertAlmostEqual(average_precision(y, p), average_precision(y[::-1], p[::-1]))
        self.assertEqual(average_precision(y, np.ones_like(p)), .5)
        self.assertEqual(average_precision(y, y.astype(float)), 1.)
        with self.assertRaises(ValueError):
            measure(y[None], np.full((1, 6), -1.))

    def test_one_second_anchor_is_causal_and_sign_invariant(self):
        x, base, gain = model_inputs()
        prior = Router()
        features, anchor = encode(x, base, gain, prior, .98)
        self.assertEqual(features.shape, (6, 24, FEATURES))
        torch.testing.assert_close(anchor[:, 10:], anchor[:, 9:10].expand(-1, 14, -1))
        for n in (2, 8, 14):
            short, first = encode(x[:, :n], base[:, :n], gain[:, :n], prior, .98)
            torch.testing.assert_close(short, features[:, :n])
            torch.testing.assert_close(first, anchor[:, :n])
        base[:, 1::2, 3:] *= -1
        flipped, new = encode(x, base, gain, prior, .98)
        torch.testing.assert_close(features, flipped)
        torch.testing.assert_close(anchor, new)

    def test_recurrence_and_both_gradient_paths(self):
        x, base, gain = model_inputs()
        features, anchor = encode(x, base, gain, Router(), .98)
        net = EventRotation()
        torch.nn.init.xavier_uniform_(net.rotation.weight)
        q, logits, _ = net(features, anchor)
        first, p, state = net(features[:, :12], anchor[:, :12])
        last, r, _ = net(features[:, 12:], anchor[:, 12:], state)
        torch.testing.assert_close(q, torch.cat((first, last), 1))
        torch.testing.assert_close(logits, torch.cat((p, r), 1))
        torch.testing.assert_close(q.norm(dim=-1), torch.ones_like(logits))
        derivative = torch.autograd.grad(q[..., 0].mean(), net.contact.weight, retain_graph=True)[0]
        self.assertGreater(float(derivative.norm()), 0.)
        (q[..., 0].mean()+logits.square().mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_protocol_and_frozen_weights(self):
        verify_splits()
        self.assertEqual(SPLITS[KEY], (8, 8, 84, 50408))
        self.assertEqual(SPLITS[CONFIRM], (8, 8, 84, 50508))
        model, report = locked()
        self.assertEqual(len(report['models']), 6)
        self.assertEqual(len(model), 36)
        self.assertEqual(report['steps_per_fit'], 1080)
        self.assertNotIn(KEY, HISTORY)
        self.assertEqual(sum(SPLITS[k][0] for k in HISTORY), 72)
        self.assertEqual(STEPS*len(SEEDS)*len(MODES), 6480)
        root = Path(__file__).resolve().parents[1]/'reference/continual/long'
        self.assertEqual(len(checkpoints(root)), 6)


if __name__ == '__main__':
    unittest.main()
