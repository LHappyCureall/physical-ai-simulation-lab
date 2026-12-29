"""V130. Check both trust regions, normalization and analytic policy gradients."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from descent_lab import learn as prior
from focus_lab import learn, learn_data, learn_train
from guard_lab import early, early_data, early_train


def draw(x, i, arm):
    return early_data.Example(('guard', 'low', i), 4, arm, 2, x,
                              np.array([.0, .02, 1. if arm == 'swap' else -.2]))


class TestFocusPolicy(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(130)
        self.net = early_train.fresh()
        x = self.rng.normal(size=(9, len(early.FIELDS)))*.1
        self.pairs = [(draw(x[2*i], i, 'stay'), draw(x[2*i+1], i, 'swap')) for i in range(4)]
        self.decisions = [learn_data.Decision(('descent', 'low', i), 2, rows, i, float(i)-.2)
                          for i, rows in enumerate((x[:2], x[2:5], x[5:]))]

    def check_derivative(self, loss):
        actor = self.rng.normal(size=len(early.FIELDS))*.1
        _, grad = loss(actor)
        step = 1.e-6
        estimate = [(loss(actor+d)[0] - loss(actor-d)[0])/(2.*step)
                    for d in np.eye(len(actor))*step]
        np.testing.assert_allclose(grad, estimate, rtol=1.e-5, atol=1.e-8)
        self.assertGreater(float(np.linalg.norm(grad)), .01)

    def test_replay_gradient(self):
        replay = learn_train.Replay(self.net, self.net, self.net, self.pairs)
        self.check_derivative(replay.loss)
        self.assertAlmostEqual(-replay.loss(self.net['actor'])[0], replay.initial())
        self.pairs[0][0].arm = 'swap'
        with self.assertRaises(ValueError):
            learn_train.Replay(self.net, self.net, self.net, self.pairs)

    def test_advantage_gradient_with_variable_choices(self):
        batch = learn_train.Arrivals(self.net, self.net, self.net, self.decisions)
        np.testing.assert_allclose(np.add.reduceat(batch.prior, batch.starts), 1.)
        self.check_derivative(lambda a: batch.loss(a, np.array([1, 2])))

    def test_protect_historical_holdout(self):
        self.decisions[0].layout = ('descent', 'east', 26)
        with self.assertRaises(ValueError):
            learn_train.Arrivals(self.net, self.net, self.net, self.decisions)
        self.pairs[0][0].layout = ('guard', 'low', 26)
        with self.assertRaises(ValueError):
            learn_train.optimize(self.net, list(self.pairs[0]), self.pairs, self.decisions)

    def test_nested_trust_regions(self):
        old = self.rng.uniform(-16., 16., 1000)
        parent = self.rng.uniform(-16., 16., 1000)
        next_value = self.rng.uniform(-16., 16., 1000)
        a, b = learn.correction(old, parent, next_value)
        self.assertLessEqual(abs(a).max(), prior.LIMIT_MM)
        self.assertLessEqual(abs(b).max(), prior.LIMIT_MM)
        self.assertLessEqual(abs(b-a).max(), learn.LIMIT_MM)
        self.assertGreater(np.sum(abs(b-a) >= learn.LIMIT_MM-1.e-10), 100)

    def test_nolearn_preserves_the_parent_and_changes_no_solver_flags(self):
        x = self.rng.normal(size=(8, len(early.FIELDS)))
        net = learn.load()
        expected = early.cost(early.forward(net['parent'], x))
        old = early.cost(early.forward(early.load()['full'], x))
        options = [dict(cost_m=.02, feasible=bool(i%2), early124=dict(fee_m=fee))
                   for i, fee in enumerate(old)]
        for mode in ('full', 'nolearn'):
            items = deepcopy(options)
            with patch.object(early, 'features', return_value=x):
                learn.price(items, net, None, None, None, 4, None, mode)
            for i, f in enumerate(items):
                parent_fee = np.clip(expected[i]-old[i], -.004, .004)
                delta = f['learn130']['update_m']
                self.assertEqual(f['feasible'], options[i]['feasible'])
                self.assertAlmostEqual(f['learn130']['parent_fee_m'], parent_fee)
                self.assertAlmostEqual(f['cost_m'], .02+parent_fee+delta)
                if mode == 'nolearn':
                    self.assertEqual(delta, 0.)
        for remaining in (5, 2, 1):
            items = deepcopy(options)
            learn.price(items, net, None, None, None, remaining, None, 'full')
            self.assertEqual(items, options)
