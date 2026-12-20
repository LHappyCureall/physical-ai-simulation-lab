"""Finite-budget value, policy and replay checks without Isaac Sim."""
from copy import deepcopy
import unittest

import numpy as np

from budget_lab import learn, train


def example():
    state = np.zeros((3, 7))
    state[:, 6] = 1.
    state[1, 1], state[2, 1] = .05, -.05
    goal = np.array([.068, .01])
    pool = []
    for i, dx in enumerate((.05, .024, .014)):
        end = state.copy()
        end[0, 0] += dx
        pool.append(dict(body=int(i == 2), commands=[[-.01, 0., dx, .0, .45]], path=[end.tolist()],
                         peak_mm=10., raw_peaks_mm=[[8.]]*5, feasible=True,
                         q=.64, risk=.2, predicted_hit_mass=.32, cost_m=.01*i))
    return state, goal, pool


class BudgetLearning(unittest.TestCase):
    def test_checkpoint_and_pool_invariance(self):
        net = learn.load(train.DEST/'seed')
        state, goal, pool = example()
        y = learn.infer(net, state, state, goal, 2, pool)
        self.assertEqual(y.shape, (3, 2))
        self.assertEqual(learn.infer(net, state, state, goal, 2, []).shape, (0, 2))
        np.testing.assert_allclose(learn.infer(net, state, state, goal, 2, pool[::-1]), y[::-1])
        self.assertFalse(np.allclose(learn.infer(net, state, state, goal, 1, pool), y))
        alternate = deepcopy(pool)
        for row in alternate:
            row.update(success=False, measured_peak=1., selected=True, value=100., logit=2., cost_m=-3.)
        np.testing.assert_allclose(learn.infer(net, state, state, goal, 2, alternate), y)
        self.assertFalse(net['w'].flags.writeable)

    def test_discount_and_all_tick_breach(self):
        state = np.zeros((5, 3, 13))
        ticks = np.array([0, 2, 4])
        goal = np.array([.06, 0.])
        state[2, 0, 0] = .03
        state[4, 0, 0] = .06
        reward, won, breach = train.returns(state, ticks, goal)
        self.assertTrue(won)
        self.assertFalse(breach)
        self.assertAlmostEqual(reward[1], 1.+.09-.035)
        self.assertAlmostEqual(reward[0], .09-.035+train.GAMMA*reward[1])
        state[1, 1, 0] = .021
        unsafe, won, breach = train.returns(state, ticks, goal)
        self.assertFalse(won)
        self.assertTrue(breach)
        self.assertAlmostEqual(unsafe[1], -.30-.55+.09-.035)
        with self.assertRaises(ValueError):
            train.returns(state, ticks[:-1], goal)

    def test_behavior_greedy_mass_and_duplicate_prefix(self):
        _, _, pool = example()
        pool[1]['commands'] = pool[0]['commands']
        pool[1]['cost_m'] = 0.
        mix = np.array([.675, .325, 0.])
        np.testing.assert_allclose(train.behavior(pool, 1, [0, 1, 2], mix), mix)
        with self.assertRaises(ValueError):
            train.behavior(pool, 2, [0, 1, 2], mix)
        with self.assertRaises(AssertionError):
            train.behavior(pool, 1, [0, 1, 2], np.array([.5, .5, 0.]))

    def test_old_and_new_distribution_and_preference_gradient(self):
        state, goal, pool = example()
        x = learn.features(state, state, goal, 2, pool)
        a = train.Decision(x, 0, .9, np.empty(0), 'a', 3)
        b = train.Decision(x, 1, -.9, np.empty(0), 'b', 3)
        c = train.Decision(x, 0, .7, np.array([1., 0., 0.]), 'c', 3)
        net = train.initialize()
        initial = train.gradient(net, net, [a, b, c], [])
        extra = train.gradient(net, net, [a, b, c], [(a, b)])
        for k in initial:
            self.assertTrue(np.isfinite(extra[k]).all())
        hidden = learn.forward(net, x)[0]
        expected = hidden[0]-hidden[1]
        policy_delta = extra['v'][:, 1]-initial['v'][:, 1]
        self.assertLess(float(policy_delta@expected), 0.)
        np.testing.assert_allclose(initial['v'][:, 0], extra['v'][:, 0])
        same = train.gradient(net, net, [a, b, c], [(b, a)])
        for k in extra:
            np.testing.assert_allclose(extra[k], same[k])
        # A deterministic logged distribution offers no alternative policy gradient.
        single = train.gradient(net, net, [c], [])
        np.testing.assert_allclose(single['v'][:, 1], .002*net['v'][:, 1])

    def test_held_out_layout_and_later_protocol_cannot_enter_adaptation(self):
        with self.assertRaises(ValueError):
            train.paired_data([['low', 49]], {}, [])
        for stage in ('seed', 'qualify', 'paired', 'ablate'):
            with self.assertRaises(ValueError):
                train.exploration(stage, {})
        report = train.read(train.DEST/'seed/training.json')
        self.assertEqual(report['replay'], 782)
        self.assertEqual(report['deployed']['rows'], 154)
        self.assertEqual(train.digest(train.DEST/'seed/weights.npz'), report['hashes']['weights'])

    def test_deployed_weights_and_forbidden_trajectories(self):
        previous = train.read(train.DEST/'seed/training.json')
        for stage in ('round1', 'round2'):
            record = train.read(train.DEST/stage/'training.json')
            self.assertEqual(record['details']['warm_start'], previous['hashes']['weights'])
            self.assertNotIn(['low', 49], record['details']['branches'])
            self.assertEqual(record['preferences'], 11)
            self.assertTrue(all(k.split('/')[1] in ('branches', 'round1', 'round2')
                                for k in record['inputs'] if k.startswith('budget/')))
            self.assertTrue(set(previous['inputs']) <= set(record['inputs']))
            rollback = [m for m, slack in [('rmse', .015), ('policy_nll', .040)]
                        if record['candidate'][m] > record['before'][m]+slack]
            self.assertEqual(record['rollback'], rollback)
            expected = previous['hashes']['weights'] if rollback else record['hashes']['candidate']
            self.assertEqual(train.digest(train.DEST/stage/'weights.npz'), expected)
            previous = record


if __name__ == '__main__':
    unittest.main()
