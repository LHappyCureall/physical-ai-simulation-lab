"""Backward dynamics costs, branch interventions and frozen reference equivalence."""
import unittest

import numpy as np

from passage_lab import planner as prior
from reach_lab import contact
from return_lab import backward, planner, robot


class Backward(unittest.TestCase):
    def setUp(self):
        self.s, self.g, _ = robot.protocol('paired')[2]('dev')[0]
        self.layout = robot.arm_layout('dev')

    def test_inverse_turn_budget(self):
        costs = np.full((4, len(backward.YAW)), .1)
        costs[0, 0] = 0.
        low = backward.retreat(costs, 0.)
        high = backward.retreat(costs, 1.)
        self.assertTrue((low <= costs).all())
        self.assertTrue((high >= low).all())
        self.assertLess(low[0, -1], .01)
        self.assertEqual(low[0, 5], .1)
        self.assertLess(backward.retreat(low, 0.)[0, 5], .01)
        self.assertLess(low[0, 4], high[0, 4])

    def test_no_goal_slot_outside_disk(self):
        f = backward.Field(self.s, self.s, self.g, self.layout, 2, .4)
        self.assertTrue(np.all(np.linalg.norm(f.slots-self.g, axis=1) <= .01))
        p = np.repeat(self.s[None], 2, axis=0)
        p[1, 0, :2] = self.g
        a = f(p)
        self.assertGreater(a[0], 0.)
        self.assertEqual(a[1], 0.)
        p[:, :, 3:] *= -1
        np.testing.assert_allclose(a, f(p), rtol=0., atol=1.e-12)
        geom = contact.frame(self.s, self.layout)
        guides = f.guides(self.s, geom)
        self.assertGreater(len(guides), 0)
        self.assertTrue(contact.screen(geom, guides).all())

    def test_backward_travel_front_expands(self):
        cost = [backward.Field(self.s, self.s, self.g, self.layout, k, .8)(self.s[None])[0]
                for k in range(4)]
        self.assertTrue((np.diff(cost) <= 0.).all())
        self.assertLess(cost[-1], cost[0])

    def test_adaptation_uses_estimate_and_respects_switch(self):
        geom = contact.frame(self.s, self.layout)
        def make(mode, mu):
            return planner.Strategy(self.s, self.s, self.g, self.layout, 3, mode, mu)
        self.assertEqual(make('full', .2).adapt, 0.)
        self.assertEqual(make('full', .54).adapt, 1.)
        self.assertIsNone(make('noback', .42).field)
        self.assertFalse(make('nobranch', .42).settings()['branch_enabled'])
        self.assertEqual(make('noadapt', .54).adapt, 0.)
        s = self.s.copy()
        s[0, 0] += .085
        batches = [planner.finish(s, self.g, contact.frame(s, self.layout), a, compact=True)
                   for a in (0., 1.)]
        self.assertTrue(all(len(b) for b in batches))
        self.assertGreater(np.linalg.norm(batches[1][0, :2]-batches[1][0, 2:4]),
                           np.linalg.norm(batches[0][0, :2]-batches[0][0, 2:4]))

    def test_v46_alias_is_unmodified(self):
        models = planner.load_models()
        planner.warmup(models, self.layout, gpu=False)
        self.addCleanup(models[2]['engine'].close)
        def first(fn, name):
            probe = fn(self.s, self.g, 5, models, self.layout, name, [])
            p = np.array(probe['predicted'][0])
            history = [(self.s, np.array(probe['commands'][0]), p, .18)]
            return fn(p, self.g, 4, models, self.layout, name, history)
        self.assertEqual(first(planner.plan, 'v46'), first(prior.plan, 'full'))
        for mode in ('noback', 'noadapt', 'nobranch', 'full'):
            h = first(planner.plan, mode)['horizon']
            self.assertEqual(h['branch_enabled'], mode != 'nobranch')
            self.assertEqual(h['back_enabled'], mode != 'noback')
            if mode == 'noadapt':
                self.assertEqual(h['adapt'], 0.)
            if mode == 'noback':
                self.assertTrue(all(f['backward_mm'] == 0. for f in h['finalists']))
            if h['selected'] is not None:
                self.assertLessEqual(h['peak_mm'], 20.)
