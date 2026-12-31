from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from choice_lab import returns as model, returns_fit as fit


def commands(i=0):
    x = np.zeros((2, 65))
    x[:, 0] = 3.
    x[:, 1] = .35+.002*i
    x[:, 3] = .2
    x[:, 26] = .04
    x[:, 29] = [.045, .08]
    x[:, 33] = .08
    x[:, 55] = 4.
    return x


def pairs():
    rows = []
    for s in ('near', 'far'):
        for i in range(10):
            for repeat in range(1+int(i < 4)):
                x = commands(i)
                arms = [dict(body=0, x=a.tolist(), value=j*(.65-.20*repeat),
                             success=bool(j), breach=False) for j, a in enumerate(x)]
                rows.append(dict(split=s, index=i+10*repeat, source=i, repeat=repeat, push=3,
                                 holdout=i%4 == 3, prefix=f'{s}/{i}', eligible=True, arms=arms))
    return rows


def policy():
    net = dict(actor=np.zeros((model.MEMBERS, model.DIM)), scale=np.array(1.),
               contexts=np.tile(model.context(commands()[0]), (8, 1)),
               repeat_sd=np.full(8, .02))
    net['actor'][:, 0] = np.linspace(-.05, .4, model.MEMBERS)
    return net


def prior():
    return [dict(target=True, gain=0., dual=.6, prob=.1) for _ in range(2)]


class PolicyLearning(unittest.TestCase):
    def test_exact_regularized_gradient(self):
        rng = np.random.default_rng(8321)
        x = rng.normal(size=(4, 19, model.DIM))
        rewards = rng.normal(size=(4, 19))
        w = .07*rng.normal(size=(4, model.DIM))
        v = rng.normal(size=w.shape)
        step = 1.e-6
        d = (fit.objective(w+step*v, x, rewards)[0]-fit.objective(w-step*v, x, rewards)[0])/(2*step)
        _, grad = fit.objective(w, x, rewards)
        np.testing.assert_allclose(d, np.sum(grad*v, axis=1), atol=1.e-7, rtol=1.e-7)
        result, mean = fit.solve(x, rewards)
        values, _ = fit.objective(result, x, rewards)
        self.assertGreater(mean, 0.)
        self.assertTrue((values > 0.).all())

    def test_rehearsal_and_holdout_independence(self):
        records = pairs()
        first, report = fit.fit(records)
        self.assertTrue(report['retention_ok'])
        self.assertEqual(len(report['stages']), 3)
        previous = set()
        for row in report['stages']:
            current = set(row['memory'])
            self.assertLess(previous, current)
            self.assertFalse(current & {f"{r['split']}/{r['source']:03d}" for r in records
                                        if r['holdout'] or r['source']%8 == 6})
            previous = current
        for r in records:
            if r['holdout']:
                for a in r['arms']:
                    a.update(value=-a['value'], success=not a['success'])
        second, altered = fit.fit(records[::-1])
        for k in first:
            np.testing.assert_array_equal(first[k], second[k])
        self.assertEqual(report['stages'], altered['stages'])
        self.assertNotEqual(report['partitions']['holdout'], altered['partitions']['holdout'])

    def test_repeats_remain_one_bootstrap_unit(self):
        rows = pairs()
        groups = fit.groups(rows)
        self.assertEqual(len(groups), 20)
        memory = [g for g in groups if g['stage'] == 'train']
        w, _ = fit.train(memory, 77)
        self.assertEqual(len(w['contexts']), len(memory))
        self.assertEqual((w['repeat_sd'] >= 0).sum(), 6)
        np.testing.assert_allclose(w['repeat_sd'][w['repeat_sd'] >= 0], .20/np.sqrt(2.))
        with self.assertRaises(ValueError):
            fit.train(groups, 77)

    def test_bad_prefix_horizon_and_nonfinite_rejected(self):
        for error in ('prefix', 'holdout', 'push', 'return', 'features', 'duplicate'):
            rows = pairs()
            r = rows[1]
            if error == 'prefix':
                r['prefix'] = 'new'
            if error == 'holdout':
                r['holdout'] = True
            if error == 'push':
                r['push'] = 2
            if error == 'return':
                r['arms'][0]['value'] = np.nan
            if error == 'features':
                r['arms'][0]['x'][2] += .1
            if error == 'duplicate':
                rows.append(r)
            with self.subTest(error=error), self.assertRaises(ValueError):
                fit.groups(rows)

    def test_ineligible_removed_after_partition(self):
        rows = pairs()
        for r in rows:
            if r['source'] == 1:
                r['eligible'] = False
                r['arms'] = []
        data = fit.groups(rows)
        self.assertEqual(len(data), 18)
        self.assertEqual(sum(g['stage'] == 'calibration' for g in data), 2)
        self.assertEqual(sum(g['stage'] == 'holdout' for g in data), 4)

    def test_forgetting_and_breach_are_independent_vetoes(self):
        groups = fit.groups(pairs())
        previous = fit.evaluate(policy(), groups)
        self.assertTrue(fit.retention(previous, previous)['accepted'])
        for change in (dict(selected=False), dict(breach=True), dict(actual=-.5)):
            new = deepcopy(previous)
            new[0].update(change)
            self.assertFalse(fit.retention(previous, new)['accepted'])
        with self.assertRaises(ValueError):
            fit.retention(previous, previous[1:])

    def test_serialize_reproduce_and_refuse_overwrite(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            src = root/'audit.json'
            src.write_text(json.dumps(dict(rows=pairs())), encoding='utf8')
            weights = root/'weights.npz'
            with (patch.object(fit, 'SOURCE', src), patch.object(fit, 'REPORT', root/'fit.json'),
                  patch.object(model, 'ROOT', root), patch.object(model, 'WEIGHTS', weights),
                  redirect_stdout(StringIO())):
                self.addCleanup(model.load.cache_clear)
                report = fit.run(publish=True)
                self.assertEqual(fit.run(), report)
                with self.assertRaises(FileExistsError):
                    fit.run(publish=True)
                self.assertFalse(model.load(weights)['actor'].flags.writeable)
                np.savez(weights, actor=np.array([np.nan]))
                model.load.cache_clear()
                with self.assertRaises(ValueError):
                    model.load(weights)


class OnlineCredit(unittest.TestCase):
    def test_positive_third_push_advantage_and_ablation(self):
        x, net = commands(), policy()
        a, b = model.update(net, x, prior())
        self.assertTrue(0. < b['gain'] <= model.LIMIT)
        self.assertAlmostEqual(a['gain'], -b['gain'])
        self.assertEqual(b['prior'], dict(gain=0., dual=.6, prob=.1))
        self.assertEqual(model.safe.charge(b['prior']), model.safe.charge(prior()[0]))
        for r in model.update(net, x, prior(), 'norl'):
            self.assertEqual(r['gain'], r['prior']['gain'])
            self.assertEqual(r['branch']['change'], 0.)
        fixed = model.update(net, x, prior(), 'fixed')[0]['branch']
        self.assertAlmostEqual(fixed['margin'], 1.28*fixed['sd']+.015)
        loose = model.update(net, x, prior(), 'unbounded')[0]['branch']
        self.assertEqual(loose['margin'], 0.)
        self.assertGreater(abs(loose['change']), abs(a['branch']['change']))

    def test_excludes_other_steps_and_neighbors(self):
        for horizon in (1, 2, 4):
            x = commands()
            x[:, 0] = horizon
            for r in model.update(policy(), x, prior()):
                self.assertEqual(r['gain'], 0.)
                self.assertFalse(r['branch']['support'])
        x, rows = commands(), prior()
        rows[0]['target'] = False
        x[0, 27] = 1.
        for r in model.update(policy(), x, rows):
            self.assertEqual(r['gain'], 0.)

    def test_online_inputs_match_executed_action_encoding(self):
        from repeat_lab.credit_fit import decision
        initial = np.array([[.46, 0., .10, 0., 0., 0., 1.],
                            [.51, .1, .10, 0., 0., 0., 1.],
                            [.48, -.1, .10, 0., 0., 0., 1.]])
        now = initial.copy()
        now[0, 0] += .02
        goal = np.array([.52, 0.])
        proposals = []
        for end in (.45, .48):
            next_state = now.copy()
            next_state[0, 0] = end+.045
            proposals.append(dict(body=0, commands=[[.40, 0., end, 0., .35]], path=[next_state]))
        cmd = np.array([.38, 0., .45, 0., .4])
        history = [(initial, cmd, initial, .10), (initial, cmd, now, .2)]
        args = (now, initial, goal, 3, .35, .2, history, proposals)
        x = model.safe.features(*args)
        for idx, proposal in enumerate(proposals):
            log = dict(plans=[{}, {}, dict(estimated_friction=.35, estimated_mass=.2,
                        horizon=dict(body=0), predicted=proposal['path'], commands=proposal['commands'])])
            z = dict(actions=np.array([cmd, cmd, proposal['commands'][0]]),
                     observed=np.stack([initial, initial, now]), goal=goal)
            np.testing.assert_allclose(x[idx], decision(z, log, 2, history, initial), atol=1.e-10)
        cache = dict(credit148=model.credit.load(), utility143=model.credit.utility.load(),
                     stable160=policy())
        p = model.predict(cache, 'full', *args)
        ref = model.predict(cache, 'norl', *args)
        for a, b in zip(p, ref):
            self.assertEqual(a['prior'], b['prior'])
            self.assertEqual(b['gain'], a['prior']['gain'])
            self.assertEqual(a['prob'], b['prob'])
            self.assertEqual(a['dual'], b['dual'])
        self.assertGreater(p[1]['branch']['change'], 0.)

    def test_upper_gain_bound_and_singleton(self):
        rows = prior()
        rows[1]['gain'] = .999
        updated = model.update(policy(), commands(), rows)
        self.assertEqual(updated[1]['gain'], 1.)
        self.assertAlmostEqual(updated[1]['branch']['change'], .001)
        r = model.update(policy(), commands()[:1], prior()[:1])
        self.assertEqual(r[0]['branch']['change'], 0.)

    def test_margin_grows_with_replay_noise_and_distance(self):
        net, x = policy(), commands()
        low = model.estimates(net, x, 'full')[0]
        net['repeat_sd'].fill(.45)
        noisy = model.estimates(net, x, 'full')[0]
        self.assertGreater(noisy['margin'], low['margin'])
        net['contexts'][:, 1] += 1.
        distant = model.estimates(net, x, 'full')[0]
        self.assertGreater(distant['margin'], noisy['margin'])
        net['contexts'] += 10.
        for mode in ('full', 'fixed', 'unbounded'):
            outside = model.estimates(net, x, mode)[0]
            self.assertFalse(outside['support'])
            self.assertEqual(outside['excess'], 0.)

    def test_permutation_and_reflection(self):
        net, x = policy(), commands()
        x[:, 34] = [.002, -.019]
        x[:, 40] = [.01, -.003]
        x[:, 59] = [.006, -.012]
        x[:, 64] = .008
        original = model.estimates(net, x, 'full')
        x[:, [34, 40, 59, 64]] *= -1
        mirrored = model.estimates(net, x[::-1], 'full')
        self.assertEqual(original, mirrored[::-1])

    def test_mixed_decision_and_nonfinite(self):
        for column, v in [(1, .7), (0, 4.), (29, np.nan)]:
            x = commands()
            x[0, column] = v
            with self.assertRaises(ValueError):
                model.update(policy(), x, prior())


if __name__ == '__main__':
    unittest.main()
