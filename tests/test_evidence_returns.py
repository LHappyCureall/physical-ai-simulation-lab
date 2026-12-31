from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from brake_lab.utility import charge
from evidence_lab import returns as model, returns_fit as fit


def commands(i=0):
    x = np.zeros((2, 65))
    x[:, 0] = 3.
    x[:, 1] = .35+.002*i
    x[:, 3] = .2
    x[:, 26] = .04
    x[:, 29] = [.045, .08]
    x[:, 33] = .08
    x[:, 34] = [.012, -.008]
    x[:, 41:47] = .09
    x[:, 55:58] = 4.
    return x


def records():
    data = []
    for split in ('near', 'far'):
        for i in range(12):
            for j in (0, 1):
                arms = [dict(body=0, x=x.tolist(), value=k*(.65-.20*j),
                             success=bool(k), breach=False) for k, x in enumerate(commands(i))]
                data.append(dict(split=split, source=i, repeat=j, index=12*j+i, push=3,
                                 prefix=f'{split}/{i}', holdout=i%4 == 3, eligible=True, arms=arms))
    return data


def prior():
    return [dict(target=True, gain=0., dual=.6, prob=.1) for _ in range(2)]


def policy():
    x = commands()
    actor = np.zeros((model.MEMBERS, model.DIM))
    actor[:, 0] = .4
    return dict(actor=actor, scale=np.array(1.), price=np.array(1.),
                guard=np.zeros((model.MEMBERS, model.RISK_DIM)),
                contexts=np.tile(model.context(x[0]), (4, 1)), repeat_sd=np.full(4, .02),
                contacts=np.tile(model.coordinates(x), (4, 1)), cost=np.zeros(8))


class RepeatedInterventions(unittest.TestCase):
    def test_missing_duplicate_and_mixed_prefix(self):
        for invalid in ('missing', 'duplicate', 'prefix', 'push', 'value', 'inputs', 'success'):
            data = records()
            row = data[1]
            if invalid == 'missing':
                data.pop()
            elif invalid == 'duplicate':
                data.append(row)
            elif invalid == 'prefix':
                row['prefix'] += 'wrong'
            elif invalid == 'push':
                row['push'] = 2
            elif invalid == 'value':
                row['arms'][1]['value'] = np.nan
            elif invalid == 'inputs':
                row['arms'][1]['x'][29] *= .80
            else:
                row['arms'][1]['breach'] = True
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                fit.groups(data)

    def test_exclude_partial_repeat_from_training_only(self):
        data = records()
        data[0].update(eligible=False, arms=[])
        net, report = fit.fit(data, [])
        self.assertEqual(len(report['rows']), len(data)-1)
        self.assertNotIn('near/000', report['stages'][-1]['memory'])
        self.assertEqual(len(net['contacts']), 2*len(report['stages'][-1]['memory']))
        np.testing.assert_allclose(net['repeat_sd'], .20/np.sqrt(2.))
        with self.assertRaises(ValueError):
            fit.train(fit.groups(data), [], 15)

    def test_holdout_and_replay_order_do_not_change_weights(self):
        data = records()
        net, report = fit.fit(data, [])
        self.assertEqual(report['retained_round'], 3)
        keys = set()
        for stage in report['stages']:
            self.assertLess(keys, set(stage['memory']))
            keys = set(stage['memory'])
            self.assertFalse(keys & {f"{r['split']}/{r['source']:03d}" for r in data
                                     if r['holdout'] or r['source'] == 6})
        for r in data:
            if r['holdout']:
                for a in r['arms']:
                    a.update(breach=True, success=False, value=-a['value'])
        other, changed = fit.fit(data[::-1], [])
        for name in net:
            np.testing.assert_array_equal(net[name], other[name])
        self.assertEqual(report['stages'], changed['stages'])
        self.assertNotEqual(report['partitions']['holdout'], changed['partitions']['holdout'])

    def test_rejected_updates_retain_last_accepted_policy(self):
        data = records()
        outcomes = [dict(accepted=i == 0) for i in range(3) for _ in model.SCALES]
        with patch.object(fit.previous, 'retention', side_effect=outcomes):
            net, report = fit.fit(data, [])
        self.assertEqual(report['retained_round'], 1)
        self.assertEqual(len(net['repeat_sd']), len(report['stages'][0]['memory']))
        with patch.object(fit.previous, 'retention', return_value=dict(accepted=False)):
            _, report = fit.fit(data, [])
        self.assertFalse(report['retention_ok'])

    def test_repeat_wins_need_both_executions(self):
        def result(k, after, actual):
            return dict(key=k, choice=1, selected=after, baseline=False, actual=actual)
        rows = [result('a', True, .8), result('a', True, .75), result('b', True, .6),
                result('b', False, -.10), result('c', True, .7)]
        self.assertEqual(fit.repeat_metrics(rows), dict(layouts=2, incomplete=1,
                         switches=2, wins=1, losses=0, sign_flips=1))
        rows[1]['choice'] = 0
        with self.assertRaises(ValueError):
            fit.repeat_metrics(rows)

    def test_rebuild_and_refuse_overwrite(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            audit = root/'audit.json'
            audit.write_text(json.dumps(dict(rows=records())), encoding='utf8')
            weights = root/'weights.npz'
            with (patch.object(fit, 'SOURCE', audit), patch.object(fit, 'REPORT', root/'fit.json'),
                  patch.object(model, 'ROOT', root), patch.object(model, 'WEIGHTS', weights),
                  patch.object(fit, 'historical', return_value=([], {})), redirect_stdout(StringIO())):
                self.addCleanup(model.load.cache_clear)
                report = fit.run(publish=True)
                self.assertEqual(report, fit.run())
                self.assertFalse(model.load()['actor'].flags.writeable)
                with self.assertRaises(FileExistsError):
                    fit.run(publish=True)
                damaged = dict(model.load())
                damaged['cost'] = damaged['cost']+.1
                np.savez(weights, **damaged)
                model.load.cache_clear()
                with self.assertRaises(ValueError):
                    model.load()


class ContactRisk(unittest.TestCase):
    def test_high_friction_interactions_are_learned(self):
        x = commands()
        x[1] = x[0]
        x[:, 1] = [.19, .48]
        examples = [(x, np.array([0., 1.])) for _ in range(30)]
        weights = fit.guard(examples, np.random.default_rng(1316))
        net = dict(policy(), guard=weights, contacts=np.full((8, model.LOCAL_DIM), 12.))
        p, upper = model.risk(net, x)
        self.assertLess(p[0], .2)
        self.assertGreater(p[1], .8)
        self.assertTrue((upper >= p).all())

    def test_project_to_tight_exposure_budget(self):
        delta = np.array([.7, .2])
        cost = np.array([.3, .1])
        p = fit.project(delta, cost)
        self.assertGreater(p['price'], model.MIN_PRICE)
        self.assertGreater(p['unconstrained'], fit.BUDGET)
        self.assertLessEqual(p['projected'], fit.BUDGET)
        self.assertAlmostEqual(p['projected'], fit.BUDGET)
        self.assertEqual(fit.project(delta, -cost)['price'], model.MIN_PRICE)
        with self.assertRaises(ValueError):
            fit.project(delta, np.array([np.nan, .5]))

    def test_risk_memory_suppresses_bonus_and_preserves_replay(self):
        x, net = commands(), policy()
        net['cost'][1::2] = 1.
        a, b = model.update(net, x, prior())
        self.assertLess(a['branch']['contact_risk'], .20)
        self.assertGreater(b['branch']['contact_risk'], .50)
        self.assertTrue(b['branch']['restricted'])
        self.assertLessEqual(b['gain'], 0.)
        unchecked = model.update(net, x, prior(), 'norisk')[1]
        self.assertEqual(unchecked['branch']['contact_risk'], 0.)
        self.assertGreater(unchecked['gain'], 0.)
        control = model.update(net, x, prior(), 'norl')
        for r, c in zip([a, b], control):
            self.assertEqual(c['gain'], c['prior']['gain'])
            self.assertEqual(c['branch']['contact_risk'], r['branch']['contact_risk'])
            self.assertEqual(charge(c), charge(r, True))

    def test_prior_outside_third_target_decision(self):
        net = policy()
        for h in (1., 2., 4.):
            x = commands()
            x[:, 0] = h
            for row, old in zip(model.update(net, x, prior()), prior()):
                self.assertEqual(charge(row), charge(old))
                self.assertFalse(row['branch']['support'])
                self.assertEqual(row['branch']['contact_risk'], 0.)
        x, rows = commands(), prior()
        rows[0]['target'] = False
        x[0, 27] = 1.
        self.assertFalse(any(r['branch']['support'] for r in model.update(net, x, rows)))

    def test_reflection_order_and_noise(self):
        net, x = policy(), commands()
        x[:, 40] = [.01, -.003]
        x[:, 59] = [.006, -.012]
        x[:, 64] = .008
        original = model.estimates(net, x)
        y = deepcopy(x)
        y[:, [34, 40, 59, 64]] *= -1
        self.assertEqual(original, model.estimates(net, y[::-1])[::-1])
        net['repeat_sd'].fill(.4)
        self.assertGreater(model.estimates(net, x)[1]['margin'], original[1]['margin'])
        net['contexts'] += 100.
        self.assertEqual(model.estimates(net, x)[1]['excess'], 0.)
        x[0, 1] = .9
        with self.assertRaises(ValueError):
            model.estimates(net, x)


if __name__ == '__main__':
    unittest.main()
