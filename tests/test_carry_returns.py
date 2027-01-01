import json
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from brake_lab.utility import charge
from carry_lab import returns as model, returns_fit as fit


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


def trajectory(alt, repeat, i=0):
    success = bool(alt)
    final = 8.+repeat if success else 18.
    path = [40., 24., final]
    return dict(x=commands(i)[alt].tolist(), body=0, value=0., future=2,
                success=success, final_mm=final, breach=False, peak_mm=4.,
                trajectory_mm=path, steps=[dict(gap_mm=d, along_mm=d, side_mm=0.,
                                               peak_mm=4., tick=500*k, push=k)
                                         for k, d in enumerate(path[1:], 3)])


def records():
    rows = []
    for s in ('left', 'right'):
        for i in range(12):
            for j in (0, 1):
                rows.append(dict(split=s, source=i, repeat=j, index=12*j+i, push=3,
                                 prefix=f'{s}/{i}', holdout=i%4 == 3, eligible=True,
                                 arms=[trajectory(k, j, i) for k in (0, 1)]))
    return rows


def network():
    x = commands()
    actor = np.zeros((model.MEMBERS, model.DIM))
    actor[:, 0] = .4
    return dict(actor=actor, critic=actor[:, :, None]*[.2, .3, .5],
                scale=np.array(1.), price=np.array(1.),
                guard=np.zeros((model.MEMBERS, model.RISK_DIM)),
                contexts=np.tile(model.context(x[0]), (4, 1)), repeat_sd=np.full(4, .02),
                contacts=np.tile(model.coordinates(x), (4, 1)), cost=np.zeros(8))


def price(net, x=None, mode='full', blocked=()):
    if x is None:
        x = commands()
    prior = [dict(target=not a[27:29].any(), gain=0., prob=.1, dual=.6) for a in x]
    model.update(dict(full=net, norepeat=net), x, prior, mode)
    rows = [dict(rl=r, blocked=i in blocked, rl_m=charge(r), fee_m=.01,
                 total_m=.015+i*.0001) for i, r in enumerate(prior)]
    model.compete(rows, mode)
    json.dumps(rows, allow_nan=False)
    return rows


class PhysicalReturns(TestCase):
    def test_rewards_use_the_executed_suffix(self):
        a, b = (trajectory(i, 0) for i in range(2))
        base = fit.reward(a)
        self.assertEqual(fit.reward(b)[0], base[0])
        self.assertGreater(fit.reward(b)[1], base[1])
        self.assertGreater(fit.reward(b)[2], base[2])
        a['value'] = -1.e6
        np.testing.assert_array_equal(fit.reward(a), base)
        a['steps'][0].update(along_mm=0., side_mm=24.)
        self.assertLess(fit.reward(a)[0], base[0])
        a.update(steps=a['steps'][:1], future=1, trajectory_mm=[40., 24.], final_mm=24.)
        self.assertEqual(fit.reward(a)[1], 0.)

    def test_reject_malformed_stops(self):
        for key, value in [('tick', 0), ('gap_mm', np.nan), ('push', 5), ('side_mm', 8.), ('peak_mm', 1.)]:
            a = trajectory(1, 0)
            a['steps'][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                fit.reward(a)
        a = trajectory(0, 0)
        a['success'] = True
        with self.assertRaises(ValueError):
            fit.reward(a)

    def test_same_start_and_both_repeats_required(self):
        for issue in ('missing', 'prefix', 'input', 'fork', 'duplicate'):
            r = records()
            if issue == 'missing':
                r.pop()
            elif issue == 'prefix':
                r[1]['prefix'] += 'x'
            elif issue == 'input':
                r[1]['arms'][1]['x'][29] = .03
            elif issue == 'fork':
                r[1]['arms'][0]['trajectory_mm'][0] += .001
            else:
                r.append(r[-1])
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                fit.groups(r)

    def test_holdout_and_partial_repeats_are_excluded(self):
        rows = records()
        rows[0].update(eligible=False, arms=[])
        a, report = fit.fit(rows, [], [])
        self.assertEqual(len(report['rows']), len(rows)-1)
        self.assertNotIn('left/000', report['stages'][-1]['memory'])
        for r in rows:
            if r['holdout']:
                r['arms'][1] = dict(trajectory(0, r['repeat'], r['source']), x=r['arms'][1]['x'])
        b, other = fit.fit(rows[::-1], [], [])
        for name, value in model.pack(a).items():
            np.testing.assert_array_equal(value, model.pack(b)[name])
        self.assertEqual(report['stages'], other['stages'])
        self.assertNotEqual(report['partitions']['holdout'], other['partitions']['holdout'])
        with self.assertRaises(ValueError):
            fit.fit(rows, [], fit.groups(rows))

    def test_single_control_never_learns_from_second_execution(self):
        rows = records()
        a, r = fit.fit(rows, [], [])
        for z in rows:
            if z['repeat']:
                z['arms'][1] = dict(trajectory(0, 1, z['source']), x=z['arms'][1]['x'])
        b, q = fit.fit(rows, [], [])
        for name in a['norepeat']:
            np.testing.assert_array_equal(a['norepeat'][name], b['norepeat'][name])
        self.assertEqual(r['norepeat']['stages'], q['norepeat']['stages'])
        self.assertFalse(np.array_equal(a['full']['critic'], b['full']['critic']))

    def test_retention_requires_more_than_average_gain(self):
        previous = [dict(key='one', repeat=i, choice=0, selected=False, breach=False,
                         actual=score, prior_breach=False, baseline=False)
                    for i, score in enumerate([1., -.1])]
        current = [dict(r, choice=1) for r in previous]
        result = fit.retention(previous, current)
        self.assertGreater(result['return_change'], 0.)
        self.assertLess(result['floor_change'], 0.)
        self.assertFalse(result['accepted'])

    def test_serialization_rebuild_rollback_and_integrity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            audit = root/'audit.json'
            audit.write_text(json.dumps(dict(rows=records())), encoding='utf8')
            weights = root/'weights.npz'
            with (patch.object(fit, 'SOURCE', audit), patch.object(fit, 'REPORT', root/'fit.json'),
                  patch.object(model, 'ROOT', root), patch.object(model, 'WEIGHTS', weights),
                  patch.object(fit, 'historical', return_value=([], {}, [])), redirect_stdout(StringIO())):
                self.addCleanup(model.load.cache_clear)
                report = fit.run(publish=True)
                self.assertEqual(report, fit.run())
                self.assertFalse(model.load()['full']['critic'].flags.writeable)
                with self.assertRaises(FileExistsError):
                    fit.run(publish=True)
                damaged = model.pack(model.load())
                damaged['norepeat_cost'] = np.full_like(damaged['norepeat_cost'], .5)
                np.savez(weights, **damaged)
                model.load.cache_clear()
                with self.assertRaises(ValueError):
                    model.load()
        outcomes = [dict(accepted=i == 0) for i in range(3) for _ in model.SCALES]
        with patch.object(fit, 'retention', side_effect=2*outcomes):
            _, report = fit.fit(records(), [], [])
        self.assertEqual(report['retained_round'], 1)
        self.assertEqual(report['norepeat']['retained_round'], 1)


class ContactCompetition(TestCase):
    def test_bounded_price_change_and_exact_ablation(self):
        net = network()
        a, b = price(net)
        control = price(net, mode='norl')
        self.assertLess(b['total_m'], a['total_m'])
        self.assertEqual(a['rl']['branch']['reason'], 'incumbent')
        self.assertEqual(b['rl']['branch']['reason'], 'credit')
        for i, r in enumerate((a, b)):
            self.assertEqual(control[i]['rl_m'], charge(r['rl'], True))
            self.assertEqual(control[i]['rl']['branch']['contact_risk'], r['rl']['branch']['contact_risk'])
            self.assertAlmostEqual(control[i]['total_m']-r['total_m'], control[i]['rl_m']-r['rl_m'])
            self.assertAlmostEqual(control[i]['fee_m']-r['fee_m'], control[i]['rl_m']-r['rl_m'])
            self.assertLessEqual(r['rl']['branch']['change'], model.LIMIT)
        detail = b['rl']['branch']
        self.assertAlmostEqual(sum(detail[k] for k in ('immediate', 'future', 'terminal')),
                               detail['mean']+detail['risk_cost'])

    def test_disagreement_and_drift_veto(self):
        net = network()
        net['actor'] *= -1.
        self.assertEqual(price(net)[1]['rl']['branch']['reason'], 'actor')
        net = network()
        net['cost'][1::2] = 1.
        b = price(net)[1]['rl']
        self.assertTrue(b['branch']['restricted'])
        self.assertEqual(b['branch']['reason'], 'contact')
        self.assertEqual(b['gain'], 0.)

    def test_no_cross_body_or_blocked_credit(self):
        x = commands()
        mixed = np.vstack([x[0], x])
        mixed[0, 27] = 1.
        net = network()
        self.assertFalse(any(r['rl']['branch']['change'] for r in price(net, mixed)))
        rows = price(net, mixed, blocked=(0,))
        self.assertEqual(rows[2]['rl']['branch']['compared_to'], 1)
        self.assertGreater(rows[2]['rl']['branch']['change'], 0.)
        self.assertFalse(any(r['rl']['branch']['change'] for r in price(net, blocked=(1,))))
        for left in (1., 2., 4.):
            x[:, 0] = left
            self.assertFalse(any(r['rl']['branch']['change'] for r in price(net, x)))

    def test_common_mode_uncertainty_cancels_in_paired_contrast(self):
        net = network()
        a, b = model.project(net, commands())
        offset = np.arange(model.MEMBERS, dtype=float)[:, None]
        a['parts'] += offset
        b['parts'] += offset
        matched = model.compare_to({2: a, 4: b}, 2)
        self.assertLess(matched[4]['sd'], 1.e-11)
        self.assertEqual(matched[4]['reason'], 'credit')
        b['parts'] = b['parts'][::-1]
        mixed = model.compare_to({2: a, 4: b}, 2)
        self.assertGreater(mixed[4]['sd'], 10.)
        self.assertEqual(mixed[4]['reason'], 'uncertain')

    def test_early_progress_cannot_override_later_failure(self):
        net = network()
        net['critic'] = net['actor'][:, :, None]*[.8, .1, -1.]
        b = price(net)[1]['rl']['branch']
        self.assertGreater(b['immediate'], 0.)
        self.assertLess(b['terminal'], 0.)
        self.assertLess(b['mean'], 0.)
        self.assertEqual(b['change'], 0.)

    def test_reflection_and_unsupported_state(self):
        x, net = commands(), network()
        x[:, 59] = [.006, -.012]
        x[:, 64] = .008
        y = deepcopy(x)
        y[:, [34, 40, 59, 64]] *= -1.
        self.assertEqual(price(net, x), price(net, y))
        net['contexts'] += 100.
        self.assertEqual(price(net)[1]['rl']['branch']['reason'], 'coverage')
        x[0, 1] = .5
        with self.assertRaises(ValueError):
            price(net, x)
