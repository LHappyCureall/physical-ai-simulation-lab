import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from brake_lab.utility import charge
from pulse_lab import returns as model, returns_fit as fit


def actions(i=0):
    x = np.zeros((2, 65))
    x[:, 0] = 3.
    x[:, 1] = .33+.002*i
    x[:, 26] = .04
    x[:, 29] = [.030, .063]
    x[:, 33] = .080
    x[:, 41:47] = .090
    x[:, 55:58] = 4.
    return x


def records():
    rows = []
    for i in range(16):
        for j in (0, 1):
            arms = []
            for x, final in zip(actions(i), (21., 6.+j), strict=True):
                step = dict(gap_mm=final, along_mm=final, side_mm=0., peak_mm=4., tick=42, push=3)
                arms.append(dict(x=x.tolist(), body=0, value=0., future=1, success=final <= 10.,
                                 final_mm=final, breach=False, peak_mm=4.,
                                 trajectory_mm=[40., final], steps=[step]))
            rows.append(dict(split='east', source=i, repeat=j, index=j*16+i, push=3,
                             prefix=str(i), holdout=i%4 == 3, eligible=True, arms=arms))
    return rows


def worsen(row):
    a = row['arms'][1]
    a.update(final_mm=28., success=False)
    a['steps'][0].update(gap_mm=28., along_mm=28.)
    a['trajectory_mm'][-1] = 28.


def network():
    x = actions()
    a = np.zeros((model.MEMBERS, model.DIM))
    a[:, 0] = .25
    return dict(actor=a, critic=a[:, :, None]*[.2, .3, .5], scale=np.array(1.),
                price=np.array(1.), guard=np.zeros((model.MEMBERS, model.prior.RISK_DIM)),
                contexts=np.tile(model.context(x[0]), (4, 1)), repeat_sd=np.full(4, .02),
                contacts=np.tile(model.coordinates(x), (4, 1)), cost=np.zeros(8))


def prices(net, mode='full', x=None, blocked=()):
    if x is None:
        x = actions()
    prior = [dict(gain=.01, dual=.5, prob=.2, target=not any(a[27:29])) for a in x]
    model.update(dict(full=net, norepeat=net), x, prior, mode)
    rows = [dict(rl=a, blocked=i in blocked, rl_m=charge(a), fee_m=.010, total_m=.01+.0001*i)
            for i, a in enumerate(prior)]
    model.compete(rows, mode)
    json.dumps(rows, allow_nan=False)
    return rows


class RepeatedFit(TestCase):
    def test_actor_target_is_the_reproducible_part(self):
        labels = np.array([[2., .2], [-1., -.4], [-.1, .9], [.5, 0.], [0., -.1]])
        np.testing.assert_array_equal(fit.stable(labels), [.2, -.4, 0., 0., 0.])
        np.testing.assert_array_equal(fit.stable(-labels[:, ::-1]), -fit.stable(labels))
        np.testing.assert_array_equal(fit.stable(labels[:, :1]), labels[:, 0])
        for bad in (labels[:, 0], np.zeros((4, 3)), np.array([[1., np.nan]])):
            with self.assertRaises(ValueError):
                fit.stable(bad)

    def test_holdout_and_unexecuted_assignments_cannot_tune_the_network(self):
        rows = records()
        rows[0].update(eligible=False, arms=[])
        a, r = fit.fit(rows, [], [])
        self.assertTrue(r['calibration_active'])
        self.assertNotIn('east/000', r['stages'][-1]['memory'])
        for row in rows:
            if row['holdout']:
                worsen(row)
        b, q = fit.fit(rows[::-1], [], [])
        self.assertEqual(r['stages'], q['stages'])
        self.assertNotEqual(r['partitions']['holdout'], q['partitions']['holdout'])
        for name, w in model.pack(a).items():
            np.testing.assert_array_equal(w, model.pack(b)[name])
        with self.assertRaises(ValueError):
            fit.fit(rows, [], fit.groups(rows))
        with self.assertRaises(ValueError):
            fit.fit(rows[:-1], [], [])

    def test_first_only_control_ignores_second_outcomes(self):
        rows = records()
        a, r = fit.fit(rows, [], [])
        for row in rows:
            if row['repeat']:
                worsen(row)
        b, q = fit.fit(rows, [], [])
        for key in a['norepeat']:
            np.testing.assert_array_equal(a['norepeat'][key], b['norepeat'][key])
        self.assertEqual(r['norepeat']['stages'], q['norepeat']['stages'])
        self.assertTrue(abs(a['full']['actor']).max() > 0.)
        self.assertFalse(b['full']['actor'].any())
        self.assertFalse(q['retention_ok'])
        self.assertFalse(q['calibration_active'])

    def test_cohort_regression_vetoes_positive_aggregate(self):
        old = [dict(key=key, repeat=j, choice=0, actual=gain, selected=False,
                    breach=False, prior_breach=False, baseline=False)
               for j in (0, 1) for key, gain in [('v165/high/002', -.1), ('low/012', .5)]]
        new = [dict(a, choice=1) for a in old]
        report = fit.retention(old, new)
        self.assertGreater(report['return_change'], 0.)
        self.assertGreater(report['floor_change'], 0.)
        self.assertTrue(report['cohorts']['v172']['accepted'])
        self.assertFalse(report['cohorts']['v165']['accepted'])
        self.assertFalse(report['accepted'])

    def test_failed_round_restores_the_last_qualified_weights(self):
        cases = fit.groups(records())
        approvals = [dict(accepted=i == 0) for i in range(3) for _ in model.SCALES]
        with patch.object(fit, 'retention', side_effect=approvals):
            net, stages, k = fit.select(cases, [], [], False)
        self.assertEqual([s['latest_accepted'] for s in stages], [1, 1, 1])
        self.assertEqual(k, 1)
        self.assertEqual(len(net['contexts']), len(stages[0]['memory']))
        self.assertLess(len(net['contexts']), len(stages[-1]['memory']))

    def test_saved_policy_reproducible_and_read_only(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            src = dest/'audit.json'
            src.write_text(json.dumps(dict(rows=records())), encoding='utf8')
            with (patch.object(fit, 'SOURCE', src), patch.object(fit, 'REPORT', dest/'fit.json'),
                  patch.object(fit, 'historical', return_value=([], {}, [])),
                  patch.object(model, 'ROOT', dest), patch.object(model, 'WEIGHTS', dest/'weights.npz'),
                  redirect_stdout(StringIO())):
                report = fit.run(publish=True)
                self.assertEqual(report, fit.run())
                self.assertFalse(model.load()['full']['actor'].flags.writeable)
                with self.assertRaises(FileExistsError):
                    fit.run(publish=True)


class ConservativeUpdate(TestCase):
    def test_price_change_remains_bounded_and_ablates_exactly(self):
        net = network()
        a, b = prices(net)
        control = prices(net, 'norl')
        self.assertEqual(a['rl']['branch']['reason'], 'incumbent')
        self.assertEqual(b['rl']['branch']['reason'], 'credit')
        self.assertLess(b['total_m'], a['total_m'])
        self.assertGreaterEqual(b['total_m'], control[1]['total_m']-.005)
        self.assertEqual(control[1]['rl_m'], charge(b['rl'], True))
        self.assertEqual(b['rl']['branch']['contact_risk'], control[1]['rl']['branch']['contact_risk'])
        self.assertAlmostEqual(control[1]['total_m']-b['total_m'], control[1]['rl_m']-b['rl_m'])

    def test_drift_discount_cannot_turn_a_loss_into_a_bonus(self):
        a, b = model.project(network(), actions())
        a['exposure'] = .6
        b['exposure'] = .01
        b['parts'] = a['parts']-.02
        r = model.compare_to({0: a, 1: b}, 0)[1]
        self.assertEqual(r['risk_cost'], 0.)
        self.assertLess(r['mean'], 0.)
        self.assertEqual(r['excess'], 0.)
        b['exposure'] = .64
        r = model.compare_to({0: a, 1: b}, 0)[1]
        self.assertAlmostEqual(r['risk_cost'], .04)

    def test_repeated_variability_disables_credit(self):
        net = network()
        net['repeat_sd'].fill(np.sqrt(2.))
        r = prices(net)[1]['rl']['branch']
        self.assertEqual(r['reason'], 'repeat')
        self.assertGreater(r['repeat_support'], 0.)
        self.assertAlmostEqual(r['repeat_margin'], 1.)
        self.assertEqual(r['change'], 0.)
        a, b = model.project(net, actions())
        self.assertEqual(model.downside(a, b), model.downside(b, a))

    def test_within_state_support_and_body_gates(self):
        net = network()
        x = actions()
        other = np.vstack([x[0], x])
        other[0, 27] = 1.
        self.assertTrue(all(not r['rl']['branch']['change'] for r in prices(net, x=other)))
        self.assertEqual(prices(net, x=other, blocked=(0,))[2]['rl']['branch']['compared_to'], 1)
        x[:, 0] = 2.
        self.assertEqual(prices(net, x=x)[1]['rl']['branch']['reason'], 'outside')
        x[:, 0] = 3.
        x[1, 1] = .42
        with self.assertRaises(ValueError):
            prices(net, x=x)
        net['cost'][1::2] = 1.
        self.assertEqual(prices(net)[1]['rl']['branch']['reason'], 'contact')
