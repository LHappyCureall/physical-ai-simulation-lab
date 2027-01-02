import json
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from brake_lab.utility import charge
from regain_lab import returns as model, returns_fit as fit


def actions(push, i=0):
    x = np.zeros((2, 65))
    x[:, 0] = 6-push
    x[:, 1] = .33+.002*i
    x[:, 26] = .04
    x[:, 29] = [.030, .063]
    x[:, 33] = .080
    x[:, 41:47] = .090
    x[:, 55:58] = 4.
    return x


def records():
    rows = []
    for i in range(24):
        for j in (0, 1):
            arms = []
            for x, d in zip(actions(3, i), (20., 6.+j), strict=True):
                step = dict(gap_mm=d, along_mm=d, side_mm=0., peak_mm=4., tick=42, push=3)
                arms.append(dict(x=x.tolist(), body=0, value=0., future=1, success=d <= 10.,
                                 final_mm=d, breach=False, peak_mm=4., trajectory_mm=[40., d], steps=[step]))
            rows.append(dict(split='east', source=i, repeat=j, index=j*24+i, push=3,
                             prefix=str(i), holdout=i%4 == 3, eligible=True, arms=arms))
    return rows


def observed(push):
    return [dict(key=g['key'], stage=g['stage'], first_round=g['first_round'], repeat=r,
                 x=actions(push, i)[i%2], parts=np.array([.1, .0, float(i%2)]), breach=0.)
            for i, g in enumerate(fit.groups(records())) for r in (0, 1)]


def net(push):
    x = actions(push)
    action = np.zeros((model.MEMBERS, model.DIM))
    action[:, 0] = .25
    critic = action[:, :, None]*[.2, .3, .5]
    extra = {}
    if push != 3:
        critic = np.pad(critic, ((0, 0), (model.N_STATE, 0), (0, 0)))
        extra = dict(baseline=np.zeros((model.N_STATE, 3)), enabled=np.array(1.),
                     prior_breach=np.array(0.), layout=np.arange(4))
    count = 8 if push == 3 else 4
    return dict(actor=action, critic=critic, scale=np.array(1.), price=np.array(1.),
                guard=np.zeros((model.MEMBERS, model.RISK_DIM)),
                contexts=np.tile(model.context(x[0]), (4, 1)), repeat_sd=np.zeros(4),
                contacts=np.tile(model.coordinates(x), (count//2, 1)), cost=np.zeros(count), **extra)


def prices(push, mode='full', blocked=(), other=False, **changes):
    x = actions(push)
    if other:
        x = np.concatenate([x[:1], x])
        x[0, 27] = 1.
    prior = [dict(gain=.01, dual=.5, prob=.2, target=not any(a[27:29])) for a in x]
    networks = {key: {push: dict(net(push), **changes)} for key in model.CONTROLS}
    model.update(networks, x, prior, mode)
    rows = [dict(rl=a, blocked=i in blocked, rl_m=charge(a), fee_m=.01, total_m=.01+.0001*i)
            for i, a in enumerate(prior)]
    model.compete(rows, mode)
    json.dumps(rows, allow_nan=False)
    return rows


class ConservativeCompetition(TestCase):
    def test_stage_specific_authority_and_baseline(self):
        for push in model.LIMIT:
            a, b = prices(push)
            decision = b['rl']['branch']
            self.assertEqual(decision['push'], push)
            self.assertEqual(decision['source'], 'paired' if push == 3 else 'observed')
            self.assertEqual(decision['reason'], 'credit')
            self.assertGreater(decision['change'], 0.)
            self.assertLessEqual(decision['change'], model.LIMIT[push])
            self.assertLess(b['total_m'], a['total_m'])
            self.assertEqual(a['rl']['branch']['change'], 0.)
            self.assertAlmostEqual(b['fee_m']-.01, b['rl_m']-charge(b['rl'], True))
            for row in prices(push, mode='norl')+prices(push, other=True)+prices(push, blocked=(1,)):
                self.assertEqual(row['rl']['branch']['change'], 0.)
                self.assertEqual(row['rl_m'], charge(row['rl'], True))

    def test_vetoes_and_action_scope(self):
        for push in model.OBSERVED:
            for reason, changes in [('rollback', dict(enabled=np.array(0.))),
                                    ('contact', dict(cost=np.ones(4))),
                                    ('coverage', dict(contexts=np.full((4, model.CONTEXT), 90.)))]:
                b = prices(push, **changes)[1]['rl']['branch']
                self.assertEqual(b['reason'], reason)
                self.assertEqual(b['change'], 0.)
            for column in (0, 4, 27, 55, 63):
                x = actions(push)
                x[1, column] += 1.
                with self.assertRaises(ValueError):
                    model.project(net(push), x)

    def test_layout_coverage_and_risk_do_not_count_duplicate_traces(self):
        x = actions(2)
        a = net(2)
        a['contexts'][1:] += 9.
        b = dict(a, **{k: np.repeat(a[k], 4, axis=0) for k in
                       ('contexts', 'contacts', 'layout', 'cost')})
        self.assertAlmostEqual(model.coverage(b, x[0]), .25)
        np.testing.assert_allclose(model.risk(a, x), model.risk(b, x))

    def test_invalid_control_checkpoints_fail_closed(self):
        networks = {key: {p: net(p) for p in model.LIMIT} for key in model.CONTROLS}

        def load(**override):
            stream = BytesIO()
            np.savez_compressed(stream, **dict(model.pack(networks), **override))
            stream.seek(0)
            return model.load(stream)

        self.assertFalse(load()['full'][2]['critic'].flags.writeable)
        for change in [dict(norepeat_3_repeat_sd=np.ones(4)), dict(full_4_enabled=np.array(2.)),
                       dict(full_2_cost=np.full(4, .5)), dict(full_5_price=np.array(np.nan)),
                       dict(full_2_layout=np.zeros(4, dtype=int)), dict(extra=np.array(0.))]:
            with self.assertRaises(ValueError):
                load(**change)


class Learning(TestCase):
    def test_partition_integrity_and_complete_repeats(self):
        rows = records()
        groups = fit.groups(rows)
        with self.assertRaises(ValueError):
            fit.validate(groups, [dict(groups[0], key='v165/low/000')], rows)
        with self.assertRaises(ValueError):
            fit.groups(rows[:-1])
        with self.assertRaises(ValueError):
            fit.observed_train(observed(2), 2, 1)
        with self.assertRaises(ValueError):
            fit.collect(observed(5), 4)

    def test_no_second_repeat_or_test_outcome_in_single_fit(self):
        rows = observed(4)
        a, r = fit.observed_select(rows, 4, True)
        for row in rows:
            if row['repeat'] or row['stage'] == 'holdout':
                row.update(parts=np.array([-.3, .0, -.7]), breach=1.)
        b, q = fit.observed_select(rows, 4, True)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(r['stages'], q['stages'])
        self.assertNotEqual(r['partitions']['holdout'], q['partitions']['holdout'])
        self.assertEqual([s['executions'] for s in r['stages']], [5, 10, 15])

    def test_rejecting_observed_rounds_turns_off_credit(self):
        with patch.object(fit, 'diagnostic', return_value=dict(return_mse=1., baseline_mse=.1,
                                                                brier=.1, prior_brier=.1)):
            a, r = fit.observed_select(observed(2), 2, False)
        self.assertEqual(r['retained_round'], 0)
        self.assertFalse(a['enabled'])

    def test_old_cohort_may_veto_a_positive_aggregate(self):
        old = [dict(key=key, repeat=j, choice=0, actual=gain, selected=False,
                    breach=False, prior_breach=False, baseline=False)
               for j in (0, 1) for key, gain in [('v172/high/002', -.1), ('low/012', .5)]]
        result = fit.retention(old, [dict(a, choice=1) for a in old])
        self.assertGreater(result['return_change'], 0.)
        self.assertTrue(result['cohorts']['v176']['accepted'])
        self.assertFalse(result['accepted'])

    def test_three_rounds_and_holdout_invariance(self):
        rows = records()
        a, stages, _, active = fit.select(fit.groups(rows), [], [], False)
        self.assertTrue(active)
        self.assertEqual([len(s['memory']) for s in stages], [5, 10, 15])
        for r in rows:
            if r['holdout']:
                r['arms'].reverse()
        b, changes, _, _ = fit.select(fit.groups(rows), [], [], False)
        self.assertEqual(stages, changes)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
