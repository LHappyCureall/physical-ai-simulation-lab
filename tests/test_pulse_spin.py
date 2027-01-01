"""V171. Adaptive camera requests, command causality and release boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from choice_lab.spin_windows import checked, DIR
from pulse_lab import spin


class Rotation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = spin.load()
        cls.data = checked(DIR)
        cls.i = int(np.flatnonzero(cls.data['h'] == 4)[0])

    def args(self, lengths):
        d, i = self.data, self.i
        history = [(d['past'][i, j], d['moves'][i, j], d['seen'][i, j], d['impulses'][i, j])
                   for j in range(d['completed'][i])]
        layout = [d['tiles'][i, :d['count'][i]]]
        return (d['obs'][i], [d['commands'][i, :k] for k in lengths], [d['guide'][i, :k] for k in lengths],
                *d['props'][i], layout, history)

    def test_prefix_is_causal_with_mixed_horizons(self):
        details = []
        forecasts = spin.forecast(self.net, *self.args([1, 2, 3, 4]), details=details)
        for i, (row, detail) in enumerate(zip(forecasts, details, strict=True)):
            direct = []
            first = spin.forecast(self.net, *self.args([i+1]), details=direct)[0]
            for a, b, c in zip(row, first, forecasts[-1], strict=True):
                np.testing.assert_allclose(a, b, atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(a, c[:i+1], atol=1.e-8, rtol=0.)
            self.assertAlmostEqual(detail['refresh_score'], direct[0]['refresh_score'], places=8)
            self.assertAlmostEqual(detail['refresh_score'], details[-1]['refresh_score'], places=8)
            self.assertEqual(detail['refresh_requested'], detail['refresh_score'] >= detail['trigger_threshold'])
            for k in ('memory_risk','memory_support','memory_shift_deg','trigger_threshold'):
                self.assertAlmostEqual(detail[k], direct[0][k], places=8)
                self.assertAlmostEqual(detail[k], details[-1][k], places=8)
            self.assertAlmostEqual(detail['prob'], row[3][0])
            self.assertAlmostEqual(detail['radius'], row[2][0])

    def test_zero_gain_reproduces_prior(self):
        args = self.args([4, 1])
        previous = spin.prior.forecast(self.net['prior'], *args)
        net = dict(self.net, gain=np.zeros(4))
        current = spin.forecast(net, *args)
        for row, reference in zip(current, previous, strict=True):
            for value, expected in zip(row, reference, strict=True):
                np.testing.assert_allclose(value, expected, atol=1.e-12, rtol=0.)

    def test_v167_ablation_and_unchanged_other_bodies(self):
        args = self.args([4])
        ref = spin.prior.forecast(self.net['prior'], *args)[0]
        prior = spin.forecast(self.net, *args, nospin=True)[0]
        current = spin.forecast(self.net, *args)[0]
        for a, b in zip(prior, ref, strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(np.linalg.norm(current[0][:, 0, 3:], axis=-1), 1., atol=1.e-7)
        np.testing.assert_array_equal(current[0][:, 1:], ref[0][:, 1:])
        np.testing.assert_array_equal(current[0][:, 0, :3], ref[0][:, 0, :3])
        self.assertGreater(np.max(abs(current[0]-ref[0])), 1.e-6)

    def test_history_padding_is_inert_and_visual_feedback_matters(self):
        from pulse_lab.spin_fit import INPUTS
        d = self.data
        s = spin.signals(self.net['prior'], *(d[k][:20] for k in INPUTS))
        o = spin.observe(*(d[k][:20] for k in spin.PAST), d['props'][:20])
        p = spin.prior.predict(self.net['prior'], s, o)
        standard = spin.predict(self.net, s, o, parent=p)
        padded = dict(o, eye=np.where(o['mask'][..., None], o['eye'], 1.e6))
        predict = spin.predict(self.net, s, padded, parent=p)
        blind = spin.predict(self.net, s, dict(o, mask=np.zeros_like(o['mask'])), parent=p)
        for key in ('trigger_threshold', 'correction'):
            np.testing.assert_array_equal(standard[key], predict[key])
            self.assertGreater(np.max(abs(standard[key]-blind[key])), 1.e-6)
        np.testing.assert_array_equal(standard['refresh_score'], p['refresh_score'])
        np.testing.assert_array_equal(standard['refresh_requested'],
                                      standard['refresh_score'] >= standard['trigger_threshold'])

    def test_bounded_signed_update(self):
        rng = np.random.default_rng(171)
        x = rng.normal(size=(7, 4, spin.WIDTH))*self.net['scale']*5.
        peak = rng.random(x.shape[:2])
        shift = spin.correction(self.net, x, peak)
        np.testing.assert_allclose(shift, -spin.correction(self.net, -x, peak))
        self.assertLessEqual(abs(shift).max(), spin.LIMIT)
        np.testing.assert_array_equal(spin.correction(dict(self.net, gain=np.zeros(4)), x, peak), 0.)
        demand = np.linspace(0., 1., 11)
        threshold = spin.trigger(self.net, demand)
        self.assertGreater(threshold[0], threshold[-1])
        self.assertTrue(np.all(np.diff(threshold) <= 0.))
        self.assertTrue(np.all((threshold > 0.) & (threshold < 1.)))

    def test_layout_weights_and_holdout_exclusion(self):
        from pulse_lab.spin_fit import weights
        keys = ['belief/low/004', 'belief/low/004', 'steady/high/011', 'choice/low/003']
        valid = np.arange(4)<np.array([4, 1, 2, 1])[:, None]
        np.testing.assert_array_equal(weights(valid, keys), [.5,1.,1.,1.,.5,1.,1.,1.])
        for k in ('evidence/west/001', 'carry/low/008', 'pulse/low/006'):
            with self.assertRaises(ValueError):
                weights(valid, [k, *keys[1:]])

    def test_trigger_crossings_and_equal_volume(self):
        from pulse_lab.spin_fit import adaptive
        from pulse_lab.spin_rollout import matched_volume
        calls = np.array([[.2,.4,.6], [.2,.2,.2], [.5,.2,.1], [.5,.2,.1]])
        threshold = np.array([[.4,.4,.1], [.3,.4,.5], [.5,.5,.5], [.7,.3,.1]])
        cases = [dict(split='low', case=i) for i in range(4)]
        samples = np.tile(np.arange(4), (10, 1))
        out = adaptive(cases, samples, np.arange(4), np.ones((4,4)), calls, threshold)
        self.assertEqual([r['restart_after'] for r in out['rows']], [3, None, 2, 4])
        self.assertEqual(out['restarts'], 3)
        self.assertEqual(out['rows'][0]['scores'], calls[0].tolist())
        self.assertEqual(out['rows'][0]['thresholds'], threshold[0].tolist())
        report = matched_volume(np.array([True, True, False]), np.array([.2,.4,.7]), np.array([.1,.3,.8]))
        self.assertEqual(report, dict(requests=2, adaptive=2, fixed_top_k=1, shared=1))
        for bad in (np.ones_like(calls), threshold*np.nan):
            with self.assertRaises(ValueError):
                adaptive(cases, samples, np.arange(4), np.ones((4,4)), calls, bad)

    def test_reject_invalid_checkpoint_and_queue(self):
        with np.load(spin.DIR/'weights.npz', allow_pickle=False) as z:
            data = dict(z)
        with TemporaryDirectory() as folder:
            file = Path(folder)/'bad.npz'
            for change in [dict(threshold=np.nan), dict(parent='changed'), dict(slope=-1.),
                           dict(scale=np.zeros(spin.WIDTH)), dict(gain=np.ones(3)),
                           dict(regular=np.ones(spin.WIDTH+1)), dict(center=2.)]:
                np.savez(file, **dict(data, **change))
                with self.assertRaises(ValueError):
                    spin.load(file)
        with self.assertRaises(ValueError):
            spin.forecast(self.net, *self.args([0]))
        self.assertEqual(spin.forecast(self.net, *self.args([])), [])

    def test_repeat_requires_two_eligible_assignments(self):
        from pulse_lab.spin_repeat import groups
        arms = [dict(command=[i]*5) for i in (1, 2)]
        first = dict(split='high', source=3, prefix='a', tick=100, repeat=0,
                     push=3, eligible=True, arms=arms)
        second = dict(first, repeat=1)
        self.assertEqual(list(groups([second, first])), [[first, second]])
        self.assertEqual(list(groups([first, dict(second, eligible=False)])), [])
        for change in (dict(prefix='b'), dict(tick=99), dict(arms=[]), dict(repeat=0)):
            with self.assertRaises(ValueError):
                list(groups([first, dict(second, **change)]))
        with self.assertRaises(AssertionError):
            list(groups([first, dict(second, arms=arms[::-1])]))

    def test_repeat_rejects_trigger_drift_and_counts_once(self):
        from pulse_lab.spin_repeat import paired_repeats, summarize, precontact
        run = dict(probability=.22, v167_alarm=False, v171_alarm=True, v167_threshold=.27,
                   v171_threshold=.20, event=True, v167_deg=5., v171_deg=3.)
        mixed = paired_repeats(run, dict(run, event=False))
        both = paired_repeats(run, run)
        result = summarize([dict(split='low', commands=[mixed, both])])
        self.assertEqual((result['commands'], result['executions'], result['labels_agree']), (2,4,1))
        self.assertEqual(result['v171']['captured'], 3)
        self.assertEqual(result['v171']['both_event_captured'], 1)
        self.assertEqual(result['v167']['captured'], 0)
        self.assertEqual(result['rotation_deg']['gain_ci95'], [2., 2.])
        with self.assertRaises(ValueError):
            paired_repeats(run, dict(run, v171_alarm=False))
        with self.assertRaises(ValueError):
            precontact(None, None, None, None, [0]*4, [0]*3, [0, 1, 2], [0]*2, None)
