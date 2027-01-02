"""V175. Test causality and event controls against the prior and historical archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from choice_lab.spin_windows import checked, DIR
from regain_lab import spin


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

    def test_mixed_lengths_match_standalone_prefixes(self):
        details = []
        forecasts = spin.forecast(self.net, *self.args([1, 2, 3, 4]), details=details)
        for i, (row, detail) in enumerate(zip(forecasts, details, strict=True)):
            direct = []
            first = spin.forecast(self.net, *self.args([i+1]), details=direct)[0]
            for a, b, c in zip(row, first, forecasts[-1], strict=True):
                np.testing.assert_allclose(a, b, atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(a, c[:i+1], atol=1.e-8, rtol=0.)
            for k in ('memory_risk', 'memory_support', 'memory_shift_deg', 'trigger_threshold', 'refresh_score'):
                self.assertAlmostEqual(detail[k], direct[0][k], places=8)
                self.assertAlmostEqual(detail[k], details[-1][k], places=8)
            self.assertEqual(detail['refresh_requested'], detail['refresh_score'] >= detail['trigger_threshold'])
            self.assertAlmostEqual(detail['prob'], row[3][0])
            self.assertAlmostEqual(detail['radius'], row[2][0])

    def test_nospin_restores_v171_including_camera_decisions(self):
        args = self.args([4, 1])
        a, b, c = [], [], []
        previous = spin.prior.forecast(self.net['prior'], *args, details=a)
        control = spin.forecast(self.net, *args, details=b, nospin=True)
        current = spin.forecast(self.net, *args, details=c)
        self.assertEqual(a, b)
        for before, after in zip(a, c, strict=True):
            self.assertEqual(before.keys(), after.keys())
            for key in ('refresh_score', 'trigger_threshold', 'refresh_requested', 'memory_risk', 'memory_support'):
                self.assertEqual(before[key], after[key])
        for i, (row, prior, ref) in enumerate(zip(current, control, previous, strict=True)):
            for a, b in zip(prior, ref, strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(np.linalg.norm(row[0][:, 0, 3:], axis=-1), 1., atol=1.e-7)
            np.testing.assert_array_equal(row[0][:, 1:], ref[0][:, 1:])
            np.testing.assert_array_equal(row[0][:, 0, :3], ref[0][:, 0, :3])
            self.assertGreater(np.max(abs(row[0]-ref[0])), 1.e-6)
            change = np.degrees(row[1]-ref[1])
            self.assertAlmostEqual(change[0], c[i]['memory_shift_deg'])
            self.assertLessEqual(np.max(abs(change)), spin.LIMIT+1.e-7)

    def test_ungated_increments_integrate_and_the_specialist_needs_attention(self):
        n = spin.WIDTH
        x = np.zeros((2, 4, n))
        x[0, :, 0], x[1, :, 0] = 1., -1.
        coef = np.eye(n)[0]
        net = dict(scale=np.ones(n), endpoint=coef, increment=5.*coef, rare=2.*coef)
        heads = spin.paths(net, x, np.ones((2, 4)))
        np.testing.assert_array_equal(heads[0, :, 0], [1., 1., 1., 1.])
        np.testing.assert_array_equal(heads[0, :, 1], [5., 10., 15., spin.LIMIT])
        np.testing.assert_array_equal(heads[0, :, 2], [2., 2., 2., 2.])
        np.testing.assert_array_equal(heads[0], -heads[1])
        np.testing.assert_array_equal(spin.paths(net, x, np.zeros((2, 4)))[..., 2], 0.)

    def test_zero_gain_and_uniform_ablation(self):
        net = dict(self.net, gain=np.zeros((4, 3)))
        args = self.args([4, 1])
        current = spin.forecast(net, *args)
        previous = spin.prior.forecast(net['prior'], *args)
        for row, reference in zip(current, previous, strict=True):
            for value, expected in zip(row, reference, strict=True):
                np.testing.assert_allclose(value, expected, atol=1.e-12, rtol=0.)
        control = spin.uniform(self.net)
        np.testing.assert_array_equal(control['gain'][:, 2], 0.)
        np.testing.assert_array_equal(control['rare'], 0.)
        np.testing.assert_array_equal(control['gain'], self.net['uniform_gain'])

    def test_labels_never_enter_features(self):
        from regain_lab.spin_fit import prepare
        d = {k:v[:16] for k,v in self.data.items()}
        truth = d['actual'].copy()
        truth[:, :, 0, 3:] = [0., 0., 1., 0.]
        a = prepare(d, self.net['prior'])
        b = prepare(dict(d, actual=truth), self.net['prior'])
        for key in ('x', 'attention', 'q', 'threshold', 'score'):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertGreater(np.max(abs(a['error']-b['error'])), 1.)

    def test_layout_and_horizon_balance_and_forbidden_sources(self):
        from regain_lab.spin_fit import weights
        keys = ['belief/low/004', 'belief/low/004', 'steady/high/011', 'choice/low/003']
        valid = np.arange(4)<np.array([4, 1, 2, 1])[:, None]
        vote = np.zeros(valid.shape)
        vote[valid] = weights(valid, keys)
        np.testing.assert_allclose(vote.sum(0), vote.sum(0).mean())
        self.assertEqual(vote[0, 0]+vote[1, 0], vote[2, 0])
        for k in ('evidence', 'carry', 'pulse', 'regain', 'unknown'):
            with self.assertRaises(ValueError):
                weights(valid, [k+'/west/001', *keys[1:]])
        with self.assertRaises(ValueError):
            weights(valid & (np.arange(4)<3), keys)

    def test_reject_changed_checkpoint_or_bad_queue(self):
        with np.load(spin.DIR/'weights.npz', allow_pickle=False) as z:
            data = dict(z)
        with TemporaryDirectory() as folder:
            file = Path(folder)/'bad.npz'
            for change in [dict(rare=np.full(spin.WIDTH, np.nan)), dict(parent='changed'),
                           dict(scale=np.zeros(spin.WIDTH)), dict(gain=np.ones(3)),
                           dict(uniform_gain=np.full((4, 3), .25)), dict(gain=np.ones((4, 3))),
                           dict(endpoint=np.ones(spin.WIDTH+1))]:
                np.savez(file, **dict(data, **change))
                with self.assertRaises(ValueError):
                    spin.load(file)
        with self.assertRaises(ValueError):
            spin.forecast(self.net, *self.args([0]))
        self.assertEqual(spin.forecast(self.net, *self.args([])), [])

    def test_rollout_requires_all_three_paired_controllers(self):
        from regain_lab import robot
        from regain_lab.spin_rollout import verify_cases
        cases = [dict(split=s, case=i, **dict.fromkeys(robot.TRIO))
                 for s in robot.FAMILIES for i in range(robot.BLOCKS['paired'][1])]
        verify_cases(dict(cases=cases))
        del cases[-1]['v172']
        with self.assertRaises(ValueError):
            verify_cases(dict(cases=cases))
        with self.assertRaises(ValueError):
            verify_cases(dict(cases=cases[:-1]+[cases[0]]))
