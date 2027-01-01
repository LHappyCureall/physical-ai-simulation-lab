"""V167. Real-time memory, command causality and release boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from choice_lab.spin_windows import checked, DIR
from carry_lab import spin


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
            self.assertEqual(detail['refresh_requested'], detail['refresh_score'] >= self.net['threshold'])
            for k in ('memory_risk','memory_support','memory_shift_deg'):
                self.assertAlmostEqual(detail[k], direct[0][k], places=8)
                self.assertAlmostEqual(detail[k], details[-1][k], places=8)
            self.assertAlmostEqual(detail['prob'], row[3][0])
            self.assertAlmostEqual(detail['radius'], row[2][0])

    def test_zero_gain_and_no_event_vote(self):
        args = self.args([4, 1])
        previous = spin.prior.forecast(self.net['prior'], *args)
        net = dict(self.net, rare=0., regular=0., mix=0.)
        current = spin.forecast(net, *args)
        for row, reference in zip(current, previous, strict=True):
            for value, expected in zip(row, reference, strict=True):
                np.testing.assert_allclose(value, expected, atol=1.e-12, rtol=0.)

    def test_v163_ablation_and_unchanged_other_bodies(self):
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

    def test_history_padding_is_inert_and_visible_input_matters(self):
        from carry_lab.spin_fit import INPUTS
        d = self.data
        s = spin.signals(self.net['prior'], *(d[k][:20] for k in INPUTS))
        o = spin.observe(*(d[k][:20] for k in spin.PAST), d['props'][:20])
        p = spin.prior.predict(self.net['prior'], s, o)
        standard = spin.predict(self.net, s, o, parent=p)
        padded = dict(o, eye=np.where(o['mask'][..., None], o['eye'], 1.e6))
        predict = spin.predict(self.net, s, padded, parent=p)
        blind = spin.predict(self.net, s, dict(o, mask=np.zeros_like(o['mask'])), parent=p)
        for key in ('refresh_score', 'correction'):
            np.testing.assert_array_equal(standard[key], predict[key])
            self.assertGreater(np.max(abs(standard[key]-blind[key])), 1.e-6)

    def test_mirror_and_bounded_shift(self):
        rng = np.random.default_rng(167)
        x = rng.normal(size=(7, 4, spin.WIDTH))*self.net['scale']+self.net['center']
        p = rng.random(x.shape[:2])
        a,b = (spin.retrieve(self.net, q) for q in (x, x*spin.SIGN))
        risk, shift = spin.update(self.net, a, p)
        mirrored, turn = spin.update(self.net, b, p)
        np.testing.assert_allclose(risk, mirrored, atol=1.e-12)
        np.testing.assert_allclose(shift, -turn, atol=1.e-12)
        self.assertLessEqual(np.max(abs(turn)), spin.CLIP)
        self.assertTrue(np.all((risk >= 0.) & (risk <= 1.)))

    def test_release_boundaries_and_layout_weights(self):
        from carry_lab.spin_fit import store
        keys = np.array(['belief/low/004', 'belief/low/004', 'steady/high/011'])
        shape = (3, 4)
        valid = np.arange(4)<np.array([4, 1, 2])[:, None]
        x = np.zeros(shape+(spin.WIDTH,))
        x[~valid] = np.nan
        d = dict(valid=valid, x=x, residual=np.where(valid, 90., np.nan), event=valid)
        net = store(d, keys)
        self.assertTrue(np.isfinite(net['bank']).all())
        np.testing.assert_array_equal(net['residual'], np.full(7, spin.CLIP))
        np.testing.assert_array_equal(net['weight'], [.5,1.,1.,1.,.5,1.,1.])
        for k in ('choice/east/004', 'evidence/west/001', 'carry/low/008'):
            with self.assertRaises(ValueError):
                store(d, [k, *keys[1:]])

    def test_event_labels_control_only_the_event_readout(self):
        query = (self.net['bank'][:16, None]*self.net['scale'])+self.net['center']
        current = spin.retrieve(self.net, query)
        empty = spin.retrieve(dict(self.net, event=np.zeros_like(self.net['event'])), query)
        np.testing.assert_allclose(empty['base'], current['base']+current['extreme'])
        self.assertTrue(np.any(current['memory_risk'] > 0.))
        self.assertTrue(np.any(abs(current['extreme']) > 1.e-4))
        np.testing.assert_array_equal(empty['extreme'], 0.)
        np.testing.assert_array_equal(empty['memory_risk'], 0.)

    def test_reject_invalid_checkpoint_and_queue(self):
        with np.load(spin.DIR/'weights.npz', allow_pickle=False) as z:
            data = dict(z)
        with TemporaryDirectory() as folder:
            file = Path(folder)/'bad.npz'
            for change in [dict(threshold=np.nan), dict(parent='changed'), dict(mix=1.5),
                           dict(scale=np.zeros(spin.WIDTH)), dict(weight=np.zeros_like(data['weight'])),
                           dict(norm=data['norm']+1.), dict(center=np.ones(spin.WIDTH)),
                           dict(rare=10.), dict(event=np.zeros_like(data['event']))]:
                np.savez(file, **dict(data, **change))
                with self.assertRaises(ValueError):
                    spin.load(file)
        with self.assertRaises(ValueError):
            spin.forecast(self.net, *self.args([0]))
        self.assertEqual(spin.forecast(self.net, *self.args([])), [])
