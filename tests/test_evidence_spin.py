"""V163. Causality, visual memory, signed residuals and release boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from choice_lab.spin_windows import checked, DIR
from evidence_lab import spin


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
            self.assertAlmostEqual(detail['prob'], row[3][0])
            self.assertAlmostEqual(detail['radius'], row[2][0])

    def test_v159_ablation_and_unchanged_other_bodies(self):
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
        from evidence_lab.spin_fit import INPUTS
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
        rng = np.random.default_rng(163)
        x = rng.normal(size=(11, 4, spin.ANGLE))
        p = rng.random(x.shape[:2])
        correction = spin.residual(self.net, x, p)
        np.testing.assert_allclose(spin.residual(self.net, -x, p), -correction, atol=1.e-12)
        self.assertLessEqual(np.max(abs(correction)), 12.)

    def test_release_masks_exclude_padding_and_held_out(self):
        from evidence_lab.spin_fit import masks
        d = dict(key=np.array(['repeat/low/000', 'belief/east/012', 'steady/high/011', 'steady/high/011']),
                 h=np.array([1, 3, 4, 2]))
        groups = masks(d)
        np.testing.assert_array_equal(sum(groups.values()), np.arange(4) < d['h'][:, None])
        np.testing.assert_array_equal(groups['fit'][:, 0], [1, 0, 0, 0])
        np.testing.assert_array_equal(groups['adapt'][:, 0], [0, 1, 0, 0])
        np.testing.assert_array_equal(groups['tune'][:, 0], [0, 0, 1, 1])
        for name in ('choice/east/013', 'evidence/high/015'):
            with self.assertRaises(ValueError):
                masks(dict(key=[name], h=np.array([4])))

    def test_reject_invalid_checkpoint_and_queue(self):
        with np.load(spin.DIR/'weights.npz', allow_pickle=False) as z:
            data = dict(z)
        with TemporaryDirectory() as folder:
            file = Path(folder)/'bad.npz'
            for change in [dict(threshold=np.nan), dict(parent='changed'), dict(gain=1.5),
                           dict(scale=np.zeros(spin.ANGLE)), dict(hazard=np.zeros(3))]:
                np.savez(file, **dict(data, **change))
                with self.assertRaises(ValueError):
                    spin.load(file)
        with self.assertRaises(ValueError):
            spin.forecast(self.net, *self.args([0]))
        self.assertEqual(spin.forecast(self.net, *self.args([])), [])
