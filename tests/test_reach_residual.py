"""V35 archived execution splits, forecast causality, bounded updates and selection."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from reach_lab import residual as net
from reach_lab import residual_audit as audit
from reach_lab import residual_data as data
from reach_lab import residual_train as train


def inputs():
    rng = np.random.default_rng(546)
    w = {k: rng.normal(size=shape) for k, shape in net.SHAPES.items()}
    w['gate'] = np.array(.75)
    obs = np.zeros((3, 7))
    obs[:, 0] = [.4, .52, .58]
    obs[:, 2] = .116
    obs[:, 6] = 1.
    raw = np.tile(obs, (2, 5, 2, 1, 1))
    raw[:, :, 0, 0, 0] += .04
    raw[:, :, 1, 0, 0] += .085
    raw[:, :, 1, 1, 1] += .02
    cmd = np.tile([.32, .003, .39, .007, .45], (2, 2, 1))
    cmd[:, 1, [0, 2]] += .04
    return w, obs, cmd, raw


class CorrectionTests(unittest.TestCase):
    def test_bound_yaw_normalization_and_untouched_stationary_body(self):
        w, s, u, r = inputs()
        before = r.copy()
        y = net.correct(w, s, None, None, u, r)
        np.testing.assert_array_equal(before, r)
        np.testing.assert_array_equal(y[..., 2, :], r[..., 2, :])
        np.testing.assert_allclose(np.linalg.norm(y[..., 3:], axis=-1), 1., atol=1.e-12)
        np.testing.assert_array_equal(y[..., 2], r[..., 2])
        self.assertGreater(np.abs(y-r).max(), .0001)
        self.assertLessEqual(np.abs(y[..., :2]-r[..., :2]).max(), .00450001)
        self.assertLessEqual(np.abs(net.wrap(net.yaw(y)-net.yaw(r))).max(), np.deg2rad(4.50001))

    def test_no_innovation_for_out_of_support_and_zero_gate(self):
        w, s, u, r = inputs()
        np.testing.assert_array_equal(net.correct(dict(w, gate=0.), s, None, None, u, r), r)
        u[..., 2] = u[..., 0]
        np.testing.assert_array_equal(net.correct(w, s, None, None, u, r), r)
        u[..., 2] = u[..., 0]-.09
        np.testing.assert_array_equal(net.correct(w, s, None, None, u, r), r)

    def test_no_future_or_cross_scenario_feature_leakage(self):
        w, s, u, r = inputs()
        result = net.correct(w, s, None, None, u, r)
        one = net.correct(w, s, None, None, u[:, :1], r[:, :, :1])
        np.testing.assert_allclose(one, result[:, :, :1], atol=1.e-14)
        r[1, :, 1, :, :2] += [.04, .02]
        r[0, 2:, :, :, :2] += [.03, .01]
        changed = net.correct(w, s, s+1., [0., 0.], u, r)
        np.testing.assert_array_equal(result[1, :, 0], changed[1, :, 0])
        np.testing.assert_array_equal(result[0, :2], changed[0, :2])

    def test_recursive_path_requires_no_second_observation_or_truth(self):
        w, s, u, r = inputs()
        obs = np.tile(s, (2, 4, 1, 1))
        pair = np.concatenate((r[:, 0], r[:, 0, 1:]), axis=1)
        y = train.forecast(w, (obs, u, None, pair, None))
        obs[:, 2, :, :2] += .10
        altered = train.forecast(w, (obs, u, None, pair, np.full_like(pair, np.nan)))
        np.testing.assert_array_equal(y[:, :2], altered[:, :2])
        expected = net.correct(w, s, None, None, u, r)[:, 0]
        np.testing.assert_allclose(y[:, :2], expected, atol=1.e-14)

    def test_bad_inputs_and_checkpoint(self):
        w, s, u, r = inputs()
        for cmd, raw in [(u, r[:, :, :1]), (u, r*np.nan), (u[:1], r), (u*0., r)]:
            with self.assertRaises(ValueError):
                net.correct(w, s, None, None, cmd, raw)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'invalid.npz'
            for bad in (dict(w, gate=.1), dict(w, w=np.zeros((2, 4))), dict(w, c=w['c']*np.nan)):
                np.savez(file, **bad)
                with self.assertRaises(ValueError):
                    net.load(file)


class ProtocolTests(unittest.TestCase):
    def test_grouped_by_layout_and_balanced_sides(self):
        for level, test in [('low', 5), ('high', 4)]:
            self.assertEqual(data.split(level, test), 'test')
            self.assertEqual(data.split(level, 9-test), 'validation')
            for case in range(4):
                self.assertEqual(data.split(level, case), 'train')
        with self.assertRaises(ValueError):
            data.split('dev', 4)

    def test_continuation_keeps_issued_controls_and_initial_belief(self):
        from unittest.mock import Mock, patch
        _, s, u, r = inputs()
        observed = np.tile(s, (4, 1, 1))
        commands = np.concatenate((u[0, :1], u[0]))
        solver = Mock()
        stats = dict(ticks=120, unconverged=0, peak_residual=.000001)
        solver.predict.side_effect = [(r[:1, :1], stats), (r[:1, :1, 1:], stats)]
        with patch.object(data, 'update', side_effect=[(1, None), (2, None)]), \
                patch.object(data, '_points', side_effect=[np.array([1]), np.array([2])]):
            raw, _ = data.paired(solver, [], {}, observed, commands, [1., 2., 3.])
        a, b = solver.predict.call_args_list
        np.testing.assert_array_equal(a.args[1], commands[None, 1:])
        np.testing.assert_array_equal(b.args[1], commands[None, 2:])
        self.assertEqual(a.args[3][0], 1)
        self.assertEqual(b.args[3][0], 2)
        np.testing.assert_array_equal(raw[:2], r[0, 0])

    def test_identity_is_available_at_validation(self):
        trace = dict(selected=0, gate=0., score=1., steps=train.STEPS,
                     history=[dict(step=i, loss=.1, validation=[1., 1., 2., 3., 4.])
                              for i in range(100, train.STEPS+1, 100)])
        audit.selection(trace, 1.)
        trace['selected'] = 100
        with self.assertRaises(ValueError):
            audit.selection(trace, 1.)

    def test_cluster_bootstrap_includes_all_policies(self):
        groups = ['robot/low/5', 'followup/high/4']
        x = np.ones((6, 2, 5))
        x[:4] = 2.
        rows = audit.paired({'native': x, 'control': x, 'rollout': x*0}, groups)
        r = rows['native_minus_rollout']['single']['target_mm']
        self.assertAlmostEqual(r['mean'], 10./6.)
        self.assertEqual(r['ci95'], [1., 2.])
        with self.assertRaises(ValueError):
            audit.paired({'native': x, 'control': x, 'rollout': x*0}, groups[:1])


if __name__ == '__main__':
    unittest.main()
