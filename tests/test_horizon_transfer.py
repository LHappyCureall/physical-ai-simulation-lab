"""Checks for the same-action transfer comparison between V39 and V40."""
import unittest

import numpy as np

from horizon_lab import critic
from horizon_lab import critic_transfer as transfer


def logged_action():
    s = np.zeros((3, 7))
    s[:, 0] = [.45, .58, .60]
    s[:, 1] = [0., .06, -.08]
    s[:, 2] = .116
    s[:, 6] = 1.
    goal = np.array([.57, .01])
    cmd = np.array([.37, .0, .485, .01, .42])
    history = [(s, cmd, s, .08)]
    queues = np.tile(cmd, (1, 3, 1))
    paths = np.tile(s, (1, 5, 3, 1, 1))
    paths[0, 0, 0, 1, 0] += .012
    models = transfer.frozen(transfer.MODEL.parent)
    q, risk = critic.infer(models['weights'], s, s, goal, 4, queues, paths, history)
    selected = dict(commands=queues[0].tolist(), path=paths[0, 0].tolist(), body=0,
                    feasible=True, q=float(q[0]), risk=float(risk[0]))
    trace = dict(q=selected['q'], risk=selected['risk'], body=0, selected=0,
                 finalists=[selected], route='detour')
    plan = dict(commands=selected['commands'], predicted=selected['path'], horizon=trace)
    return (models, s, s, goal, history), plan


class TestTransfer(unittest.TestCase):
    def test_only_central_first_prediction_is_needed(self):
        inputs, plan = logged_action()
        observed = transfer.decision(*inputs, plan)
        self.assertAlmostEqual(observed['forecast_drift_mm'], 12., places=5)
        plan['predicted'][1][0][0] = -.3
        plan['commands'][2][0] = -.4
        self.assertEqual(observed, transfer.decision(*inputs, plan))

    def test_rejects_unapplied_queues_and_changed_scores(self):
        inputs, plan = logged_action()
        trace = plan['horizon']
        trace['selected'] = None
        with self.assertRaises(ValueError):
            transfer.decision(*inputs, plan)
        trace['selected'] = 0
        trace['risk'] += .03
        with self.assertRaises(ValueError):
            transfer.decision(*inputs, plan)
        trace['finalists'][0]['risk'] = trace['risk']
        with self.assertRaises(AssertionError):
            transfer.decision(*inputs, plan)

    def test_whole_layout_and_action_weighting_are_distinct(self):
        rows = [dict(layout=i, breach=False, no_event=dict(risk=1-i), weights=dict(risk=i))
                for i in (0, 0, 0, 1)]
        result = transfer.paired(rows)
        self.assertEqual(result['layouts'], 2)
        self.assertEqual(result['layout_weighted']['reduction'], 0.)
        self.assertEqual(result['action_weighted']['reduction'], .5)
        self.assertEqual(result['layout_weighted']['ci95'], [-1., 1.])

    def test_empty_contact_strata_keep_zero_denominator(self):
        strata = transfer.strata([], target=True)
        self.assertEqual(strata['consecutive']['actions'], 0)
        self.assertIsNone(strata['no_contact']['weights']['brier'])
        self.assertIsNone(strata['obstacle']['layout_weighted'])

    def test_source_holdout_reproduces_original_layout_and_risk_counts(self):
        folder = transfer.MODEL.parent
        source = transfer.source(transfer.frozen(folder), folder)
        summary = source['overall']
        self.assertEqual((summary['layouts'], summary['actions'], summary['contacts']), (12, 63, 50))
        self.assertEqual(summary['weights']['breaches'], 14)
        counts = source['strata']
        self.assertEqual(sum(counts[k]['actions'] for k in counts if k.startswith('forecast_')), 63)
        self.assertEqual(summary['actions'], counts['remaining_1_2']['actions']+
                         counts['remaining_3_4']['actions'])


if __name__ == '__main__':
    unittest.main()
