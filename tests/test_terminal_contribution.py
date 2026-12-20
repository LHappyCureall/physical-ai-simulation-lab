"""Fixed-pool interventions on synthetic V56 decisions. No simulator or trial files."""
import unittest

import numpy as np

from terminal_lab import contribution as c


def candidate(prefix, *, base=.010, pose=0., risk=0., feasible=True):
    original = np.zeros((3, 7))
    original[:, 6] = 1.
    original[0, 0] = .05
    path = original.copy()
    path[0, 0] += pose/.92
    return dict(commands=[[prefix, 0., .02, .01, .45]], base_pose=original.tolist(),
                body=0, path=[path.tolist()], feasible=feasible, base_cost_m=base,
                raw_peaks_mm=[[18.]]*5, correction=[pose/.92, 0., 0.],
                event_p=[1.-risk/.007, 0., risk/.007],
                onset_cost_m=risk, cost_m=base+pose+risk)


def plan(rows, selected):
    before = 0 if selected is not None else None
    cmd = rows[selected]['commands'] if selected is not None else []
    changed = selected is not None and cmd[0] != rows[0]['commands'][0]
    log = dict(mode='full', joint=True, before=before, changed=changed, reranked=before != selected)
    return dict(commands=cmd, cost_m=rows[selected]['cost_m'] if cmd else None,
                horizon=dict(finalists=rows, selected=selected, learning=log))


class Attribution(unittest.TestCase):
    def test_each_interaction_and_veto(self):
        seen = []
        for pose, risk, pick, label in ((.002, .0035, 1, 'both_needed'), (.005, .006, 1, 'either_suffices'),
                                         (0., .006, 1, 'onset_only'), (.005, 0., 1, 'pose_only'),
                                         (-.003, .006, 0, 'cancelled'), (0., 0., 0, 'stable')):
            pool = [candidate(.1, pose=pose, risk=risk), candidate(.2, base=.014),
                    candidate(.3, base=-.2, feasible=False)]
            item = c.decision(plan(pool, pick), np.zeros(2), 2)
            self.assertEqual(item['feasible'], 2)
            self.assertEqual(item['distinct_commands'], 2)
            self.assertEqual(c.summary([dict(decisions=[item])])['interactions'][label], 1)
            seen.append(item)
        total = c.summary([dict(decisions=seen)])
        self.assertEqual(total['contrasts']['combined']['command'], 4)
        self.assertEqual(total['contrasts']['combined']['layouts'], 1)
        self.assertEqual(total['contrasts']['onset_given_pose']['command'], 2)
        self.assertEqual(total['contrasts']['pose_given_onset']['command'], 3)
        self.assertAlmostEqual(seen[0]['margin_mm'], 1.5)
        self.assertAlmostEqual(seen[0]['contrasts']['onset_given_pose']['before_gap_mm'], 2.)

    def test_same_executed_prefix_and_tie_order(self):
        pool = [candidate(.1, risk=.006), candidate(.1, base=.014), candidate(.2, base=.014)]
        row = c.decision(plan(pool, 1), np.zeros(2), 2)
        self.assertEqual(row['winners']['full'], 1)
        self.assertTrue(row['contrasts']['combined']['queue'])
        self.assertFalse(row['contrasts']['combined']['command'])
        self.assertEqual(row['margin_mm'], 0.)
        self.assertIsNone(c.decision(plan([candidate(.1, feasible=False)], None), np.zeros(2), 2))

    def test_inverse_yaw_and_prefix_only_peak(self):
        item = candidate(.1)
        item['commands'].append([.1, .02, .1, .02, .42])
        item['path'].append(np.array(item['base_pose']).tolist())
        item['path'][0][0][0] += .003
        item['path'][1][0][:2] = [.053, .020]
        item['correction'] = [.003, 0., np.pi/2]
        item['raw_peaks_mm'] = [[6., 20.]]*5
        item['event_p'] = [0., 1., 0.]
        change = .92*(np.hypot(.053, .020)-.070)
        item['onset_cost_m'] = .00038
        item['cost_m'] = .010+change+.00038
        expected = [.010, .010+change, .01038, .01038+change]
        np.testing.assert_allclose(c.cost_terms(item, np.zeros(2), 2), expected, atol=1.e-12)

    def test_invalid_cost_or_policy_is_rejected(self):
        for field in ('onset_cost_m', 'cost_m', 'base_cost_m'):
            item = candidate(.1, risk=.005)
            item[field] += .00001
            with self.assertRaises(ValueError):
                c.cost_terms(item, np.zeros(2), 2)
        for code in (1, 2):
            moved = candidate(.01, risk=.001)
            moved['body'] = code
            with self.assertRaises(ValueError):
                c.cost_terms(moved, np.zeros(2), 2)
        with self.assertRaises(ValueError):
            c.decision(plan([candidate(.1), candidate(.2, base=.020)], 1), np.zeros(2), 2)


if __name__ == '__main__':
    unittest.main()
