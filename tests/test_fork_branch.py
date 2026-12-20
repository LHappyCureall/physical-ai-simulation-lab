"""V65 selection, physical restart commands and discounted outcomes."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

from fork_lab import branch,branch_score
from pose_lab.audit import read


ROOT = Path(__file__).resolve().parents[1]/'reference/fork/branches'


class ForkTest(unittest.TestCase):
    def test_all_development_failures_and_balanced_order(self):
        self.assertEqual(branch_score.eligible(),branch.DESIGN)
        self.assertEqual(sum(map(len,branch.DESIGN.values())),13)
        for split in branch.DESIGN:
            cases = branch.schedule(split)['cases']
            self.assertEqual(cases,read(ROOT/split/'schedule.json')['cases'])
            for index,item in enumerate(cases):
                self.assertLess(item['case'],22)
                self.assertEqual(item['fork_index'],3)
                self.assertEqual(item['order'],list(branch.MODES[::1 if index%2==0 else -1]))

    def test_first_action_uniqueness_and_feasibility(self):
        def option(cmd,reach,*,value=0.,cost=.1,valid=True,peak=20.):
            return dict(commands=[cmd],reach=reach,feasible=valid,peak_mm=peak,
                        cost_m=cost,value=value)
        pool = [option('same',.5),option('other',1.,valid=False),option('other',.8,peak=20.001)]
        p = dict(commands=['same'],horizon=dict(finalists=pool))
        self.assertIsNone(branch.choose(p))
        pool.extend([option('a',.03),option('b',.04),option('c',.04,value=.1),
                     option('d',.04,value=.1,cost=.01)])
        self.assertEqual(branch.choose(p),6)

    def test_override_preserves_archive_and_forces_correct_action(self):
        for s in branch.DESIGN:
            for spec in branch.schedule(s)['cases']:
                stem = branch.source(s,spec['case'])
                p = read(stem.with_suffix('.json'))['plans'][3]
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                    pose,goal = z['observed'][3],z['goal']
                before = deepcopy(p)
                self.assertEqual(branch.intervene(p,'factual',spec,pose,goal),before)
                alt = branch.intervene(p,'alternative',spec,pose,goal)
                self.assertEqual(p,before)
                self.assertNotEqual(p['commands'][0],alt['commands'][0])
                choice = alt['horizon']['finalists'][spec['alternative']]
                self.assertEqual(alt['commands'],choice['commands'])
                self.assertEqual(alt['predicted'],choice['path'])
                self.assertEqual(alt['horizon']['route']=='move',bool(choice['body']))
                with self.assertRaises(ValueError):
                    branch.intervene(p,'alternative',dict(spec,alternative=spec['selected']),pose,goal)

    def test_discounted_labels_share_the_physical_outcome(self):
        actual = branch_score.outcomes(ROOT)
        branch_score.compare(actual,read(ROOT/'returns.json'),'V65 outcomes')
        score = read(ROOT/'scores.json')['cases']
        self.assertEqual(len(actual['cases']),13)
        for q,r in zip(actual['cases'],score):
            self.assertEqual((q['split'],q['case']),(r['split'],r['case']))
            self.assertAlmostEqual(q['return_gain'],q['alternative']['realized']-q['factual']['realized'])
            for m in branch.MODES:
                self.assertEqual(q[m]['final_push'],r[m]['live_strokes']==2)
                self.assertEqual(q[m]['success'],r[m]['joint'])
                self.assertEqual(q[m]['breach'],r[m]['peak_mm']>20.)


if __name__=='__main__':
    unittest.main()
