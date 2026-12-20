"""V71 selection, physical restart commands and discounted outcomes."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

from cycle_lab import branch,branch_score
from pose_lab.audit import read


ROOT = Path(__file__).resolve().parents[1]/'reference/cycle/branches'


class CycleBranchTest(unittest.TestCase):
    def test_all_development_failures_and_balanced_order(self):
        self.assertEqual(branch_score.eligible(),branch.DESIGN)
        self.assertEqual(sum(map(len,branch.DESIGN.values())),16)
        for split in branch.DESIGN:
            cases = branch.schedule(split)['cases']
            self.assertEqual(cases,read(ROOT/split/'schedule.json')['cases'])
            for index,item in enumerate(cases):
                self.assertLess(item['case'],22)
                self.assertEqual(item['fork_index'],3)
                self.assertEqual(item['order'],list(branch.MODES[::1 if index%2==0 else -1]))

    def test_angular_lateral_and_length_contrast(self):
        def row(u):
            return dict(commands=[u],value=.1,reach=.3,peak_mm=18.)
        baseline = row([.35,0.,.40,0.,.4])
        other = row([.35,.018,.35,.098,.4])
        result = branch.variation(baseline,other)
        self.assertAlmostEqual(result['angle_deg'],90.)
        self.assertAlmostEqual(result['lateral_mm'],18.)
        self.assertAlmostEqual(result['length_change_mm'],30.)
        self.assertAlmostEqual(result['contrast'],1.)
        self.assertAlmostEqual(result['score'],.1+.25*.3+.20-.015*2)
        with self.assertRaises(ValueError):
            branch.variation(baseline,row([.35,.018,.35,.018,.4]))

    def test_reward_geometry_and_feasibility_control_choice(self):
        def row(y,reach,*,value=0.,cost=.1,valid=True,peak=16.):
            return dict(commands=[[.35,y,.42,y,.4]],reach=reach,feasible=valid,peak_mm=peak,
                        cost_m=cost,value=value)
        pool = [row(0.,.5),row(.01,1.,valid=False),row(.02,.8,peak=20.001),row(0.,1.)]
        p = dict(commands=pool[0]['commands'],horizon=dict(finalists=pool,selected=0))
        self.assertIsNone(branch.choose(p))
        pool.extend([row(.001,.4),row(.018,.3)])
        self.assertEqual(branch.choose(p),5)
        pool[4]['value'] = .1
        self.assertEqual(branch.choose(p),4)
        pool[4]['peak_mm'] = 20.
        self.assertEqual(branch.choose(p),5)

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
        branch_score.compare(actual,read(ROOT/'returns.json'),'V71 outcomes')
        score = read(ROOT/'scores.json')['cases']
        self.assertEqual(len(actual['cases']),16)
        for q,r in zip(actual['cases'],score):
            self.assertEqual((q['split'],q['case']),(r['split'],r['case']))
            self.assertAlmostEqual(q['return_gain'],q['alternative']['realized']-q['factual']['realized'])
            for m in branch.MODES:
                self.assertEqual(q[m]['final_push'],r[m]['live_strokes']==2)
                self.assertEqual(q[m]['success'],r[m]['joint'])
                self.assertEqual(q[m]['breach'],r[m]['peak_mm']>20.)


if __name__=='__main__':
    unittest.main()
