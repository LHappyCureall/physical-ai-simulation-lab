"""V61 stress selection, first-push execution controls and paired metrics."""
import unittest

import numpy as np

from budget_lab import planner,robot
from clearance_lab import stress,stress_audit as score
from pose_lab.audit import read
from unified_lab.arm_score import _scan


class StressTest(unittest.TestCase):
    def test_schedule_exhausts_all_historical_descent_contacts_and_balances_order(self):
        chosen = score.selection()
        self.assertEqual(len(chosen),8)
        self.assertEqual([sum(s==group for s,_ in chosen) for group in robot.FAMILIES],[1,2,5,0])
        scheduled = [(s,i,m) for s in stress.CASES for i,m in stress.schedule(s)]
        self.assertEqual(len(scheduled),16)
        for j,(s,i) in enumerate(chosen):
            self.assertEqual(scheduled[2*j:2*j+2],
                             [(s,i,stress.MODES[j%2]),(s,i,stress.MODES[1-j%2])])

    def test_first_stroke_only(self):
        for remaining,mode,history in [(5,'plain',[]),(1,'plain',[1]),(1,'v46',[])]:
            with self.assertRaises(ValueError):
                stress.plan(None,None,remaining,None,None,mode,history)

    def test_old_openers_replay_and_change_under_guard(self):
        models = planner.load_models()
        for s,ids in stress.CASES.items():
            folder = robot.ROOT/'paired'/s
            cells = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
            for i in ids:
                with np.load(folder/f'full-{i:03d}.npz',allow_pickle=False) as z:
                    pose,goal = z['observed'][0],z['goal']
                    plain,guarded = [stress.plan(pose,goal,1,models,cells,m,[]) for m in stress.MODES]
                    np.testing.assert_allclose(plain['commands'],z['actions'][:1],atol=1.e-6,rtol=0.)
                self.assertEqual(guarded['clearance']['original'],plain['commands'][0])
                self.assertTrue(guarded['clearance']['modified'])
                self.assertGreaterEqual(guarded['clearance']['after_mm'],8.)
                self.assertNotEqual(guarded['commands'],plain['commands'])

    def test_equal_resets_and_signed_progress(self):
        reset = dict(state=np.zeros((3,13)),q=np.zeros(9),tcp=np.zeros(3))
        reset['state'][:,6] = 1.
        reset['observed'] = reset['state'][:,:7].copy()
        self.assertEqual(score.verify_reset(reset,reset)['max_mm'],0.)
        with self.assertRaises(ValueError):
            score.verify_reset(reset,dict(reset,tcp=np.array([0.,0.,.001])))
        states = np.zeros((3,3,13))
        states[1,2,0] = .03
        states[-1,0,1] = .04
        result = score.progress(dict(state=states,goal=np.array([.03,0.])))
        self.assertAlmostEqual(result['progress_mm'],-20.)
        self.assertAlmostEqual(result['peak_neighbor_mm'],30.)

    def test_refusal_is_never_a_prevented_contact(self):
        row = dict(issued=True,modified=False,early=True,descent=True,target_contact=True,
                   push_contact=False,neighbor_contact=False,shift_mm=0.,command_mm=1.,min_mm=-1.,
                   near_mm=-1.,target_Ns=11.,peak_neighbor_mm=0.,progress_mm=-2.)
        report = score.summary([dict(reset=dict(max_mm=0.),plain=row,guarded=dict(issued=False))])
        self.assertEqual(report['paired_issued'],0)
        self.assertEqual(report['earlier_contact_avoided'],0)
        self.assertIsNone(report['median_progress_gain_mm'])


if __name__=='__main__':
    unittest.main()
