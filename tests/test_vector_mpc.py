"""Contact exploration, GPU screen and independent schedule invariants."""
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


class Queries(TestCase):
    def test_uncertainty_without_outcome(self):
        from vector_lab.explore import query
        rows = [dict(body=i==3,cost_m=i*.001,peak_mm=10.,feasible=True,
                     commands=[[.4,.01*i,.5,.0,.4]]) for i in range(4)]
        rows[3]['peak_mm'] = 20.1
        plan = dict(commands=rows[0]['commands'],horizon=dict(
            finalists=rows,selected=0,tandem=dict(rows=[dict(forecast=[p]) for p in [.9,.98,.5,.5]])))
        self.assertEqual(query(plan)[1:3],(0,2))
        rows[2]['feasible'] = False
        self.assertEqual(query(plan)[2],1)
        rows[1]['commands'] = rows[0]['commands']
        self.assertIsNone(query(plan))

    def test_interventions_exclude_previous_checks(self):
        from vector_lab import explore
        from pose_lab.audit import read
        for split in explore.DESIGN:
            used = read(explore.robot.ROOT/'forks'/split/'schedule.json')['cases']
            cases = explore.schedule(split)['cases']
            ids = {r['case'] for r in cases}
            self.assertEqual(len(ids),6)
            self.assertTrue(ids<=set(range(22))-{r['case'] for r in used})
            self.assertEqual(sum(r['order'][0]=='alternative' for r in cases),3)

    def test_fixed_budget_preserves_adaptive_camera(self):
        from passage_lab import servo
        h = dict(stage='align',selected=0,body=0,finalists=[dict(raw_peaks_mm=[[5.,6.]])])
        p = dict(commands=[[.4,0.,.5,0.,.4]],horizon=h,sigma_mm=1.)
        self.assertIs(servo.select('fixed',1,p),servo.Feedback)
        h['vector'] = dict(mode='fixed')
        self.assertIs(servo.select('fixed',1,p),servo.Sparse)
        self.assertIs(servo.select('fixed',1,p),servo.select('full',1,p))

    def test_disjoint_reset_streams(self):
        from vector_lab.robot import independence
        counts = independence()
        self.assertEqual((counts['v104_gate'],counts['v104']),(12,120))


@skipIf(torch is None,'Requires PyTorch')
class Prescreen(TestCase):
    @classmethod
    def setUpClass(cls):
        from vector_lab import sweep
        from reach_lab.contact import frame
        cls.sweep = sweep
        pose = np.zeros((3,7))
        pose[:,6] = 1.
        pose[:,:2] = [[.44,0.],[.56,.08],[.61,-.10]]
        geometry = frame(pose,[np.zeros((1,2))]*3)
        moves = np.array([[.37,y,.50,y,.44] for y in [-.006,0.,.006]])
        cls.inputs = (pose,pose,np.array([.53,0.]),geometry,.32,moves,np.zeros(3,int))

    def test_opposite_levers_and_lanes(self):
        pred = self.sweep.Sweep('cpu').rollout(*self.inputs)
        np.testing.assert_allclose(pred[0,:3],pred[2,:3],atol=1.e-12)
        self.assertGreater(pred[0,3],0.)
        self.assertAlmostEqual(pred[2,3],-pred[0,3])
        self.assertEqual(pred[1,3],0.)
        self.assertTrue((pred[:,1]>0.).all())

    def test_no_contact(self):
        inputs = list(self.inputs)
        inputs[-2] = inputs[-2].copy()
        inputs[-2][:,2] = .39
        with self.assertRaises(ValueError):
            self.sweep.Sweep('cpu').rollout(*inputs)

    def test_adaptive_priority_and_cap(self):
        n = 81
        p = np.zeros((n,4))
        p[:,0] = np.arange(n)*.001
        args = (p,np.zeros(n,int),np.arange(n)>=61,np.zeros(n,bool))
        idx,cap,risk = self.sweep.allocate(*args,3,True)
        self.assertEqual((len(idx),cap,risk),(28,28,False))
        self.assertGreaterEqual((idx>=61).sum(),10)
        self.assertTrue(np.all(np.diff(idx)>0))
        p[3,2] = .004
        self.assertEqual(self.sweep.allocate(*args,1,True)[1:],(44,True))
        self.assertEqual(self.sweep.allocate(*args,1,False)[1:],(40,True))

    def test_cpu_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest('Requires CUDA')
        results = [self.sweep.Sweep(d).rollout(*self.inputs) for d in ('cpu','cuda')]
        np.testing.assert_allclose(*results,atol=1.e-10,rtol=0.)
