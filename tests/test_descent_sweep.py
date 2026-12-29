"""Regression cases for a continuous sweep, the controller veto and preflight recovery."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog

from descent_lab import sweep,planner,criteria


def scene():
    s = np.tile([0.,0.,.116,0.,0.,0.,1.],(3,1))
    s[:,0] = [.45,.54,.63]
    return s,[np.zeros((1,2))]*3


class TestPrisms(TestCase):
    def test_between_knots_and_overhead_clearance(self):
        state,layout = scene()
        line = np.array([[[.32,0.,.116],[.66,0.,.116]],[[.32,0.,.19],[.66,0.,.19]]])
        d = sweep.gaps(line,state,layout)
        self.assertTrue((d[0]<0.).all())
        np.testing.assert_allclose(d[1],.051)
        np.testing.assert_allclose(sweep.gaps(line[:,::-1],state,layout),d)

    def test_diagonal_corner_miss_and_grazing(self):
        state,layout = scene()
        start = [[.45-.04,.03,.116],[.45+.02,.09,.116]]
        p = [[.475,0.,.116],[.475,0.,.18]]
        gap = sweep.gaps(np.array([start,p]),state,layout)
        self.assertGreater(gap[0,0],0.)
        self.assertAlmostEqual(gap[1,0],0.,10)

    def test_rotated_compounds_match_independent_linear_feasibility(self):
        rng = np.random.default_rng(125)
        s,cells = scene()
        cells[0] = np.array([[.013,0.],[-.013,0.]])
        s[0,3:] = Rotation.from_rotvec([.23,-.61,.76]).as_quat()
        r = Rotation.from_quat(s[0,3:]).as_matrix()
        lines = rng.uniform(-.085,.085,(36,2,3))+s[0,:3]
        gap = sweep.gaps(lines,s,cells)[:,0]
        for (a,b),g in zip(lines,gap):
            # a + u(b-a) + paddle offset = center + R * tile offset
            A = np.column_stack((b-a,np.eye(3),-r))
            box = [(0,1)]+[(-v,v) for v in (*sweep.HALF,*sweep.TILE)]
            hit = any(linprog(np.zeros(7),A_eq=A,b_eq=s[0,:3]+r@np.r_[xy,0.]-a,
                              bounds=box,method='highs').success for xy in cells[0])
            self.assertEqual(hit,g<=0.)
        self.assertTrue(0<(gap<=0.).sum()<len(gap))

    def test_projection_requires_live_state(self):
        s,cells = scene()
        s[2,0] = np.nan
        with self.assertRaises(ValueError):
            sweep.gaps(np.zeros((1,2,3)),s,cells)


class TestDecision(TestCase):
    def test_independent_vetoes(self):
        f = dict(prob=.2,spread_deg=1.,tilt_prob=[[.8,.6,.55],[.0]*3,[.0]*3])
        clear = [6.,7.,8.]
        self.assertTrue(planner.price(clear,f,'full')['blocked'])
        self.assertFalse(planner.price(clear,f,'notip')['blocked'])
        self.assertTrue(planner.price([0.,7.,6.],f,'notip')['blocked'])
        self.assertTrue(planner.price([0.,7.,6.],f,'nosweep')['blocked'])

    def test_recheck_replacement_and_no_third_try(self):
        s,cells = scene()
        p = dict(horizon=dict(finalists=[dict(commands=[[x,0.,.60,0.,.4]]) for x in (.48,.50,.52)]),
                 descent128=dict(checks=[],selected=0,rows=[dict(total_m=x,blocked=False)
                                                        for x in (.1,.2,.3)]))
        def commit(p,i,*args):
            p['descent128']['selected'] = i
        def check(t,pose):
            return planner.preflight(p,pose,t,s,None,4,[None,None,dict(response128=None)],
                                     cells,'full',[],tcp=s[0,:3])
        invisible = s.copy()
        invisible[1] = np.nan
        with patch.object(planner,'commit',commit),patch.object(sweep,'assess',side_effect=[
                    np.array([[6,3,5]]),np.array([[6,6,6],[6,7,1]]),np.array([[0,7,9]])]):
            self.assertTrue(check(200,invisible))
            self.assertEqual(p['descent128']['selected'],1)
            self.assertTrue(check(628,s))
            self.assertIsNone(p['descent128']['selected'])
            with self.assertRaises(ValueError):
                check(1056,s)

    def test_challenger_must_clear_all_targets(self):
        def panel(n):
            return dict(v124=dict(layouts=n,successes=n-2,breaches=0,p95_ms=60.),
                        full=dict(layouts=n,successes=n-1,breaches=0,p95_ms=65.))
        good = criteria.review(panel(12),panel(108),True,30,9.)
        self.assertEqual(good['default'],'full')
        self.assertEqual(criteria.review(panel(12),panel(108),True,30,10.)['default'],'v46')
