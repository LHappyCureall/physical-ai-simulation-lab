"""Verify geometry, travel and guard invariants before running V84."""
import unittest

import numpy as np
from reach_lab import contact
from bound_lab import backward,robot,travel
from bound_lab.planner import guard,travel_fee


class GeometryTests(unittest.TestCase):
    def test_orbits_and_initial_separation(self):
        from scipy.spatial.transform import Rotation
        self.assertEqual(robot.independence()['v84'],120)
        for block in robot.BLOCKS:
            _,splits,layouts = robot.protocol(block)
            for s in splits:
                layout = robot.arm_layout(s,block)
                for q,goal,_ in layouts(s):
                    R = Rotation.from_quat(q[:,3:]).as_matrix()[:,:2,:2]
                    cells = [tile@r.T+p[:2] for tile,r,p in zip(layout,R,q)]
                    for i,j in ((0,1),(0,2),(1,2)):
                        axes = np.hstack((R[i],R[j]))
                        gap = np.abs((cells[i][:,None]-cells[j])@axes)
                        gap -= .013*(abs(R[i].T@axes).sum(0)+abs(R[j].T@axes).sum(0))
                        self.assertGreater(gap.max(-1).min(),0.)


    def test_contact_dual_and_derivative(self):
        p = np.array([.008,.040,.063])
        entry = np.array([[.054,.018],[.040,.042],[.014,.068]])
        displacement,slope = backward.impulse(p,entry)
        dual = displacement*2.
        np.testing.assert_allclose(dual*(dual+entry-p[:,None]),1.e-6,rtol=0.,atol=1.e-16)
        h = 1.e-7
        fd = (backward.impulse(p+h,entry)[0]-backward.impulse(p-h,entry)[0])/(2.*h)
        np.testing.assert_allclose(fd,slope,rtol=1.e-5)
        self.assertTrue(np.all(dual>0.))

    def test_drift_budget_and_geometry(self):
        weights = backward.load()
        valid = 0
        for s in robot.FAMILIES:
            layout = robot.arm_layout(s)
            for x,goal,_ in robot.protocol('paired')[2](s)[:3]:
                g = contact.frame(x,layout)
                cmd = backward.invert(weights,x,goal,.30,.23,g,x)
                self.assertTrue(contact.screen(g,cmd).all())
                self.assertLessEqual(len(cmd),12)
                limit,error,count = backward.envelope(weights,x,goal,layout,.30,.23,x)
                valid += count
                self.assertGreaterEqual(limit+error+1.e-8,np.linalg.norm(goal-x[0,:2]))
                before = x.copy()
                before[2,0] += .021
                self.assertEqual(backward.envelope(weights,x,goal,layout,.30,.23,before)[2],0)
        self.assertGreater(valid,0)

    def test_risk_is_independent_of_holdout_labels(self):
        rng = np.random.default_rng(8101)
        rows = np.c_[rng.normal(size=(48,10)),rng.integers(2,size=48),np.arange(48)<36]
        a,_ = travel.fit(rows)
        rows[36:,-2] = 1.-rows[36:,-2]
        b,_ = travel.fit(rows)
        np.testing.assert_array_equal(a,b)

    def test_endpoint_fee_invariant_to_quaternion_sign(self):
        from bound_lab.planner import world_fee
        state,goal,_ = robot.protocol('paired')[2]('low')[0]
        other = state.copy()
        other[0,3:] *= -1.
        row = dict(path=[other],unrotated=[state])
        self.assertAlmostEqual(world_fee(row,goal),0.)
        other[0,3:] = [0.,0.,1.,0.]
        self.assertGreater(world_fee(row,goal),0.)
