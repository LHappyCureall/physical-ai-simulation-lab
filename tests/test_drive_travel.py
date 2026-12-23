"""Verify geometry, travel and guard invariants before running V80."""
import unittest

import numpy as np
from reach_lab import contact
from drive_lab import backward,robot,travel
from drive_lab.planner import guard,travel_fee


class GeometryTests(unittest.TestCase):
    def test_orbits_and_initial_separation(self):
        from scipy.spatial.transform import Rotation
        self.assertEqual(robot.independence()['v80'],120)
        for block in {**robot.BLOCKS,**robot.ADAPT,**robot.QUALIFY}:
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


    def test_inverse_and_capacity(self):
        layout = robot.arm_layout('low')
        w = backward.load()
        total = 0
        for s,g,_ in robot.protocol('paired')[2]('low')[:6]:
            geom = contact.frame(s,layout)
            rays = backward.invert(w,s,g,.23,.21,geom)
            self.assertLessEqual(len(rays),12)
            self.assertTrue(contact.screen(geom,rays).all())
            total += len(rays)
            limit,error = backward.evaluate(w,s,g,layout,.23,.21,2)
            more,discounted = backward.evaluate(w,s,g,layout,.23,.21,3)
            self.assertEqual(limit,more)
            self.assertLessEqual(discounted,error)
            self.assertGreaterEqual(error+.000001,max(0.,np.linalg.norm(s[0,:2]-g)-limit))
            self.assertGreaterEqual(discounted,0.)
        self.assertGreater(total,0)

    def test_guard(self):
        x = dict(raw_peaks_mm=[[1.],[3.],[6.],[13.],[16.]],sigma_mm=2.)
        self.assertLess(guard(x,.012),guard(x,.005))
        self.assertLess(guard(x,.012),guard(dict(x,sigma_mm=10.),.012))
        self.assertLess(guard(x,.012),guard(dict(x,raw_peaks_mm=[[20.]]*5),.012))
        self.assertEqual(guard(x,-.080),.025)

    def test_handoff(self):
        q,g,_ = robot.protocol('paired')[2]('high')[0]
        row = dict(path=[q],body=0)
        self.assertEqual(travel_fee(row,q,g,0.,.1,2),.030)
        g = q[0,:2]+np.array([.030,0.])
        self.assertLess(travel_fee(row,q,g,.06,.002,2),travel_fee(row,q,g,0.,.040,2))
        self.assertGreater(travel_fee(dict(row,body=1),q,g,.06,.002,2),
                           travel_fee(row,q,g,.06,.002,2))

    def test_holdout_labels_cannot_affect_fit(self):
        data = travel.table(robot.v76.WORLD.parent/'windows.npz')
        beta,metrics = travel.fit(data)
        np.testing.assert_allclose(beta,backward.load())
        data[-2,data[-1]==0] += .10
        second,changed = travel.fit(data)
        np.testing.assert_array_equal(beta,second)
        self.assertGreater(changed['hold']['fitted_mae_mm'],metrics['hold']['fitted_mae_mm'])
