"""Sensor-only checks against captured pixels from historical layouts."""
import unittest
import numpy as np

from focus_lab import robot,view
from unified_lab.vision import estimate


class ActiveView(unittest.TestCase):
    def test_extrinsic_projection(self):
        rotation = view.T2[:3,:3]
        np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1.e-12)
        ray = rotation.T@(np.array([.545,0.,.116])-view.EYE)
        self.assertGreater(ray[2],0.)
        np.testing.assert_allclose((view.K2@ray)[:2]/ray[2],view.K2[:2,2])

    def test_antipodal_orientation_and_outlier(self):
        x = np.zeros((3,3,7))
        x[:,:,6] = 1.
        x[1,:,6] = -1.
        x[1,:,0] = .0002
        x[2,:,0] = .07
        x[0,2] = np.nan
        x[2,2] = x[1,2]
        p = view.consensus(x)
        np.testing.assert_allclose(np.linalg.norm(p[:,3:],axis=1),1.)
        np.testing.assert_allclose(p[:,0],[.0001,.0001,.0002])

    def test_extra_view_only_when_needed(self):
        x = np.zeros((3,7))
        x[:,6] = 1.
        self.assertFalse(view.request('full','pre',x,200,None))
        a = x.copy()
        a[1] = np.nan
        self.assertTrue(view.request('full','pre',a,200,None))
        self.assertFalse(view.request('noview','pre',a,200,None))
        self.assertFalse(view.request('full','servo',a,300,292))
        self.assertTrue(view.request('full','servo',a,308,292))
        b = x.copy()
        b[:,0] = .002
        np.testing.assert_array_equal(view.fuse(a,b,x,'pre')[:,0],[0.,.002,0.])
        b[1,0] = .025
        self.assertFalse(view.valid(view.fuse(a,b,x,'pre'))[1])

    def test_archive_projection_does_not_change_registration(self):
        root = robot.ROOT/'probe/low'
        with np.load(root/'case-000-0.npz') as z:
            layout = robot.v128.arm_layout('low')
            for kind,K,T in [('pre',z['K'],z['T']),('aux',view.K2,view.T2)]:
                c,d = z[kind+'_rgb'],z[kind+'_depth']
                observed = estimate(c,d,K,T,layout,tabletop=True)
                clean = estimate(*view.foreground(c,d),K,T,layout,tabletop=True)
                np.testing.assert_allclose(observed,clean,atol=1.e-9,equal_nan=True)
