"""V154. RGB-D perturbation, causal fitting and physical control safeguards."""
import unittest

import numpy as np
from belief_lab import vision as v149
from steady_lab import vision,vision_fit,vision_noise


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((3,7))
        self.x[:,0] = [.46,.50,.55]
        self.x[:,6] = 1.
        self.cmd = np.array([.4,-.01,.5,.04,.45])

    def test_pixel_randomization(self):
        rng = np.random.default_rng(154)
        img = rng.integers(80,235,size=(80,110,3),dtype=np.uint8)
        depth = np.full((80,110),.8,dtype=np.float32)
        img[:5] = 0
        depth[:5] = 0.
        def draw():
            cam = vision_noise.Camera(np.random.default_rng(11))
            for _ in range(48):
                c,d = cam.jitter(img,depth)
            return c,d,cam.counts
        c,d,counts = draw()
        r,s,again = draw()
        self.assertEqual(counts,again)
        self.assertTrue(all(n>0 for n in counts.values()))
        self.assertEqual(counts['foreground'],48*75*110)
        np.testing.assert_array_equal(c,r)
        np.testing.assert_array_equal(d,s)
        self.assertEqual(c.dtype,np.uint8)
        self.assertEqual(d.dtype,np.float32)
        self.assertFalse(np.array_equal(c,img))
        self.assertTrue(np.any((abs(d-depth)>.001)&(d!=0.)))
        self.assertTrue(np.any((d==0.)&(depth!=0.)))
        np.testing.assert_array_equal(c[:5],img[:5])
        np.testing.assert_array_equal(d[:5],depth[:5])
        self.assertTrue(np.all(depth[5:]==np.float32(.8)))

    def test_same_measurements_different_labels(self):
        x = self.x.copy()
        y = x.copy()
        y[0,0] += .0005
        y[1] = np.nan
        def data(mm):
            z = x.copy()
            z[0,0] += .001*mm
            return vision_fit.collect([(x,self.cmd,[(16,y,z),(24,x,z)])])
        first,second = data(0.),data(12.)
        for field in ('raw','base','x','group','var'):
            np.testing.assert_array_equal(first[field],second[field])
        self.assertFalse(np.array_equal(first['label'],second['label']))
        self.assertEqual((first['frames'],first['missing'],len(first['x'])),(2,1,5))
        self.assertEqual(first['x'].shape[1],vision.N)
        self.assertEqual((first['group']>=8).tolist(),[False,False,False,True,False])

    def test_randomized_training_changes_weights(self):
        x = self.x.copy()
        data = vision_fit.collect([(x,self.cmd,[(24,x,x)])])
        y = x.copy()
        y[:,1] += .00024
        y[:,2] -= .00018
        extra = vision_fit.collect([(x,self.cmd,[(24,y,x)])])
        a,b = vision_fit.fit(data),vision_fit.fit(data,extra)
        self.assertFalse(np.allclose(a['coef'],b['coef']))
        self.assertTrue(np.all(b['floor']>0.))
        bad = dict(extra,x=extra['x']*np.nan)
        with self.assertRaises(ValueError):
            vision_fit.fit(data,bad)

    def test_hemisphere_invariance(self):
        rng = np.random.default_rng(2)
        y = self.x.copy()
        y[:,3:] = rng.normal(size=(3,4))
        y[:,3:] /= np.linalg.norm(y[:,3:],axis=1,keepdims=True)
        gap = np.array([False,False,True])
        a,j = vision.features(y,y,self.x,self.x,gap)
        y[:,3:] *= -1
        b,k = vision.features(y,y,self.x,self.x,gap)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(j,k)

    def test_stale_and_missing(self):
        y = self.x.copy()
        y[0,0] += .0042
        y[1] = np.nan
        y[2,1] -= .0005
        np.testing.assert_array_equal(vision.preflight(y,self.x),v149.preflight(y,self.x))
        np.testing.assert_array_equal(vision.preflight(y,self.x)[:2],y[:2])
        f = vision.Filter()
        f.update(self.x,self.x,self.cmd,8)
        prior = f.var.copy()
        absent = f.update(np.full_like(y,np.nan),self.x,self.cmd,16)
        self.assertTrue(np.isnan(absent).all())
        self.assertTrue((f.var>prior).all())
        self.assertEqual(f.report['vision_missing'],3)
        guess = f.update(y,self.x,self.cmd,24)
        self.assertTrue(np.isnan(guess[1]).all())
        self.assertEqual(f.report['vision_missing'],1)
        self.assertAlmostEqual(f.report['vision_sigma_mm'],float(np.sqrt(f.var.sum(1)).max()))
        self.assertTrue((f.rows[1]>=8).all())
        with self.assertRaises(ValueError):
            f.update(y,self.x,self.cmd,24)

    def test_total_and_incremental_caps(self):
        f = vision.Filter()
        parent = v149.Filter()
        y = self.x.copy()
        y[0,0] += .04
        y[1,1] += .0006
        y[2,2] += .001
        before = y.copy()
        for t in (16,24,40):
            a = f.update(y,self.x,self.cmd,t)
            b = parent.update(y,self.x,self.cmd,t)
            np.testing.assert_array_equal(a[:,2:],b[:,2:])
            np.testing.assert_array_equal(before,y)
            self.assertLessEqual(np.abs(a[:,:2]-b[:,:2]).max(),.000350001)
            self.assertLessEqual(np.abs(a[:,:2]-y[:,:2]).max(),.000800001)
            self.assertTrue((f.var>=parent.var).all())
            self.assertTrue(np.array_equal(f.base,b))
        self.assertGreater(np.max(abs(a-b)),1.e-10)

    def test_weight_shape_and_immutability(self):
        m = vision.load()
        self.assertEqual(m['coef'].shape,(vision.N,2))
        with self.assertRaises(ValueError):
            m['floor'][0,0] = 0.
