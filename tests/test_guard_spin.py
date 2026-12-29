"""V123. Verify replay, sweep geometry, causality and tilt ranking."""
import json
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'The frozen V90 predictor needs CPU PyTorch')
class AngularModes(TestCase):
    @classmethod
    def setUpClass(cls):
        from guard_lab import spin,spin_windows,spin_fit
        cls.spin,cls.windows = spin,spin_windows
        cls.net = spin.load()
        with np.load(spin.DIR/'calibration.npz',allow_pickle=False) as z:
            i = np.flatnonzero((z['h']==4)&(z['count']<7))[-1]
            cls.keys = spin_windows.join(z)['key']
            cls.args = [z[k][i] for k in spin_fit.INPUTS]
            cls.history = list(zip(*(z[k][i] for k in spin.PAST[:-1]),strict=True))[:1]
        cls.s = spin.signals(cls.net['prior']['prior']['prior']['prior'],*[a[None] for a in cls.args])
        cls.o = spin.observe(*spin.pack(cls.history,cls.args[0]),cls.args[3][None])
        cls.p = spin.predict(cls.net,cls.s,cls.o)

    def test_masks(self):
        parts = self.windows.masks(dict(key=self.keys))
        np.testing.assert_array_equal(np.sum(list(parts.values()),0),np.ones(len(self.keys)))
        sets = [set(self.keys[v]) for v in parts.values()]
        self.assertEqual(sum(map(len,sets)),len(set(self.keys)))
        self.assertEqual(list(map(len,sets)),[1381,321,108])
        self.assertEqual(set(k.split('/')[0] for k in sets[-1]),{'finale'})
        with self.assertRaises(ValueError):
            self.windows.masks(dict(key=['guard/low/000']))

    def test_replay(self):
        from guard_lab.spin_fit import replay
        err = np.array([[30.,60.],[61.,0.],[0.,90.]])
        tilt = np.zeros((3,2,3))
        tilt[1,0,1] = 15.
        tilt[2,1,2] = 35.
        valid = np.array([[1,1],[1,1],[1,0]],bool)
        np.testing.assert_array_equal(replay(err,tilt,valid),[4,11,1])
        a,b = [json.loads((self.spin.DIR/f).read_text()) for f in ('fit.json','uniform.json')]
        self.assertEqual(a['parent'],b['parent'])
        self.assertEqual(a['historical'],b['historical'])
        self.assertGreater(a['history']['replayed'],0)
        self.assertEqual(b['history']['replayed'],0)

    def test_swept_sat(self):
        from pose_lab.geometry import PADDLE,CELL
        q = np.zeros((1,3,7))
        q[...,6] = 1.
        u = np.array([[[-.1,.0,0.,0.,.25],[-.1,.1,0.,.1,.25],[-.1,-.1,0.,-.1,.25]]])
        tiles = np.array([[[0.,.01],[0.,-.01],[-.04,0.]]])
        first = self.spin.strike(q,u,tiles,np.array([2]))[0]
        self.assertAlmostEqual(first[0,0],1.-.5*(PADDLE[0]+CELL)/.1)
        self.assertAlmostEqual(first[0,2],0.)
        np.testing.assert_array_equal(first[:,1],[2,0,0])
        np.testing.assert_allclose(self.spin.strike(q,u,tiles[:,[1,0,2]],np.array([2]))[0],first)

    def test_recurrent_and_tilt_outputs(self):
        p = self.p
        self.assertTrue((np.diff(p['tilt_prob'],axis=-1)<=0.).all())
        self.assertTrue(((p['tilt_prob']>=0.)&(p['tilt_prob']<=1.)).all())
        self.assertTrue(((p['tilt']>=0.)&(p['tilt']<=180.)).all())
        self.assertTrue((abs(p['correction'])<=.60).all())
        altered = dict(self.net,memory=np.zeros_like(self.net['memory']))
        z = self.spin.predict(altered,self.s,self.o)
        np.testing.assert_array_equal(z['raw'][:,0],p['raw'][:,0])
        self.assertGreater(np.max(abs(z['raw']-p['raw'])),1.e-5)

    def test_rotation_increment(self):
        from scipy.spatial.transform import Rotation
        q = Rotation.random(6,random_state=11)
        d = np.linspace(-.34,.41,6)
        y = self.spin.rotate(q.as_quat(),d)
        np.testing.assert_allclose(y,(Rotation.from_euler('z',d)*q).as_quat(),atol=1.e-10)
        np.testing.assert_allclose(y,-self.spin.rotate(-q.as_quat(),d),atol=1.e-10)

    def test_prefix_and_online_api(self):
        obs,u,g,props,tiles,n = self.args
        args = *props,[tiles[:n]]
        old = g.copy()
        f = self.spin.forecast
        mixed = f(self.net,obs,[u[:i] for i in range(1,5)],[g[:i] for i in range(1,5)],
                  *args,history=self.history)
        np.testing.assert_array_equal(g,old)
        for i,record in enumerate(mixed,1):
            solo = f(self.net,obs,[u[:i]],[g[:i]],*args,history=self.history)[0]
            for expected,a,b in zip(mixed[-1],record,solo,strict=True):
                np.testing.assert_allclose(a,expected[:i],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
        p = self.p
        for a,b in zip(mixed[-1][1:],(self.s['delta']+p['shift'],p['radius'],p['prob']),strict=True):
            np.testing.assert_allclose(a,b[0],atol=1.e-10,rtol=0.)
        self.assertTrue(((p['radius']>0.)&(p['radius']<=180.)).all())
        self.assertTrue(((p['prob']>=0.)&(p['prob']<=1.)).all())
        for a,b in zip(self.spin.apply(self.net,obs,u,g,*args,self.history),mixed[-1][:2],strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
        self.assertEqual(f(self.net,obs,[],[],*args),[])
        with self.assertRaises(ValueError):
            f(self.net,obs,[u],[],*args)

    def test_parent_coordinates(self):
        obs,u,g,props,tiles,n = self.args
        args = *props,[tiles[:n]]
        old,base = self.spin.prior.apply(self.net['prior'],obs,u,g,*args,history=self.history)
        new,delta = self.spin.apply(self.net,obs,u,g,*args,history=self.history)
        np.testing.assert_array_equal(new[:,1:],old[:,1:])
        np.testing.assert_array_equal(new[:,0,:3],old[:,0,:3])
        np.testing.assert_allclose(np.linalg.norm(new[:,0,3:],axis=1),1.)
        np.testing.assert_allclose(delta-base,self.p['correction'][0],atol=1.e-9,rtol=0.)
        self.assertGreater(np.linalg.norm(delta-base),1.e-6)
        np.testing.assert_allclose(self.spin.wrap(self.spin.yaw(new[:,0])-self.spin.yaw(g[:,0])),
                                   delta,atol=1.e-9,rtol=0.)
