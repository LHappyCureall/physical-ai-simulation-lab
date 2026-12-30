"""V142. Keep post-probe momentum prediction causal under variable horizons."""
import json
from unittest import TestCase, skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Forecasts require CPU PyTorch')
class BrakeReversal(TestCase):
    @classmethod
    def setUpClass(cls):
        from brake_lab import spin,spin_windows,spin_fit
        cls.model,cls.windows,cls.trainer = spin,spin_windows,spin_fit
        cls.net = spin.load()
        with np.load(spin.DIR/'calibration.npz',allow_pickle=False) as z:
            i = np.flatnonzero(z['h']==4)[-1]
            cls.keys = spin_windows.join(z)['key']
            cls.args = [z[k][i] for k in spin_fit.INPUTS]
            cls.history = list(zip(*(z[k][i] for k in spin.PAST[:-1]),strict=True))[:1]
        base = spin.base(cls.net['prior'])
        cls.s = spin.signals(base,*(a[None] for a in cls.args))
        cls.o = spin.observe(*spin.pack(cls.history,cls.args[0]),cls.args[3][None])
        cls.out = spin.predict(cls.net,cls.s,cls.o)

    def test_splits_share_no_physical_layout(self):
        parts = self.windows.masks(dict(key=self.keys))
        np.testing.assert_array_equal(np.sum(list(parts.values()),0),1)
        keys = {k:set(self.keys[v]) for k,v in parts.items()}
        self.assertEqual(sum(map(len,keys.values())),len(set(self.keys)))
        self.assertEqual(list(map(len,keys.values())),[2134,108,108])
        self.assertTrue(all(k.startswith('phase/') for k in keys['calibration']))
        self.assertFalse(any(k.startswith('brake/') for k in self.keys))

    def test_calibration_and_replay(self):
        summary = json.loads((self.model.DIR/'fit.json').read_bytes())
        self.assertEqual(summary['training']['windows'],6470)
        self.assertEqual(summary['training']['endpoints'],13473)
        self.assertTrue(np.all(self.net['slope']>=0.))
        self.assertEqual(summary['radius'][0]['layouts'],108)
        self.assertEqual(summary['scores']['calibration'][3]['v139']['windows'],63)
        self.assertTrue(np.all((self.out['prob']>0.)&(self.out['prob']<1.)))
        self.assertTrue(np.all((self.out['radius']>0.)&(self.out['radius']<=180.)))

    def test_preserve_momentum_branches(self):
        z = self.out
        np.testing.assert_allclose(z['angular_mass'].sum(-1),1.)
        a,b,c = np.moveaxis(z['angular_peak'],-1,0)
        self.assertTrue((a<=-self.model.MIN_SPIN).all())
        self.assertTrue((abs(b)<=self.model.MIN_SPIN).all())
        self.assertTrue((c>=self.model.MIN_SPIN).all())
        np.testing.assert_array_equal(z['angular_curves'][...,4],z['angular_peak'])
        self.assertEqual(z['angular_curves'].shape,(1,4,3,9))

    def test_observer_padding_and_release_tags(self):
        p = self.out['parent']
        original = self.model.context(self.o)
        o = {k:v.copy() for k,v in self.o.items()}
        o['odd'][:,1:] *= -50.
        o['even'][:,1:] += 20.
        np.testing.assert_array_equal(self.model.context(o),original)
        labels = dict(self.s,layout=np.array([['unseen/high/035']*4]))
        replay = self.model.predict(self.net,labels,o,parent=p)
        np.testing.assert_array_equal(replay['raw'],self.out['raw'])
        o['mask'][0,1] = True
        changed = self.model.predict(self.net,self.s,o,parent=p)
        self.assertGreater(abs(changed['high_prob']-replay['high_prob']).max(),1.e-6)
        self.assertTrue(((0.<changed['high_prob'])&(changed['high_prob']<1.)).all())

    def test_reversal_labels(self):
        curve = np.zeros((6,9))
        limit = self.model.MIN_SPIN
        curve[:,4] = (limit, -limit, .4, -.4, .5, -.5)
        curve[:,7] = (-.5,.4,-limit,limit,-.1,.1)
        curve[2,1] = -.5
        np.testing.assert_array_equal(self.model.reversed_spin(curve),
                                      [False,False,False,False,True,True])
        np.testing.assert_array_equal(self.model.reversed_spin(-curve),
                                      self.model.reversed_spin(curve))

    def test_sign_switch_and_recoil_units(self):
        curve = np.zeros((1,4,9))
        curve[0,:,4] = (.7,-.4,-.6,.02)
        curve[0,0,5:7] = -.3
        curve[0,1,8] = .2
        inertia = np.full((1,4),.0002)
        np.testing.assert_array_equal(self.model.between(curve),[[False,True,False,False]])
        angles = self.model.recoil(curve,inertia)
        np.testing.assert_allclose(angles,np.degrees([[-.3*.05e-3/.0002,.2*.0125e-3/.0002,0.,0.]]))
        np.testing.assert_allclose(self.model.recoil(-curve,inertia),-angles)
        self.assertEqual(self.out['switch_prob'][0,0],0.)
        self.assertTrue((self.out['switch_prob'][0,1:]>0.).all())

    def test_reversal_changes_angle(self):
        y = self.out
        cut = self.model.predict(self.net,self.s,self.o,parent=y['parent'],no_reverse=True)
        self.assertTrue(((0.<y['reverse_prob'])&(y['reverse_prob']<1.)).all())
        self.assertTrue(((0.<y['visual_gain'])&(y['visual_gain']<=1.)).all())
        self.assertGreater(float(np.max(abs(y['correction']-cut['correction']))),1.e-6)
        np.testing.assert_array_equal(y['angular_mass'],y['parent']['angular_mass'])

    def test_no_lookahead_from_command_padding(self):
        obs,u,g,props,tiles,n = self.args
        f = self.model.forecast
        commands,guides = [u[:i] for i in range(1,5)],[g[:i] for i in range(1,5)]
        details = []
        many = f(self.net,obs,commands,guides,*props,[tiles[:n]],history=self.history,details=details)
        for i,q in enumerate(many,1):
            one = f(self.net,obs,[u[:i]],[g[:i]],*props,[tiles[:n]],history=self.history)[0]
            for batch,solo,complete in zip(q,one,many[-1],strict=True):
                np.testing.assert_allclose(batch,complete[:i],atol=1.e-9,rtol=0.)
                np.testing.assert_allclose(batch,solo,atol=1.e-9,rtol=0.)
            for k,v in details[i-1].items():
                np.testing.assert_allclose(v,self.out[k][0,0],atol=1.e-9,rtol=0.)
        with self.assertRaises(ValueError):
            f(self.net,obs,[u],[],*props,[tiles[:n]])

    def test_ablation_restores_v139_exactly(self):
        obs,u,g,props,tiles,n = self.args
        args = obs,[u],[g],*props,[tiles[:n]]
        f = self.model.forecast
        parent_details,plain = [],[]
        old = self.model.prior.forecast(self.net['prior'],*args,history=self.history,
                                        details=parent_details)[0]
        disabled = f(self.net,*args,history=self.history,details=plain,nospin=True)[0]
        self.assertEqual(parent_details,plain)
        for a,b in zip(old,disabled,strict=True):
            np.testing.assert_array_equal(a,b)
        updated = f(self.net,*args,history=self.history)[0]
        np.testing.assert_array_equal(updated[0][:,1:],old[0][:,1:])
        np.testing.assert_array_equal(updated[0][:,0,:3],old[0][:,0,:3])
        np.testing.assert_allclose(np.linalg.norm(updated[0][:,0,3:],axis=-1),1.,atol=1.e-9)
        np.testing.assert_allclose(updated[1]-old[1],self.out['correction'][0],atol=1.e-9)
        self.assertGreater(float(np.linalg.norm(updated[3]-old[3])),1.e-6)
        self.assertLessEqual(float(np.max(abs(self.out['correction']))),np.radians(35.))
