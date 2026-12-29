"""Check V131 history, causality, sign conventions and historical calibration."""
import json
from unittest import TestCase, skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Forecasts require CPU PyTorch')
class ShockMemory(TestCase):
    @classmethod
    def setUpClass(cls):
        from focus_lab import tail,tail_windows,tail_fit
        cls.model,cls.windows,cls.trainer = tail,tail_windows,tail_fit
        cls.net = tail.load()
        with np.load(tail.DIR/'calibration.npz',allow_pickle=False) as z:
            i = np.flatnonzero(z['h']==4)[-1]
            cls.keys = tail_windows.join(z)['key']
            cls.args = [z[k][i] for k in tail_fit.INPUTS]
            cls.history = list(zip(*(z[k][i] for k in tail.PAST[:-1]),strict=True))[:1]
        base = cls.net['prior']['prior']['prior']['prior']['prior']['prior']
        cls.s = tail.signals(base,*(a[None] for a in cls.args))
        cls.o = tail.observe(*tail.pack(cls.history,cls.args[0]),cls.args[3][None])
        cls.out = tail.predict(cls.net,cls.s,cls.o)

    def test_splits_share_no_physical_layout(self):
        parts = self.windows.masks(dict(key=self.keys))
        np.testing.assert_array_equal(np.sum(list(parts.values()),0),1)
        keys = {k:set(self.keys[v]) for k,v in parts.items()}
        self.assertEqual(sum(map(len,keys.values())),len(set(self.keys)))
        self.assertEqual(list(map(len,keys.values())),[1702,216,108])
        self.assertTrue(all(k.startswith('descent/') for k in keys['calibration']))
        self.assertFalse(any(k.startswith('focus/') for k in self.keys))

    def test_calibration_and_replay(self):
        summary = json.loads((self.model.DIR/'fit.json').read_bytes())
        self.assertEqual(summary['training']['windows'],4715)
        self.assertGreater(summary['training']['replayed'],0)
        self.assertTrue(np.all(self.net['slope']>=0.))
        self.assertEqual(summary['radius'][0]['layouts'],108)
        self.assertEqual(summary['scores']['calibration'][3]['v131']['windows'],69)
        self.assertTrue(np.all((self.out['prob']>0.)&(self.out['prob']<1.)))
        self.assertTrue(np.all((self.out['radius']>0.)&(self.out['radius']<=180.)))

    def test_history_and_memory(self):
        empty = self.model.observe(*self.model.pack(None,self.args[0]),self.args[3][None])
        x = self.model.features(self.s,empty,self.out['parent'])
        self.assertEqual(x.shape,(1,4,self.model.FEATURES))
        np.testing.assert_array_equal(x[...,-17:],0.)
        self.assertFalse(np.allclose(x,self.model.features(self.s,self.o,self.out['parent'])))
        cut = dict(self.net,memory=np.zeros_like(self.net['memory']))
        alternate = self.model.predict(cut,self.s,self.o,parent=self.out['parent'])
        np.testing.assert_array_equal(alternate['raw'][:,0],self.out['raw'][:,0])
        self.assertGreater(float(np.max(abs(alternate['raw']-self.out['raw']))),1.e-4)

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

    def test_ablation_restores_v127_exactly(self):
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
        self.assertLessEqual(float(np.max(abs(self.out['correction']))),np.pi/6.)
