"""V148 contact patch, causal suffixes and matched rotation panel."""
from unittest import TestCase

import numpy as np

from repeat_lab import spin
from repeat_lab.spin_windows import checked, DIR, masks


class ContactPatch(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = spin.load()
        cls.d = checked(DIR)
        cls.i = int(np.flatnonzero(cls.d['h']==4)[0])

    def evaluate(self,n=4,*,nospin=False):
        d,i = self.d,self.i
        hist = [(d['past'][i,j],d['moves'][i,j],d['seen'][i,j],d['impulses'][i,j])
                for j in range(d['completed'][i])]
        layout = [d['tiles'][i,:d['count'][i]]]
        args = (d['obs'][i],[d['commands'][i,:n]],[d['guide'][i,:n]],*d['props'][i],layout)
        details = []
        current = spin.forecast(self.net,*args,history=hist,nospin=nospin,details=details)[0]
        reference = spin.prior.forecast(self.net['prior'],*args,history=hist)[0]
        return current,reference,details[0]

    def test_prefix_does_not_depend_on_future_commands(self):
        output,_,live = self.evaluate()
        for k in range(1,4):
            shorter,_,first = self.evaluate(k)
            for a,b in zip(shorter,output,strict=True):
                np.testing.assert_allclose(a,b[:k],atol=1.e-8,rtol=0.)
            for key in ('prob','radius','reverse_prob'):
                self.assertAlmostEqual(live[key],first[key],places=7)
        self.assertAlmostEqual(output[2][0],live['radius'])
        self.assertAlmostEqual(output[3][0],live['prob'])
        self.assertTrue(np.logical_and(output[3]>=0.,output[3]<=1.).all())

    def test_ablation_restores_v142(self):
        result,reference,_ = self.evaluate(nospin=True)
        for a,b in zip(result,reference,strict=True):
            np.testing.assert_array_equal(a,b)
        output,_,_ = self.evaluate()
        np.testing.assert_allclose(np.linalg.norm(output[0][:,0,3:],axis=-1),1.,atol=1.e-7)
        np.testing.assert_array_equal(output[0][:,1:],reference[0][:,1:])

    def test_reflection_on_feature_tensor(self):
        x = np.random.default_rng(14801).normal(size=(8,4,len(self.net['center'])))
        a,b,c = spin.estimate(self.net,x)
        reflected = spin.estimate(self.net,x*self.net['mirror'])
        for u,v in zip((-a,b,c),reflected,strict=True):
            np.testing.assert_allclose(u,v,atol=1.e-8)
        self.assertGreater(float(np.max(abs(a))),.1)

    def test_release_split(self):
        groups = masks(dict(key=np.array(['brake/high/008','pivot/low/004','phase/west/002',
                                          'brake/high/008','phase/west/002'])))
        np.testing.assert_array_equal(sum(groups.values()),np.ones(5))
        np.testing.assert_array_equal(groups['fit'],[0,1,0,0,0])
        np.testing.assert_array_equal(groups['check'],[1,0,0,1,0])
        self.assertTrue(masks(self.d)['check'].all())

    def test_malformed_queue(self):
        with self.assertRaises(ValueError):
            spin.forecast(self.net,None,[[]],[[]],0.,0.,0.,None)

    def test_short_and_long_queues_share_one_batch(self):
        d,i = self.d,self.i
        queues = [d['commands'][i,:1],d['commands'][i]]
        guides = [d['guide'][i,:1],d['guide'][i]]
        layout = [d['tiles'][i,:d['count'][i]]]
        short,long = spin.forecast(self.net,d['obs'][i],queues,guides,*d['props'][i],layout)
        for a,b in zip(short,long,strict=True):
            np.testing.assert_allclose(a,b[:1],atol=1.e-8,rtol=0.)


class Panel(TestCase):
    def test_eligibility_rejects_reused_case(self):
        from repeat_lab.spin_rollout import verify_cases
        rows = [dict(split=s,case=i,v144={},full={})
                for s in ('low','high','west','east') for i in range(27)]
        verify_cases(dict(cases=rows))
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            verify_cases(dict(cases=rows))

    def test_selected_forecast_depends_on_arm(self):
        from repeat_lab.spin_rollout import compare_live
        def sample(prob,radius):
            return dict(searches=[dict(queue_length=2,stroke=1,
                                      angular=dict(tail_prob=prob,radius_deg=radius))])
        record = dict(split='high',case=4)
        study = dict(cases=[dict(record,full=sample(.06,12.),v144=sample(.05,14.))])
        step = dict(radius_deg=12.,tail_prob=.06,radius_reference_deg=14.,tail_reference_prob=.05)
        cases = [dict(record,windows=[dict(push=2,steps=[step])])]
        for mode in ('v144','full'):
            self.assertEqual(compare_live(study,mode,cases),1)
        step['tail_prob'] += .002
        with self.assertRaises(ValueError):
            compare_live(study,'full',cases)
