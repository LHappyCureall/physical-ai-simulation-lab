"""V159. Visual recursion, signed corrections and causal probability forecasts."""
from unittest import TestCase

import numpy as np

from choice_lab import spin
from choice_lab.spin_windows import checked, DIR, masks


class AngularReplay(TestCase):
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
            for key in ('prob','radius','reverse_prob','angular_update_deg'):
                self.assertAlmostEqual(live[key],first[key],places=7)
        self.assertAlmostEqual(output[2][0],live['radius'])
        self.assertAlmostEqual(output[3][0],live['prob'])
        self.assertTrue(np.logical_and(output[3]>=0.,output[3]<=1.).all())

    def test_ablation_restores_v155(self):
        result,reference,_ = self.evaluate(nospin=True)
        for a,b in zip(result,reference,strict=True):
            np.testing.assert_array_equal(a,b)
        output,_,_ = self.evaluate()
        np.testing.assert_allclose(np.linalg.norm(output[0][:,0,3:],axis=-1),1.,atol=1.e-7)
        np.testing.assert_array_equal(output[0][:,1:],reference[0][:,1:])

    def test_visual_update_and_masked_padding(self):
        gen = np.random.default_rng(159)
        actions = gen.normal(size=(7, 4, spin.NX))
        history = gen.normal(size=(7, 4, spin.NS))
        valid = np.arange(4) < (np.arange(7) % 4)[:, None]
        a = spin.latent(self.net, actions, history, valid)
        changed = np.where(valid[..., None], history, gen.normal(size=history.shape))
        np.testing.assert_array_equal(a, spin.latent(self.net, actions, changed, valid))
        blind = spin.latent(self.net, actions, history, np.zeros_like(valid))
        self.assertGreater(np.max(abs(a-blind)), .01)
        np.testing.assert_array_equal(a[:, 0], blind[:, 0])

    def test_latent_reflection_and_course(self):
        gen = np.random.default_rng(1591)
        x = gen.normal(size=(5, 4, spin.NX))
        eye = gen.normal(size=(5, 4, spin.NS))
        mask = np.ones((len(x), 4), dtype=bool)
        a = spin.latent(self.net, x, eye, mask)
        b = spin.latent(self.net, x*self.net['x_sign'], eye*self.net['eye_sign'], mask)
        np.testing.assert_allclose(a[..., :2], -b[..., :2], atol=1.e-12)
        np.testing.assert_allclose(a[..., 2:], b[..., 2:], atol=1.e-12)
        np.testing.assert_allclose(spin.heads(a)[0], -spin.heads(b)[0], atol=1.e-12)

    def test_batched_decision_rebuild(self):
        from choice_lab.spin_fit import INPUTS
        d, net = self.d, self.net
        ix = [self.i, self.i+1, self.i+2]
        s = spin.signals(net['prior'], *(d[k][ix] for k in INPUTS))
        o = spin.observe(*(d[k][ix] for k in spin.PAST), d['props'][ix])
        z = spin.predict(net, s, o)
        current, _, details = self.evaluate(n=1)
        np.testing.assert_allclose(current[0][0,0,3:], z['quaternion'][0,0], atol=1.e-7)
        for key in ('visual_spread_deg', 'angular_update_deg', 'prob', 'reverse_prob'):
            self.assertAlmostEqual(details[key], spin.detail(z,0)[key], places=6)

    def test_guide_restoration_cannot_modify_immediate_prediction(self):
        q = np.array([[[0.,0.,0.,1.]]*4])
        result = spin.guide_change(dict(guide139=np.full((1,4), .8)), dict(quaternion=q))
        np.testing.assert_allclose(np.degrees(result), [8.*(np.arange(4)/3.)**2])
        _, _, live = self.evaluate()
        self.assertGreaterEqual(live['visual_spread_deg'], 0.)

    def test_reversal_dead_band(self):
        profile = np.zeros((4,9))
        profile[:,4] = [-.1,.1,.001,.1]
        profile[:,6] = [.2,-.4,-1.,-.01]
        profile[:,0] = -.3
        np.testing.assert_array_equal(spin.reversed_spin(profile),[True,True,False,False])
        _,_,live = self.evaluate()
        self.assertEqual(live['switch_prob'],0.)
        self.assertTrue(0<=live['reverse_prob']<=1)

    def test_diagnostics_consistent(self):
        _,_,live = self.evaluate()
        mass,peak,turn = [np.array(live[k]) for k in ('angular_mass','angular_peak','angular_yaw_deg')]
        self.assertAlmostEqual(live['momentum_mean'],float(mass@peak))
        self.assertAlmostEqual(live['momentum_sd']**2,float(mass@(peak-mass@peak)**2))
        self.assertAlmostEqual(live['moment_spread_deg']**2,float(mass@(turn-mass@turn)**2))

    def test_replay_excludes_padding_and_held_out_labels(self):
        from choice_lab.spin_fit import replay_indices
        valid = np.array([[1,0],[1,1],[1,1],[0,0]],bool)
        step = np.array([[0.,150.],[0.,-40.],[0.,1.],[40.,40.]])
        severe = np.array([[0,1],[0,0],[0,1],[1,1]],bool)
        order,rare = replay_indices(valid,severe,step)
        np.testing.assert_array_equal(order,[0,1,2,1,2])
        np.testing.assert_array_equal(rare,[[0,0],[0,1],[0,1],[0,0]])

    def test_release_split(self):
        groups = masks(dict(key=np.array(['steady/high/008','pivot/low/004','belief/west/002',
                                          'steady/high/008','belief/west/002'])))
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
