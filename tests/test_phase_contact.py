"""V137 target alignment, split isolation, gradients and batched forecasts."""
import unittest

import numpy as np

from phase_lab import contact_data as data, contact_fit as fit, contact_model as model


def sample():
    previous = np.array([[.44,0.,.11,0.,0.,0.,1.],[.57,.07,.11,0.,0.,0.,1.],
                         [.58,-.09,.11,0.,0.,0.,1.]])
    current = previous.copy()
    current[:,0] += [.041,.006,0.]
    guides = current.copy()
    guides[:,0] += [.044,.004,0.]
    candidates = [dict(commands=[[.405,.003,.50,v,.42]],path=[guides.tolist()],body=0)
                  for v in (.003,.011)]
    history = [(previous,[.38,0.,.47,0.,.41],current,.21)]
    return current,previous,np.array([.56,.01]),4,.29,.25,history,candidates


def stroke():
    # Lower once, abandon, then approach, push three transitions, lift, park and settle.
    phase = np.array([0,1,3,4,0,1,2,2,2,3,3,4,5])
    x = np.zeros((len(phase)+1,3,13))
    x[:,0,0] = np.arange(len(x))*.001
    return dict(ticks=[0,len(phase)],phase=phase,state=x)


class Contact(unittest.TestCase):
    def test_phase_boundaries_and_abandoned_approach(self):
        z = stroke()
        z['state'][[3,9,11,12],1,1] = [.024,.018,.017,.020]
        motion,peak,event = data.targets(z,0,z['state'][0,:,:2])
        np.testing.assert_allclose(motion[:,0,0],[7.,8.,9.,11.,13.])
        np.testing.assert_allclose(peak,[24.,18.,18.,20.])
        self.assertEqual(event,'approach')

    def test_first_limit_crossing_and_strict_cutoff(self):
        for t,name in [(7,'early_push'),(9,'late_push'),(10,'lift'),(12,'settle')]:
            z = stroke()
            z['state'][t,2,0] = .020001
            self.assertEqual(data.targets(z,0,z['state'][0,:,:2])[2],name)
            z['state'][t,2,0] = .020
            self.assertIsNone(data.targets(z,0,z['state'][0,:,:2])[2])

    def test_reject_missing_or_fragmented_contact(self):
        for k in (7,9):
            z = stroke()
            z['phase'][k] = 4
            self.assertRaises(ValueError,data.targets,z,0,z['state'][0,:,:2])

    def test_split_replay_includes_branches(self):
        with np.load(fit.TABLE,allow_pickle=False) as z:
            self.assertTrue(z['branch'].any())
            self.assertFalse(any(s.startswith('phase/') for s in z['source']))
            self.assertEqual(set(z['subset']),set(fit.SPLITS))
            for g,part in zip(z['group'],z['subset']):
                self.assertEqual(data.partition(g),part)
            for g in set(z['group'][z['branch']]):
                self.assertTrue(g.startswith('focus/paired/'))
                self.assertTrue((~z['branch'][z['group']==g]).any())

    def test_no_future_or_outcome_features(self):
        args = sample()
        x,b = model.features(*args)
        self.assertEqual(x.shape,(2,58))
        for c in args[-1]:
            c['commands'].append([np.nan]*5)
            c['path'].append(np.full((3,7),np.nan))
            c.update(success=True,peak_mm=10000.)
        actual,base = model.features(*args)
        np.testing.assert_array_equal(x,actual)
        np.testing.assert_array_equal(b,base)
        self.assertFalse(np.array_equal(x[0],x[1]))

    def test_batch_and_scalar_agree(self):
        args = sample()
        net = model.load()
        full = model.decode(net,*model.features(*args))
        for j,c in enumerate(args[-1]):
            each = model.decode(net,*model.features(*args[:-1],[c]))
            for expected,got in zip(full,each):
                np.testing.assert_allclose(expected[j],got[0],atol=1.e-10)
        self.assertTrue((full[0][:,30]>=6.-1.e-8).all())

    def test_gradient_matches_loss(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(5,3))
        y = rng.normal(size=(5,34))
        labels = np.array([0.,0.,1.,1.,0.])
        net = fit.initialize(3,541)
        def loss():
            h = model.forward(net,x)
            d = abs(h[:,:-1]-y)
            s = np.where(d<1.,.5*d*d,d-.5)
            cls = np.logaddexp(0.,h[:,-1])-labels*h[:,-1]
            return np.mean(s[:,:30])+np.mean(s[:,30:])+.55*np.mean(cls*(1.+2.*labels))
        grad = fit.gradient(net,x,y,labels)
        for k in grad:
            for idx in ((0,0),(-1,-1)):
                h = 1.e-5
                net[k][idx] += h
                plus = loss()
                net[k][idx] -= 2.*h
                minus = loss()
                net[k][idx] += h
                self.assertAlmostEqual(grad[k][idx],(plus-minus)/(2.*h),places=7)
