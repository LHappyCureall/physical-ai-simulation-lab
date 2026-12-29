"""Early contact label, policy and ranking checks. All fixtures are CPU-only."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from guard_lab import early,early_audit as audit,early_data as data,early_train as train


def poses():
    a = np.zeros((3,7))
    a[:,:2] = [[.4,.03],[.5,.12],[.5,-.1]]
    a[:,6] = 1.
    return a


def stream():
    z = np.repeat(poses()[None],9,axis=0)
    z[:,0,0] += np.arange(9)*.01
    z[3,1,1] += .026
    z[5,2,1] += .013
    return dict(state=z,goal=np.array([.48,.03]),ticks=np.arange(0,9,2),actions=np.zeros((4,5)))


def proposals():
    p = poses()
    q = p.copy()
    q[0,0] += .05
    a = dict(commands=[[.35,.03,.44,.03,.375]],path=[q.tolist()],body=0,
             raw_peaks_mm=[[r] for r in [12.,15.,14.,12.,16.]],sigma_mm=4.,cost_m=0.,feasible=True)
    b = deepcopy(a)
    b['commands'][0][3] += .006
    b['raw_peaks_mm'][2][0] = 19.
    return [a,b]


def args(pool=None):
    return (proposals() if pool is None else pool,poses(),poses(),np.array([.48,.03]),4,.34)


def network():
    net = train.fresh()
    net['actor'][1] = .3
    net['center'][1] = .25
    return dict(full=net,control=train.fresh())


class TestContact(TestCase):
    def test_stroke_limit_and_future_penalty(self):
        z = stream()
        labels = data.labels(z)
        np.testing.assert_allclose(labels[1][:2],[1.,26.])
        np.testing.assert_allclose(labels[2][:2],[0.,13.])
        for j in (1,2):
            actual = audit.labels(z,j)
            np.testing.assert_allclose(labels[j],[actual[k] for k in early.OUTPUTS[:3]])
            self.assertFalse(actual['success'])
        z['state'][-1,0,0] += .03
        changed = data.labels(z)
        self.assertLess(changed[1][2],labels[1][2])
        np.testing.assert_array_equal(changed[1][:2],labels[1][:2])

    def test_missing_tick_rejected(self):
        z = stream()
        z['ticks'][2] = z['ticks'][1]
        with self.assertRaises(ValueError):
            data.labels(z)
        with self.assertRaises(ValueError):
            audit.labels(z,1)

    def test_inputs_do_not_use_continuation_or_future(self):
        pool = proposals()
        x = early.features(*args(pool))
        for f in pool:
            f['path'].append((poses()+100.).tolist())
            f['commands'].append([0.]*5)
            f['cost_m'] = -100.
            f['raw_peaks_mm'] = [r+[500.] for r in f['raw_peaks_mm']]
        np.testing.assert_array_equal(x,early.features(*args(pool)))
        self.assertNotEqual(x[0,early.PEAK],x[1,early.PEAK])

    def test_finite_and_valid_push(self):
        pool,a,b,g,r,m = args()
        with self.assertRaises(ValueError):
            early.features(pool,a,b,g,2,m)
        pool[1]['sigma_mm'] = np.nan
        with self.assertRaises(ValueError):
            early.features(pool,a,b,g,r,m)

    def test_frontier_does_not_modify_feasibility(self):
        pool,a,b,g,r,m = args()
        pool[0]['feasible'] = False
        net = network()
        early.price(pool,net,a,b,g,r,m,'full')
        self.assertFalse(pool[0]['feasible'])
        self.assertTrue(pool[1]['feasible'])
        for f in pool:
            q = f['early124']
            self.assertEqual(q['fee_m'],f['cost_m'])
            self.assertLessEqual(abs(f['cost_m']),.016)
            self.assertEqual(q['alarm'],q['breach']>=.2 or q['peak_mm']>=17.)
        old = deepcopy(pool)
        early.price(pool,net,a,b,g,2,m,'full')
        self.assertEqual(pool,old)

    def test_safety_credit(self):
        q = dict(breach=np.array([.0,.20,.90]),peak_mm=np.array([8.,15.,24.]),
                 return_value=.1,advantage=0.)
        fee = early.cost(q)
        self.assertLess(fee[0],0.)
        self.assertLess(fee[0],fee[1])
        self.assertEqual(fee[2],.016)

    def test_paired_control_and_silent_ablation(self):
        pool,a,b,g,r,m = args()
        net = network()
        off,control = deepcopy(pool),deepcopy(pool)
        early.price(pool,net,a,b,g,r,m,'full')
        early.price(control,net,a,b,g,r,m,'nopair')
        early.price(off,net,a,b,g,r,m,'noearly')
        for f,c,s in zip(pool,control,off):
            self.assertEqual(c['early124']['advantage'],0.)
            self.assertNotEqual(f['early124']['advantage'],0.)
            self.assertFalse(s['early124']['alarm'])
            self.assertEqual(s['cost_m'],0.)
            for k in early.OUTPUTS[:3]:
                self.assertEqual(f['early124'][k],c['early124'][k])

    def test_ranking_uses_issued_command(self):
        pool,*tail = args()
        net = network()
        pred = {k:early.predict(v,pool,*tail) for k,v in net.items()}
        early.price(pool,net,*tail,'full')
        selected = int(np.argmin([f['cost_m'] for f in pool]))
        q = audit.rank(pool,selected,pred)
        self.assertEqual(q['actions'],2)
        self.assertEqual(q['without'],0)
        with self.assertRaises(ValueError):
            audit.rank(pool,1-selected,pred)
        pool[0]['early124']['peak_mm'] += .1
        with self.assertRaises(AssertionError):
            audit.rank(pool,selected,pred)


class TestPolicy(TestCase):
    def test_gradient_and_sign(self):
        x = np.array([[.3,.9],[-.2,-.4],[.8,-.4],[.2,.3]])
        w = np.array([.15,-.23])
        base = np.array([-1.,-2.,1.1,1.5])
        rewards = np.array([[1.,-.4],[.1,.9]])
        objective = lambda actor:train.paired_loss(actor,x,base,rewards)
        loss,g = objective(w)
        e = 1.e-6*np.eye(2)
        approx = np.array([(objective(w+d)[0]-objective(w-d)[0])/(2.e-6) for d in e])
        np.testing.assert_allclose(g,approx,atol=1.e-8,rtol=0.)
        self.assertLess(objective(w-.01*g)[0],loss)

    def test_no_policy_gradient_without_contrast(self):
        x = np.eye(2)
        for fees,r in [(np.zeros(2),[[.4,.4]]),(np.full(2,30.),[[1.,-.3]])]:
            loss,g = train.paired_loss(np.zeros(2),x,fees,np.array(r))
            np.testing.assert_allclose(g,0.,atol=1.e-14)
            self.assertAlmostEqual(loss,-np.mean(r))

    def test_reject_contaminated_data(self):
        old = data.Example(('old','low',26),0,'full',2,np.zeros(1),np.ones(3))
        with self.assertRaises(ValueError):
            train.optimize([old],[])
        with self.assertRaises(ValueError):
            train.optimize([],[(old,old)])

    def test_rollback(self):
        base = train.fresh()
        trial = deepcopy(base)
        trial['c'][1] += 100.
        x = early.features(*args())
        y = np.zeros((len(x),3))
        net,check = train.retain(base,trial,x,y,dict(old=np.ones(len(x),bool)))
        self.assertTrue(check['rollback'])
        self.assertIs(net,base)
        self.assertEqual(len(check['checks']),4)

    def test_arrivals_never_replayed_before_measurement(self):
        x = early.features(*args())
        pairs = []
        for i in range(12):
            pairs.append(tuple(data.Example(('new','low',i),3,arm,2,x[j],
                np.array([0.,8.,float(j) if i%2 else .01*j])) for j,arm in enumerate(('stay','swap'))))
        net,report = train.policy(train.fresh(),pairs,x)
        seen = []
        for r in report['rounds']:
            seen.extend(r['arrivals'])
            self.assertEqual(len(set(seen)),r['seen'])
            self.assertEqual(sum(j%2 for j in seen),r['contrast_replay'])
            self.assertLessEqual(r['checks'][-1]['mean_abs_shift_mm'],2.5)
            if r['previous_return'] is not None:
                self.assertGreaterEqual(r['checks'][-1]['old_return'],r['previous_return']-.01)
        self.assertEqual(sorted(seen),list(range(12)))
        self.assertTrue(np.isfinite(net['actor']).all())

    def test_matching_uses_rotation_and_both_neighbor_poses(self):
        before = dict(actual=dict(return_value=.3),action=[0.]*5,fee_m=dict(control=0.,full=0.))
        after = dict(actual=dict(return_value=.5),action=[.006,0.,0.,0.,0.],fee_m=dict(control=0.,full=-.002))
        a,b = poses(),poses()
        contrast = audit.contrast(dict(v120=before,full=after),[a,b])
        self.assertTrue(contrast['matched'] and contrast['distinct'])
        self.assertAlmostEqual(contrast['gain'],.2)
        b[2,0] += .003
        self.assertFalse(audit.contrast(dict(v120=before,full=after),[a,b])['matched'])
        b = poses()
        b[1,5:] = [np.sin(.05),np.cos(.05)]
        self.assertFalse(audit.contrast(dict(v120=before,full=after),[a,b])['matched'])

    def test_calibration_is_monotone_and_does_not_overwrite_input(self):
        net = train.fresh()
        x = early.features(*args())
        y = np.array([[0.,7.,-.5],[1.,23.,.5]])
        out = train.calibrate(net,x,y)
        self.assertTrue(np.all(out['calibration'][:,0]>0.))
        np.testing.assert_array_equal(net['calibration'],[[1.,0.]]*3)
        self.assertFalse(np.array_equal(net['calibration'],out['calibration']))

    def test_check_critic_equality(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bad = train.fresh()
            bad['c'][0] += .001
            for name,net in [('weights',train.fresh()),('control',bad)]:
                np.savez(root/(name+'.npz'),fields=early.FIELDS,outputs=early.OUTPUTS,**net)
            with self.assertRaisesRegex(ValueError,'share'):
                early.load(root/'weights.npz')
