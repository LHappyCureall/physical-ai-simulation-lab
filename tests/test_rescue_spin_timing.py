"""Exercise measured momentum labels and independent chosen-action warning checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires CPU PyTorch')
class IndependentAudit(TestCase):
    def setUp(self):
        from rescue_lab import spin_windows,spin_audit
        self.windows,self.audit = spin_windows,spin_audit
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)/'paired'/'east'
        self.folder.mkdir(parents=True)

    def test_peak_samples_are_confined_to_each_stroke(self):
        path = self.folder/'full-000'
        props = dict(inertias_kg_m2=[(.001*np.eye(3)).ravel().tolist()])
        path.with_suffix('.json').write_text(json.dumps(dict(properties=props)))
        state = np.zeros((121,3,13))
        state[:,:,6] = 1.
        state[:,0,12] = np.arange(121)
        state[60:,0,12] *= -1.
        state[60,0,12] = -130.
        np.savez(path.with_suffix('.npz'),hz=240,state=state,ticks=[0,60,120],
                 actions=np.zeros((2,5)),observed=np.ones((3,3,7)),paddle=np.ones((120,3)))
        profiles,_,_,hand = self.windows.trajectory(path)
        np.testing.assert_allclose(profiles[0],[35.,41.,47.,53.,59.,59.,59.,59.,59.])
        np.testing.assert_allclose(profiles[1],[-130.,-130.,-130.,-130.,-130.,-66.,-72.,-78.,-84.])
        np.testing.assert_allclose(hand,[180.,180.])
        from rescue_lab.spin_timing import profile_masks
        a,b = profile_masks(path)
        np.testing.assert_array_equal(a,[True]*5+[False]*4)
        np.testing.assert_array_equal(b,[False]*4+[True]*5)

    def test_reversal_needs_two_resolved_spins(self):
        from rescue_lab.spin_timing import direction
        def step(old,new,estimate):
            return dict(preceding_measured=old,preceding_peak=old,peak_measured=new,
                        peak=estimate,peak_no_sensor=estimate,peak_no_history=estimate,prior_peak=new)
        scores = direction([step(.1,-.1,-.3),step(.4,.2,-.2),step(.01,-.03,-.04),
                            step(-.1,.5,-.1),step(.2,-.001,.2)])
        self.assertEqual(scores['resolved'],4)
        self.assertEqual(scores['pairs'],3)
        self.assertEqual(scores['reversals'],2)
        self.assertEqual(scores['true_positive'],1)
        self.assertEqual(scores['missed'],1)
        self.assertEqual(scores['false_positive'],1)

    def fake(self,changed=None):
        plans,windows = [{}],[]
        for k,source in enumerate(('ranked','shortcut','single')):
            pred = dict(radius_deg=14.+k*3.,tail_prob=.16 if not k else .04)
            flag = dict(source=source,**pred)
            if k==1 and changed:
                flag.update(changed)
            queue = [dict(feasible=True),dict(feasible=source!='single')]
            h = dict(warning=flag,finalists=queue,tandem=dict(world_skipped=source=='shortcut'))
            plans.append(dict(horizon=h))
            windows.append(dict(push=k+2,steps=[pred]))
        (self.folder/'full-000.json').write_text(json.dumps(dict(plans=plans)))
        cases = [dict(split='east',case=0,windows=windows)]
        stats = dict(online_matches=1,issued=3)
        self.audit.warning_checks(self.folder.parents[1],'paired','full',cases,stats)
        return stats

    def test_every_winner_checked(self):
        report = self.fake()
        self.assertEqual(report['winner'],3)
        self.assertEqual(report['warning_flags'],dict(ranked=1,shortcut=0,single=1))
        with self.assertRaises(ValueError):
            self.fake(dict(source='single'))
        with self.assertRaises(AssertionError):
            self.fake(dict(tail_prob=.09))

    def test_actually_removed_pathways(self):
        from rescue_lab import spin,spin_fit,spin_timing
        net = spin.load()
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as data:
            args = [data[k][:5] for k in spin_fit.INPUTS]
            past = [data[k][:5] for k in spin.PAST]
        s = spin.signals(net['prior'],*args)
        o = spin.observe(*past,args[3])
        z = spin.predict(net,s,o)
        tests,blank,quiet = spin_timing.ablate(net,s,o,z)
        np.testing.assert_array_equal(tests['v111'],z['shift'])
        for row in (blank,quiet):
            np.testing.assert_array_equal(row['observed'],np.zeros_like(row['observed']))
        self.assertGreater(abs(blank['prob']-quiet['prob']).max(),1.e-7)
        np.testing.assert_array_equal(tests['no_integral'][:,:2],z['shift'][:,:2])
        self.assertGreater(abs(tests['no_integral'][:,2:]-z['shift'][:,2:]).max(),1.e-7)
        self.assertTrue(all(np.all(np.isfinite(y)) for y in tests.values()))
