"""Protect the boundary between executed outcomes and forecast-only V47 alternatives."""
import unittest

import numpy as np
from scipy.special import expit

from passage_lab import policy as v45
from pose_lab.audit import read
from return_lab import learn, learn_data as replay, learn_fit as fit
from unified_lab.arm_score import _scan


class ReturnLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [learn.load(learn.DEFAULT.with_name(name)) for name in ('weights.npz','executed.npz')]
        cls.records = read(learn.DEFAULT.with_name('records.json'))
        with np.load(learn.DEFAULT.with_name('samples.npz'),allow_pickle=False) as z:
            cls.data = dict(z)
        src = replay.ROOT/'paired/low'
        cls.layout = _scan(src/'scan.npz',read(src/'manifest.json')['scan_sha256'])[2]
        cls.plans = read(src/'full-000.json')['plans']
        with np.load(src/'full-000.npz',allow_pickle=False) as z:
            cls.goal,cls.obs = z['goal'],z['observed']

    def test_prior_and_executed_row_match_online_feature_vector(self):
        plan = self.plans[1]
        state,reset = self.obs[1],self.obs[0]
        x = v45.features(state,reset,self.goal,np.array(plan['commands'][:1]),
                         np.array(plan['predicted'][:1]),self.layout,4)
        f = learn.embed(self.models[0],x,learn.progress(state,reset,self.goal))
        prior = v45.probabilities(v45.load(),x)
        np.testing.assert_allclose(expit(f[:,v45.WIDTH:v45.WIDTH+2]),prior,atol=1.e-12)
        i = next(k for k,r in enumerate(self.records['episodes']) if r['name'] == 'paired/low/full-000')
        mask = (self.data['episode'] == i) & (self.data['stroke'] == 1) & (self.data['finalist'] == -1)
        np.testing.assert_allclose(self.data['x'][mask],f,atol=1.e-12)

    def test_alternatives_deduplicate_and_exclude_executed_first_command(self):
        def proposal(first, cost, ok=True):
            return dict(commands=[[first,0.,1.,1.,.5],[cost,0.,1.,1.,.5]],cost_m=cost,feasible=ok)
        rows = [proposal(1,.0),proposal(2,.03),proposal(2,.01),proposal(3,.01,False)]
        self.assertEqual(replay.alternatives(rows,rows[0]['commands'][0]),[2])
        self.assertEqual(replay.alternatives([],rows[0]['commands'][0]),[])

    def test_terminal_branch_uses_predicted_outcome_and_no_spare_pushes(self):
        state = self.obs[0].copy()
        goal = state[0,:2]+np.array([.04,0.])
        f = dict(path=[state],predicted_hit_mass=.25,peak_mm=19.)
        values = replay.continuation(f,1,state,goal,self.layout,None,.1)
        np.testing.assert_allclose(values,[.25,.75])
        f['peak_mm'] = 21.
        with self.assertRaises(ValueError):
            replay.continuation(f,1,state,goal,self.layout,None,.1)

    def test_batched_cost_and_last_push_bounds(self):
        finalists = self.plans[1]['horizon']['finalists']
        u = np.array([r['commands'][0] for r in finalists])
        p = np.array([r['path'][0] for r in finalists])
        for model in self.models:
            def cost(a,b,t):
                return learn.cost(model,self.obs[1],self.obs[0],self.goal,a,b,self.layout,t)
            scores = cost(u,p,4)
            self.assertEqual(scores.shape,(len(finalists),))
            self.assertTrue(np.isfinite(scores).all())
            self.assertLessEqual(np.abs(scores).max(),.012)
            self.assertLessEqual(np.abs(cost(u,p,1)).max(),.003)
            np.testing.assert_allclose(scores,[cost(a[None],b[None],4)[0] for a,b in zip(u,p)],atol=1.e-12)
            with self.assertRaises(ValueError):
                cost(u,p,0)

    def test_branch_mass_and_executed_targets(self):
        data = self.data
        grouped = {}
        for i,key in enumerate(zip(data['episode'],data['stroke'])):
            grouped.setdefault(key,[]).append(i)
        for (e,_),ix in grouped.items():
            episode = self.records['episodes'][e]
            real = data['finalist'][ix] == -1
            self.assertEqual(real.sum(),1)
            np.testing.assert_array_equal(data['y'][ix][real][0],
                                          [episode['success'],episode['undershoot']])
            if len(ix) > 1:
                self.assertAlmostEqual(data['weight'][ix][~real].sum(),.10 if episode['success'] else .35)
        self.assertTrue(np.all(data['y'].sum(1) <= 1.+1.e-12))

    def test_training_ignores_test_rows_and_validation_branches(self):
        data = self.data
        mask = (data['part'] == 2) | ((data['part'] == 1) & (data['finalist'] != -1))
        changed = dict(data,x=data['x'].copy(),y=data['y'].copy())
        changed['x'][mask] *= -1.
        changed['y'][mask] = 0.
        for i,ref in enumerate(self.models):
            rerun,_ = fit.fit(changed,i == 0)
            for k,v in rerun.items():
                np.testing.assert_allclose(v,ref[k],atol=1.e-7,rtol=1.e-5)

    def test_no_layout_leakage(self):
        data = self.data
        for g in np.unique(data['group']):
            self.assertEqual(len(set(data['part'][data['group'] == g])),1)
        bad = dict(data,part=data['part'].copy())
        bad['part'][0] = (bad['part'][0]+1)%3
        with self.assertRaises(ValueError):
            fit.train(bad,self.records)

    def test_offline_ablation_ignores_synthetic_targets(self):
        data = self.data
        changed = dict(data,y=data['y'].copy())
        changed['y'][data['finalist'] >= 0] = 0.
        rerun,_ = fit.fit(changed,False)
        for k,v in rerun.items():
            np.testing.assert_allclose(v,self.models[1][k],atol=1.e-7,rtol=1.e-5)
        self.assertGreater(np.linalg.norm(self.models[0]['w']-self.models[1]['w']),1.e-6)

    def test_frozen_transfer_reads_only_recorded_actions(self):
        from return_lab import learn_transfer
        src = replay.ROOT/'paired/low'
        scan = _scan(src/'scan.npz',read(src/'manifest.json')['scan_sha256'])
        reset,goal,_ = replay.robot.protocol('paired')[2]('low')[0]
        rows,ignored = learn_transfer.observed(src,0,'low',scan,reset,goal,mode='full')
        self.assertEqual(len(rows)+ignored,len(self.obs)-2)
        data = tuple(np.stack(items) for items in zip(*[(0,*r) for r in rows]))
        summary = learn_transfer.summarize(data,dict(branches=self.models[0],executed=self.models[1]))
        self.assertEqual(summary['actions'],len(rows))
        self.assertEqual(summary['eligible_layouts'],1)
        self.assertEqual(summary['scores']['branches']['joint']['n'],len(rows))
