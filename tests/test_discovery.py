"""V49 intervention and self-supervision tests. No simulator or V49 captures required."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from discovery_lab import ablation,model,planner,robot,score
from object_lab.observations import digest
from pose_lab.audit import read
from reach_lab.residual import yaw,wrap


class Discovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = robot.MODEL.parents[1]/'paired/low/full-000'
        cls.records = read(src.with_suffix('.json'))['plans']
        with np.load(src.with_suffix('.npz'),allow_pickle=False) as z:
            cls.obs,cls.goal = z['observed'],z['goal']

    def setUp(self):
        self.cmd = np.asarray(self.records[1]['commands'][0])
        self.pred = np.asarray(self.records[1]['predicted'][0])
        self.x = model.features(self.obs[1],self.cmd,self.pred)

    def test_independent_and_deterministic_schedule(self):
        self.assertEqual(robot.independence()['v49'],28)
        for split in robot.SPLIT:
            schedule = robot.schedule(split)
            self.assertNotEqual(schedule['seeds']['test'],schedule['seeds']['explore'])
            self.assertEqual(schedule['recordings'][8],'test-000')
            self.assertEqual(schedule['recordings'][-1],'test-005')

    def test_ridge_update_matches_batch_and_reduces_novelty(self):
        m = model.Residual()
        np.testing.assert_allclose(m.predict(self.x,self.cmd,self.pred),self.pred)
        initial = m.novelty(self.x)
        X = np.stack([self.x,.5*self.x])
        Y = np.array([[.40,.02,-1.],[.002,-.001,.02]])
        for x,y in zip(X,Y):
            m.update(x,y)
        w = np.linalg.solve(X.T@X+model.RIDGE*np.eye(model.WIDTH),X.T@Y.clip(-2*model.CAP,2*model.CAP))
        np.testing.assert_allclose(m.weights(),w,atol=1.e-12)
        self.assertLess(m.novelty(self.x),initial)
        self.assertEqual(m.count,2)
        m.freeze()
        with self.assertRaises(RuntimeError):
            m.update(X[0],Y[0])
        with self.assertRaises(ValueError):
            m.rhs[0,0] = 1.

    def test_target_rotation_uses_wrapped_yaw_and_stationary_neighbors(self):
        s = self.pred.copy()
        a,b = np.deg2rad([179.,-179.])
        s[0,3:] = [0.,0.,np.sin(a/2),np.cos(a/2)]
        after = s.copy()
        after[0,3:] = [0.,0.,np.sin(b/2),np.cos(b/2)]
        after[0,:2] += [.001,-.002]
        y = model.label(self.cmd,s,after)
        self.assertAlmostEqual(y[2],np.deg2rad(2.))
        m = model.Residual()
        m.update(self.x,y)
        corrected = m.predict(self.x,self.cmd,s)
        np.testing.assert_array_equal(corrected[1:],s[1:])
        self.assertGreater(wrap(yaw(corrected[0])-yaw(s[0])),0.)
        self.assertAlmostEqual(np.linalg.norm(corrected[0,3:]),1.)
        self.assertGreater(corrected[0,0],s[0,0])

    def test_exploration_respects_band_and_hard_constraints(self):
        def item(i,sigma,body=0,cost=0.,ok=True):
            u = self.cmd.copy()
            u[:4] += i*.0005
            return dict(body=body,cost_m=cost,feasible=ok,sigma_mm=sigma,
                        commands=[u.tolist()],path=[self.pred.tolist()])
        h = dict(selected=0,finalists=[item(0,0.),item(1,11.,ok=False),item(2,11.,body=1),
                                     item(3,11.,cost=.013),item(4,8.,cost=.001),item(4,9.,cost=.003)])
        winner,options = planner.choose(h,self.obs[1],self.goal,model.Residual())
        self.assertEqual([r['index'] for r in options],[0,4])
        self.assertEqual(winner,4)
        h['selected'] = 2
        self.assertEqual(planner.choose(h,self.obs[1],self.goal,model.Residual()),(2,[]))

    def test_frozen_controller_cannot_change_v46_action_or_servo(self):
        agent = planner.Agent()
        with self.assertRaises(RuntimeError):
            agent.begin('test',0)
        agent.model.update(self.x,np.array([.004,.004,.02]))
        agent.model.freeze()
        agent.begin('test',0)
        original = deepcopy(self.records[1])
        with patch.object(planner.baseline,'plan',return_value=deepcopy(original)) as base:
            output = agent.plan(self.obs[1],self.goal,4,[None,None,{}],None,'test',[None])
        self.assertEqual(base.call_args.args[-2],'full')
        adapted = output.pop('visual_model')
        self.assertNotEqual(adapted['pose'],original['predicted'][0])
        self.assertEqual(output,original)
        agent.finish(self.obs[2])
        self.assertEqual(agent.model.count,1)
        self.assertEqual(agent.feedback,[])
        with self.assertRaises(RuntimeError):
            agent.begin('explore',1)

    def test_last_command_label_is_ingested_once_and_lost_pose_is_skipped(self):
        agent = planner.Agent()
        for i in (0,1):
            agent.begin('explore',i)
            with patch.object(planner.baseline,'plan',return_value=deepcopy(self.records[1])):
                agent.plan(self.obs[1],self.goal,4,[None,None,{}],None,'explore',[None])
            self.assertEqual(agent.model.count,i)
            after = self.obs[2] if not i else np.full_like(self.obs[2],np.nan)
            agent.finish(after)
        self.assertEqual(agent.model.count,1)
        self.assertIsNone(agent.feedback[-1]['observed_residual'])
        self.assertEqual(len(agent.feedback),2)

    def test_passive_keeps_actions_and_uses_only_exploration_layouts(self):
        schedule = robot.schedule('low',passive=True)
        self.assertEqual(schedule['recordings'],robot.schedule('low')['recordings'][:8])
        self.assertNotIn('test',schedule['seeds'])
        agent = planner.Agent(passive=True)
        agent.begin('explore',0)
        original = deepcopy(self.records[1])
        with patch.object(planner.baseline,'plan',return_value=deepcopy(original)):
            output = agent.plan(self.obs[1],self.goal,4,[None,None,{}],None,'explore',[None])
        output.pop('visual_model')
        self.assertEqual(output,original)
        agent.finish(self.obs[2])
        self.assertEqual(agent.model.count,1)
        self.assertEqual(len(agent.feedback),1)

    def test_matching_uses_first_available_valid_labels_and_freezes(self):
        labels = [dict(x=self.x.tolist(), observed_residual=v)
                  for v in (None,[.002,0.,0.],[0.,.001,.04])]
        m = ablation.fit(labels,1)
        self.assertTrue(m.frozen)
        self.assertEqual(m.count,1)
        np.testing.assert_allclose(m.rhs,np.outer(self.x,[.002,0.,0.]))
        with self.assertRaises(ValueError):
            ablation.fit(labels,3)
        with self.assertRaises(ValueError):
            ablation.estimates(None,dict(phase='test'),dict(active=model.Residual()))

    def test_collection_comparison_sign_and_action_weight(self):
        def rec(n):
            return dict(passive=dict(xy_mm=n,rotation_deg=n),
                        active=dict(xy_mm=2.,rotation_deg=1.))
        rows = [dict(split='low',actions=[rec(4.)]*3),dict(split='high',actions=[rec(0.)])]
        result = ablation.difference(rows,'passive','active')
        self.assertEqual(result['xy_mm']['passive'],3.)
        self.assertEqual(result['xy_mm']['reduction'],1.)
        self.assertEqual(result['rotation_deg']['ci95'],[2.,2.])

    def test_frozen_training_audit_rejects_changed_labels(self):
        agent = planner.Agent()
        agent.model.freeze()
        with TemporaryDirectory() as d:
            src = Path(d)
            np.savez_compressed(src/'weights.npz',**agent.model.snapshot())
            (src/'labels.json').write_text('[]')
            freeze = dict(weights=digest(src/'weights.npz'),labels=digest(src/'labels.json'),
                          updates=0,after=8)
            (src/'freeze.json').write_text(json.dumps(freeze))
            score.verify_freeze(src,agent,dict(freeze=freeze))
            (src/'labels.json').write_text('[{}]')
            with self.assertRaises(ValueError):
                score.verify_freeze(src,agent,dict(freeze=freeze))

    def test_paired_layout_bootstrap_keeps_negative_effects(self):
        def row(split,n):
            a = dict(body=0,choice=False,changed=False,contact=True,
                     v46=dict(xy_mm=4.,rotation_deg=1.),learned=dict(xy_mm=2.,rotation_deg=2.))
            return dict(split=split,strokes=n+1,actions=[a]*n,decisions=n+1,
                        joint=False,peak_mm=11.,servo_frames=2)
        report = score.summarize([row('low',3),row('high',1)])
        self.assertEqual(report['target_actions'],4)
        self.assertEqual(report['errors']['xy_mm']['ci95'],[2.,2.])
        self.assertEqual(report['errors']['rotation_deg']['ci95'],[-1.,-1.])
