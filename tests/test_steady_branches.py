import unittest
from unittest.mock import patch

import numpy as np
from steady_lab import branches as b,interventions as audit


class Branches(unittest.TestCase):
    def test_splits(self):
        train,check = set(),set()
        for stage in b.FORKS:
            sources = b.schedule(stage)
            self.assertEqual(len(set(sources)),b.N)
            self.assertTrue(set(b.HOLDOUT)<=set(sources))
            train.update(set(sources)-set(b.HOLDOUT))
            check.update(set(sources)&set(b.HOLDOUT))
        self.assertFalse(train&check)

    @patch('steady_lab.interventions.checkpoint',return_value='same')
    def test_prefix_excludes_future(self,_):
        z = dict(ticks=np.array([0,4,9,12]))
        for key in ('state','tcp','q','contact','phase','command_id','paddle','observed','actions','depth','rgb'):
            z[key] = np.arange(13.)
        for key in ('servo','pre','aux'):
            z[key+'_ticks'] = np.array([5,8,10])
            z[key+'_pose'] = np.arange(3.)
        a,c = (audit.history(z,{},i) for i in (1,2))
        z['state'][10] += 2
        z['servo_pose'][2] *= -1
        self.assertEqual(c,audit.history(z,{},2))
        z['servo_pose'][1] += 1
        self.assertNotEqual(c,audit.history(z,{},2))
        self.assertEqual(a,audit.history(z,{},1))
        z['servo_pose'][1] -= 1
        z['paddle'][8] += .05
        self.assertNotEqual(c,audit.history(z,{},2))

    def test_fork_requires_same_body_and_clearance(self):
        p = dict(descent128=dict(proposed=0,rows=[]),horizon=dict(finalists=[]))
        for x,body,blocked in ((0.,0,False),(.03,1,False),(.02,0,True),(.001,0,False)):
            p['descent128']['rows'].append(dict(blocked=blocked))
            p['horizon']['finalists'].append(dict(commands=[[x,0,0,0,.4]],body=body,feasible=True))
        self.assertIsNone(b.options(p))
        p['descent128']['rows'][2]['blocked'] = False
        self.assertEqual(b.options(p),[0,2])
