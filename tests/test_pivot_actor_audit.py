"""V136 replay attribution tests for the V134 return-trained proposer."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from pivot_lab import actor,actor_audit


class ActionAudit(unittest.TestCase):
    def setUp(self):
        self.state = np.array([[.45,.05],[.52,-.02],[.55,-.08]])
        self.goal = np.array([.5,.067])
        self.u = np.array([[.37,.05,.45,.05,.41]])
        mu = np.float32(.2881467938423157)
        x = actor.context(self.state,self.state,self.goal,mu,self.u)
        self.net = dict(weights=np.r_[7.,np.zeros(actor.N_FEATURES-1)],bank=x,radius=.8)
        log = actor.trace(False)
        with patch('pivot_lab.actor.contact.screen',return_value=np.array([True])):
            actor.propose(self.net,self.state,self.state,self.goal,mu,None,self.u,np.zeros(1,int),
                          np.zeros(1),log)
        self.assertEqual(len(log['commands']),1)
        self.cmd = log['commands'][0]
        verified = dict(commands=[self.cmd],body=0,feasible=True)
        other = dict(commands=self.u.tolist(),body=0,feasible=True)
        self.p = dict(estimated_friction=float(mu),commands=[self.cmd],
                      horizon=dict(actor134=log,finalists=[verified,verified,other]),
                      descent128=dict(proposed=0,selected=0,rows=[
                          dict(blocked=False,total_m=c) for c in (0.,.003,.005)]))

    def check(self,p):
        with patch('pivot_lab.actor_audit.contact.frame',return_value=None), \
             patch('pivot_lab.actor_audit.contact.screen',return_value=np.array([True])):
            return actor_audit.review(p,self.state,self.state,self.goal,None,self.net)

    def test_count_first_contact_once_and_replay_fee(self):
        out = self.check(self.p)
        self.assertEqual(len(out['offers']),1)
        self.assertTrue(out['offers'][0]['issued'])
        self.assertAlmostEqual(out['fallback']['change_mm'],4.)
        self.assertAlmostEqual(out['fallback']['margin_mm'],5.)

    def test_withdrawal_is_not_execution(self):
        self.p['descent128']['selected'] = None
        self.p['commands'] = []
        out = self.check(self.p)
        self.assertTrue(out['offers'][0]['proposed'])
        self.assertFalse(out['offers'][0]['issued'])

    def test_rejected_primary_and_retry(self):
        p = deepcopy(self.p)
        primary = deepcopy(p['horizon'])
        for q in primary['finalists']:
            q['feasible'] = False
        p['horizon']['rescue'] = dict(primary=primary)
        out = self.check(p)
        self.assertTrue(out['offers'][0]['verified'])
        self.assertFalse(out['offers'][0]['feasible'])
        self.assertFalse(out['offers'][0]['issued'])

    def test_reject_bad_parent_and_contradictory_dispatch(self):
        changed = deepcopy(self.p)
        changed['horizon']['actor134']['parents'][0][2] += .001
        self.assertRaises(ValueError,self.check,changed)
        self.p['commands'] = []
        self.assertRaises(ValueError,self.check,self.p)
