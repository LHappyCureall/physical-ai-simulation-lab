"""Third-push interventions require measured returns and never bypass verification."""
import unittest
from unittest.mock import patch

import numpy as np

from pivot_lab import actor,actor_train


def sample():
    state = np.array([[.45, .05], [.52, -.02], [.55, -.08]])
    origin = state.copy()
    origin[0] -= [.06, .005]
    goal = np.array([.50, .067])
    commands = np.array([[.37,.05,.45,.05,.41],[.37,.055,.45,.055,.41]])
    return state,origin,goal,.33,commands


def group(k):
    z = actor.context(*sample())[0]
    return dict(case=k,complete=True,features=z.tolist(),actions=[
        dict(reward=r,success=r>0,breach=False) for r in (0.,-.6,.8)])


class ActorLearning(unittest.TestCase):
    def test_soft_policy_gradient(self):
        x = actor.design(actor.context(*sample()))
        r = np.array([[0., .1, -.2], [-.3, .8, .1]])
        w = np.linspace(-.3,.3,actor.N_FEATURES)
        value,g = actor_train.objective(w,x,r)
        self.assertTrue(np.isfinite(value))
        def loss(v):
            return actor_train.objective(v,x,r)[0]
        diff = [(loss(w+d)-loss(w-d))/(2.e-6) for d in np.eye(len(w))*1.e-6]
        np.testing.assert_allclose(g,diff,atol=1.e-8)
        # Within-state baselines cannot change the update.
        np.testing.assert_allclose(actor_train.objective(w,x,r+np.array([[2.],[5.]]))[1],g)

    def test_unexecuted_interventions_are_not_negative_rewards(self):
        good = dict(applied=True,miss_mm=10.,peak_mm=20.,strokes=4,success=True)
        self.assertRaises(ValueError,actor_train.reward,dict(good,applied=False))
        self.assertRaises(ValueError,actor_train.reward,dict(good,success=False))
        self.assertLess(actor_train.reward(dict(good,success=False,peak_mm=20.1)),
                        actor_train.reward(good))

    def test_holdout_and_incomplete_groups_excluded(self):
        full = [group(i) for i in range(5)]
        partial = dict(group(1),complete=False,actions=None)
        holdout = dict(group(5),actions=None)
        net,rounds = actor_train.optimize(full+[partial,holdout])
        self.assertEqual([r['previous'] for r in rounds],[0,2,4])
        self.assertEqual(len(net['bank']),10)
        self.assertTrue(all(r['objective_after']>=r['objective_before'] for r in rounds))
        pick,_,_ = actor.choose(net,actor.context(*sample()))
        self.assertEqual(pick[0],2)
        self.assertFalse(actor_train.retention(dict(groups=3)))
        center = dict(successes=2,breaches=1,mean_return=.4)
        self.assertTrue(actor_train.retention(dict(groups=4,center=center,chosen=center)))
        for bad in (dict(successes=1),dict(breaches=2),dict(mean_return=.399)):
            self.assertFalse(actor_train.retention(dict(groups=4,center=center,chosen=dict(center,**bad))))

    def test_mirror_equivariance(self):
        state,origin,goal,mu,u = sample()
        mirror = np.array([1.,-1.])
        x = actor.context(*sample())
        y = actor.context(state*mirror,origin*mirror,goal*mirror,mu,u*[1.,-1.,1.,-1.,1.])
        w = np.linspace(0.,1.,actor.N_FEATURES)
        p = actor.policy(w,actor.design(x))
        q = actor.policy(w,actor.design(y))
        np.testing.assert_allclose(p[:,[0,2,1]],q)
        np.testing.assert_allclose(p.sum(axis=1),1.)


class ActorSearch(unittest.TestCase):
    def setUp(self):
        self.s,self.o,self.g,self.mu,self.u = sample()
        self.x = actor.context(*sample())
        self.net = actor_train.calibration(self.x,np.r_[8.,np.zeros(actor.N_FEATURES-1)])

    def test_unsupported_and_uncertain_candidates_stay_centered(self):
        net = dict(self.net,bank=np.ones_like(self.x)*10.)
        self.assertFalse(actor.choose(net,self.x)[0].any())
        ambiguous = dict(self.net,weights=np.r_[np.zeros(actor.ODD),1.,0.,0.,0.])
        self.assertFalse(actor.choose(ambiguous,self.x)[0].any())

    def test_alternative_when_modal_policy_is_center(self):
        net = dict(self.net,weights=np.r_[.5,np.zeros(actor.N_FEATURES-1)])
        self.assertFalse(actor.choose(net,self.x)[0].any())
        self.assertTrue((actor.choose(net,self.x,alternative=True)[0]==2).all())
        net['weights'] *= 0.
        self.assertFalse(actor.choose(net,self.x,alternative=True)[0].any())

    @patch('pivot_lab.actor.contact.screen')
    def test_preserve_start_duration_and_geometric_screen(self,screen):
        screen.return_value = np.array([False,True])
        info = actor.trace(False)
        actor.propose(self.net,self.s,self.o,self.g,self.mu,None,self.u,np.array([0,0]),
                      np.array([0.,9.]),info)
        self.assertEqual(info['indices'],[1])
        self.assertEqual(info['left_mm'],[4.])
        np.testing.assert_allclose(np.subtract(info['commands'],info['parents']),[[0.,0.,0.,.004,0.]])
        self.assertEqual(info['screened'],1)

    @patch('pivot_lab.actor.contact.screen')
    def test_exclude_duplicates_and_neighbors(self,screen):
        screen.return_value = np.array([True])
        moves = np.vstack((self.u[0],actor.variant(self.u[0],4.)))
        info = actor.trace(False)
        actor.propose(self.net,self.s,self.o,self.g,self.mu,None,moves,np.array([0,1]),
                      np.zeros(2),info)
        self.assertEqual(info['eligible'],1)
        self.assertEqual(info['commands'],[])

    def test_noactor_and_other_pushes(self):
        commands = self.u
        class Parent:
            def initial(self,*args):
                return commands, np.zeros(len(commands),int)
            def settings(self):
                return {}
        class Search(actor.Strategy,Parent):
            pass
        for remaining,off in ((3,True),(4,False),(2,False),(1,False)):
            strategy = Search()
            strategy.remaining = remaining
            moves,_ = strategy.initial(None,dict(disable134=off),2)
            self.assertIs(moves,commands)
            self.assertEqual(strategy.settings()['actor134']['commands'],[])
