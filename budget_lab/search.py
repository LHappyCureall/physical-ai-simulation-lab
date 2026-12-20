"""Limit physical expansions before verification and aim through the final shortfall."""
import numpy as np

from passage_lab import planner as base, policy
from reach_lab import contact, planner as reach
from terminal_lab.backward import Terminal, sample


def trim(u,body,ntarget,nmove):
    keep = [sample(np.flatnonzero(body==0),ntarget), sample(np.flatnonzero(body!=0),nmove)]
    ids = np.sort(np.concatenate(keep))
    return u[ids],body[ids]


def follow_through(state,goal,geometry,mu):
    """Sample several extra millimeters of final drive. No unchecked servo extension."""
    p = state[0,:2]
    d = goal-p+.003*contact.away_from_neighbor(state,goal)
    turn = np.deg2rad(np.repeat([-14,-5,0,5,14],4))
    angle = np.arctan2(d[1],d[0])+turn
    lever = np.tile([-.014,-.004,.004,.014],5)
    extra = .001*np.tile([6.,3.,8.,5.],5)+.002*mu
    rays,ok = contact.rays(geometry,p,angle,lever,np.linalg.norm(d)*np.cos(turn)+extra)
    return rays[ok]


class Strategy:
    def __init__(self,state,origin,goal,layout,remaining,mode,mu):
        self.s,self.o,self.g,self.layout = state,origin,goal,layout
        self.left,self.fast,self.joint = remaining,mode!='nospeed',remaining==2
        self.terminal = Terminal(state,origin,goal,layout,remaining,mode,mu) if remaining<=2 else None

    def settings(self):
        return dict(compact=self.fast,**(self.terminal.settings() if self.terminal else {}))

    def initial(self,geometry,cache,cap):
        if self.terminal:
            u,body = self.terminal.initial(geometry,cache,cap)
            if self.left==1:
                extra = follow_through(self.s,self.g,geometry,self.terminal.mu)
                if self.fast:
                    u,body = trim(u,body,42,0)
                return np.vstack((u,extra)),np.r_[body,np.zeros(len(extra),int)]
            return trim(u,body,31,6) if self.fast else (u,body)
        u,body = base.initial(self.s,self.g,geometry,cache,cap,False)
        return trim(u,body,32 if cap>1 else 54,10) if self.fast else (u,body)

    def advice(self,u,end,q,cache):
        if self.terminal:
            return self.terminal.advice(u,end,q,cache)
        raw = policy.cost(cache['improve'],self.s,self.o,self.g,u,end,self.layout,self.left)
        bend = reach._routes(end,self.s,self.g)
        moved = np.linalg.norm(end[:,1:,:2]-self.o[1:,:2],axis=-1).max(1)
        bonus = .006*np.clip((.012-moved)/.008,0.,1.)*np.clip((bend-.005)/.012,0.,1.)
        return raw-bonus,q,raw

    def assess(self,*args):
        return (self.terminal.assess if self.terminal else base.assess)(*args)

    def log(self,row,adjust,raw):
        if self.terminal:
            self.terminal.log(row,adjust,raw)

    def reviews(self,cap,depth):
        if not self.fast:
            return 6 if cap==1 else ((3,3) if self.joint else base.REVIEW)[depth-1]
        return 5 if cap==1 else ((3,2) if self.joint else (2,2,1,1))[depth-1]

    def children(self,layer,paths,safe,rank,depth):
        if self.fast and depth>3:
            return None
        if self.terminal:
            result = self.terminal.children(layer,paths,safe,rank,depth)
        else:
            result = base.extend(layer,paths,safe,rank,self.s,self.g,self.o,self.layout,depth,'full')
        if result is None or not self.fast:
            return result
        u,parents = result
        # Spread child slots over the parent list, preserving both turning senses.
        ids = sample(np.arange(len(u)),23 if depth==2 else 11)
        if self.terminal:
            self.terminal.parents = len(set(parents[i] for i in ids))
        return u[ids],[parents[i] for i in ids]
