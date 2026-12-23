"""V73/V76 inverse handoffs, directed obstacle moves and an adaptive verification budget."""
import numpy as np
from cycle_lab import library
from cycle_lab.search import Strategy as Compact,initialize,screen
from clearance_lab.search import Strategy as Adaptive
from terminal_lab.backward import sample
from reach_lab import contact
from . import backward


class Strategy(Compact):
    def __init__(self,state,origin,goal,layout,remaining,mode,mu):
        super().__init__(state,origin,goal,layout,remaining,mode,mu)
        self.inverse = remaining in (2,3) and mode!='noback'
        gap = np.linalg.norm(state[1:,:2]-goal,axis=1).min()
        miss = np.linalg.norm(state[0,:2]-goal)
        crowded = gap<.082 or mu>.37 or miss>.045
        self.level = ('fixed' if mode=='fixedbudget' else 'deep' if remaining<=2 and crowded
                      else 'light' if remaining==4 or (not crowded and miss<.027) else 'normal')

    def initial(self,geometry,cache,cap):
        u,body = Adaptive.initial(self,geometry,cache,cap)
        n = len(u)
        if self.active:
            a = library.propose(cache['strokes'],self.s,self.o,self.g,self.mu,geometry,self.left==1)
            u,body = np.vstack((u,a)),np.r_[body,np.zeros(len(a),int)]
        added = len(u)-n
        stage,moves = 0,0
        if self.inverse:
            via,aside,labels = backward.propose(self.s,self.o,self.g,geometry,self.layout,self.left)
            stage,moves = len(via),len(aside)
            u = np.vstack((u,via,aside))
            body = np.r_[body,np.zeros(stage,int),labels]
        elif self.left==1:
            # Last opportunity: displace the lever and add a small overdrive.
            p = self.s[0,:2]
            d = self.g-p
            turns = np.deg2rad(np.repeat([0,-8,8,-18,18],7))
            offsets = np.tile([0,.008,-.008,.018,-.018,.028,-.028],5)
            rays,ok = contact.rays(geometry,p,np.arctan2(*d[::-1])+turns,offsets,
                np.linalg.norm(d)*np.cos(turns)+.004+.005*self.terminal.mu)
            u,body = np.vstack((u,rays[ok])),np.r_[body,np.zeros(ok.sum(),int)]
        self.stats = dict(gpu=cache['device']=='cuda',generated=added,screened=len(u),
            kept=len(u),fork=False,tested_children=0,rotation=self.mode!='noworld',
            backward=self.inverse,budget_level=self.level,staging_rays=stage,move_rays=moves)
        if not len(u):
            return u,body
        value = screen(self.s,self.g,u,self.mu,cache['device'])
        order = np.argsort(value,kind='stable')
        quota = {'fixed':(23,33),'light':(22,35),'normal':(24,42),'deep':(26,48)}[self.level][int(cap==1)]
        target = np.flatnonzero(body==0)
        moving = np.flatnonzero(body!=0)
        # Keep directions that are weak in the direct-to-goal surrogate.
        ids = set(sample(moving,6 if self.inverse else 5))
        limit = len(ids)+quota
        ids.update(sample(target,quota//2))
        ids.update(order[(order>=n)&(order<n+added)][:2])
        ids.update(range(n+added,n+added+min(5,stage)))
        for i in order:
            if len(ids)>=limit:
                break
            if body[i]==0:
                ids.add(i)
        take = np.array(sorted(ids),int)
        self.stats['kept'] = len(take)
        return u[take],body[take]

    def reviews(self,cap,depth):
        if cap==1:
            return {'light':5,'normal':6,'deep':6,'fixed':4}[self.level]
        return (2,2,1,1)[depth-1]

    def advice(self,u,end,q,cache):
        penalty,recovery,raw = super().advice(u,end,q,cache)
        if self.inverse and self.left==3:
            drift = np.linalg.norm(end[:,1:,:2]-self.o[1:,:2],axis=2).max(1)
            gap = np.linalg.norm(end[:,1:,:2]-self.g,axis=2).min(1)
            clearance = gap-np.linalg.norm(self.s[1:,:2]-self.g,axis=1).min()
            penalty = penalty-.65*np.clip(clearance,0.,.014)*(drift<.018)
        return penalty,recovery,raw
