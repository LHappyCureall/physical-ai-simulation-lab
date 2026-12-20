"""Spend computation on fourth-push alternatives, then compress the final search."""
import numpy as np

from clearance_lab.search import Strategy as Earlier
from reach_lab import contact,planner as reach
from terminal_lab.backward import sample
from . import rotation


def finish_rays(pose,goal,layout,mu):
    delta = goal-pose[0,:2]
    phi = np.arctan2(delta[1],delta[0])
    turn = np.deg2rad(np.repeat([0.,-12.,12.,-26.,26.],5))
    lever = np.tile([0.,-.009,.009,-.021,.021],5)
    travel = np.linalg.norm(delta)*np.cos(turn)+.002+mu*.004
    u,ok = contact.rays(contact.frame(pose,layout),pose[0,:2],phi+turn,lever,travel)
    return u[ok]


class Strategy(Earlier):
    def __init__(self,*args):
        super().__init__(*args)
        self.fork = self.left==2 and args[5]!='nofork'
        self.correct = args[5]!='norotation'
        self.context = None
        self.tried = 0

    def initial(self,geometry,cache,cap):
        self.context = cache['rotation'],cache['last_impulse']
        u,body = super().initial(geometry,cache,cap)
        if self.left==1:
            # Carry a feasible planned continuation, then cover the whole library.
            ids = sample(np.arange(len(u)),36)
            return u[ids],body[ids]
        return u,body

    def settings(self):
        return dict(**super().settings(),fork=self.fork,rotation=self.correct,
                    tested_children=self.tried)

    def reviews(self,cap,depth):
        if self.left==1:
            return 4
        if self.fork:
            return 3 if depth==1 else 4
        return super().reviews(cap,depth)

    def children(self,layer,paths,safe,rank,depth):
        if not self.fork:
            return super().children(layer,paths,safe,rank,depth)
        end = paths[:,0,0].copy()
        if self.correct:
            weights,(mu,mass,impulse) = self.context
            for i in np.flatnonzero(safe):
                end[i] = rotation.apply(weights,self.s,layer.commands[i],end[i:i+1],mu,mass,impulse)[0][0]
        miss = np.linalg.norm(end[:,0,:2]-self.g,axis=1)
        ids = np.flatnonzero(safe & (miss>.0098))
        if not len(ids):
            return None
        # Allocate slots to different approach directions and an obstacle move.
        gap = self.terminal.inverse_cost(end)
        drift = np.linalg.norm(end[:,1:,:2]-self.o[1:,:2],axis=-1).max(1)
        merit = .35*rank+.55*gap+.22*abs(miss-.026)+1.2*np.maximum(drift-.013,0.)
        order = ids[reach._diverse(layer.commands[ids],merit[ids],9,.14)].tolist()
        obstacle = ids[layer.bodies[ids]!=0]
        if len(obstacle):
            order.insert(1,int(obstacle[merit[obstacle].argmin()]))
        children,parents = [],[]
        for i in dict.fromkeys(order):
            options = finish_rays(end[i],self.g,self.layout,self.terminal.mu)
            self.tried += 25
            if not len(options):
                continue
            u = np.vstack([options[:1],sample(options[1:],4)])
            children.extend(u)
            parents.extend([i]*len(u))
            self.terminal.parents += 1
            if self.terminal.parents>=7:
                break
        return (np.array(children),parents) if parents else None


def staging(row,origin,goal,layout,mu):
    """Price access after the fourth contact, keeping the original five-lane veto."""
    pose = np.asarray(row['path'][0])
    miss = np.linalg.norm(pose[0,:2]-goal)
    rays = finish_rays(pose,goal,layout,mu)
    count = len(rays)
    after = np.asarray(row['path'][-1][0][:2])
    hit = float(row['predicted_hit_mass'])
    drift = np.linalg.norm(pose[1:,:2]-origin[1:,:2],axis=-1).max()
    unresolved = np.clip((miss-.008)/.005,0.,1.)
    charge = .014*(count==0)+.004*(1-min(1.,count/10))+.50*max(0.,drift-.012)
    if len(row['path'])==2:
        charge += .22*max(0.,np.linalg.norm(after-goal)-.010)-.011*hit
    else:
        charge += .004
    row['future_rays'] = count
    return float(unresolved*charge)
