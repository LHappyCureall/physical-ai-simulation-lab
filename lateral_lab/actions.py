"""V94. Generate contacts normal to the measured goal line and aimed at it."""
import numpy as np

from passage_lab import planner as base
from reach_lab import contact
from .learn import frame


def correction(state,origin,goal,geometry,mu):
    """Sweep the target sideways or diagonally from either lever arm.

    A blocked descent or neighbor-first stroke is never admitted. Distances
    depend on the actual cross-track error rather than the current heading.
    """
    along,normal = frame(origin,goal)
    p = state[0,:2]
    d = goal-p
    a,b = d@along,d@normal
    if abs(b)<.005:
        return np.empty((0,5))
    # The first family corrects across the line. The other families
    # preserve a fraction of the remaining longitudinal motion, including
    # backward correction when a prior push overshot.
    direction = np.outer([0.,.38,.84,1.],a*along)+np.outer([1.,1.,1.12,.82],b*normal)
    heading = np.arctan2(direction[:,1],direction[:,0])
    offsets = np.tile([0.,-.012,.012,0.],len(direction))
    gain = np.clip(1.+.36*(mu-.30),.94,1.10)
    travel = np.repeat(np.linalg.norm(direction,axis=1)*gain,4)+np.tile([.0005,.002,.002,-.004],4)
    moves,ok = contact.rays(geometry,p,np.repeat(heading,4),offsets,travel)
    return moves[ok]


class Strategy:
    """Keep the V46 nominal solver and its five-lane verification."""
    def __init__(self,state,origin,goal,layout,remaining,mode,mu):
        self.state,self.origin,self.goal = state,origin,goal
        self.layout,self.remaining,self.mode,self.mu = layout,remaining,mode,mu
        self.added = set()

    def initial(self,geometry,cache,cap):
        moves,bodies = base.initial(self.state,self.goal,geometry,cache,cap,False)
        if self.mode!='noside':
            extra = correction(self.state,self.origin,self.goal,geometry,self.mu)
            known = set(map(tuple,moves))
            new = []
            for u in extra:
                key = tuple(u)
                if key not in known and key not in self.added:
                    self.added.add(key)
                    new.append(u)
            if new:
                moves = np.vstack((moves,new))
                bodies = np.r_[bodies,np.zeros(len(new),dtype=int)]
        return moves,bodies

    def advice(self,u,after,value,cache):
        cost = base.policy.cost(cache['improve'],self.state,self.origin,self.goal,u,after,
                                self.layout,self.remaining)
        bonus = np.zeros(len(u))
        if self.remaining>=3:
            turn = base.reach._routes(after,self.state,self.goal)
            moved = np.linalg.norm(after[:,1:,:2]-self.origin[1:,:2],axis=-1).max(1)
            bonus = .006*np.clip((.012-moved)/.008,0.,1.)*np.clip((turn-.005)/.012,0.,1.)
        return cost-bonus,value,cost

    assess = staticmethod(base.assess)

    def children(self,layer,p,safe,rank,depth):
        return base.extend(layer,p,safe,rank,self.state,self.goal,self.origin,self.layout,depth,'full')

    def reviews(self,cap,depth):
        return 6 if cap==1 else base.REVIEW[depth-1]

    def log(self,item,*args):
        item['side'] = tuple(item['commands'][0]) in self.added

    def settings(self):
        return dict(side_proposed=len(self.added))
