"""Two-stroke search from goal-side approach corridors back to the current RGB-D pose."""
import numpy as np

from passage_lab import planner as base, policy
from reach_lab import contact, planner as reach
from sequence_lab import actions


def predecessors(state, goal, layout):
    """A small inverse image of the goal disk at the measured yaw.

    Translate the target to each hypothesized staging point, then check that a
    fifth paddle descent, first contact and sweep exist. This is a proposal
    prior only. The forward branch repeats these tests at its *predicted* yaw.
    """
    axis = goal-state[0,:2]
    heading = np.arctan2(axis[1],axis[0])
    angles = heading+np.deg2rad(np.tile([-70,-40,-20,0,20,40,70],3))
    distance = np.repeat([.014,.029,.049],7)
    aim = goal+.006*contact.away_from_neighbor(state,goal)
    points = aim-distance[:,None]*np.column_stack((np.cos(angles),np.sin(angles)))
    possible = []
    virtual = state.copy()
    for i,p in enumerate(points):
        virtual[0,:2] = p
        g = contact.frame(virtual,layout)
        _,ok = contact.rays(g,p,np.full(3,angles[i]),np.array([-.012,0.,.012]),np.full(3,distance[i]))
        if ok.any():
            possible.append(p)
    return np.asarray(possible).reshape(-1,2)


def sample(cmd,n):
    return cmd if len(cmd)<=n else cmd[np.linspace(0,len(cmd)-1,n).round().astype(int)]


class Terminal:
    def __init__(self,state,origin,goal,layout,remaining,mode,mu):
        if remaining not in (1,2):
            raise ValueError('Only the final two pushes can use the terminal tree')
        self.state,self.origin,self.goal,self.layout = state,origin,goal,layout
        self.joint = remaining==2
        self.mu = float(np.clip((mu-.28)/.18,0.,1.))
        self.points = predecessors(state,goal,layout) if self.joint else np.empty((0,2))
        self.parents = 0

    def settings(self):
        return dict(predecessors=len(self.points),expanded_parents=self.parents)

    def initial(self,geometry,cache,cap):
        s,g = self.state,self.goal
        first = actions.finish(s,g,geometry,compact=self.joint)
        cmd = [sample(first,68)]
        carry = cache['follow']
        if carry is not None and contact.screen(geometry,carry[None])[0]:
            cmd.insert(0,carry[None])
        if self.joint:
            delta = self.points-s[0,:2]
            length = np.linalg.norm(delta,axis=1)
            select = (length>.008)&(length<.120)&(delta@(g-s[0,:2])>0)
            if select.any():
                d = np.repeat(delta[select],3,axis=0)
                rays,ok = contact.rays(geometry,s[0,:2],np.arctan2(d[:,1],d[:,0]),
                    np.tile([-.016,0.,.016],int(select.sum())),np.linalg.norm(d,axis=1)+.003*self.mu)
                cmd.append(sample(rays[ok],21))
            cmd.append(sample(base.bypass(s,g,geometry),6))
        # Include exact-centre and slight overdrive options for a short final push.
        diff = g-s[0,:2]
        move = np.linalg.norm(diff)+self.mu*.003
        angle = np.arctan2(diff[1],diff[0])
        ray,ok = contact.rays(geometry,s[0,:2],angle+np.deg2rad(np.repeat([-10,0,10],5)),
                              np.tile([-.020,-.008,0.,.008,.020],3),np.full(15,move))
        cmd.append(ray[ok])
        u = np.vstack(cmd)
        body = np.zeros(len(u),int)
        if self.joint and not cache['moves']:
            obstacle,j = actions.obstacle(s,geometry,g)
            extra = sample(obstacle,7)
            u = np.vstack((u,extra))
            body = np.r_[body,np.full(len(extra),j,int)]
        return u,body

    def inverse_cost(self,end):
        miss = np.linalg.norm(end[:,0,:2]-self.goal,axis=1)
        if not len(self.points):
            return np.zeros(len(end))
        gap = reach._goal_depth(end,self.goal+.007*contact.away_from_neighbor(self.state,self.goal),
                                self.layout)
        distance = np.linalg.norm(end[:,0,None,:2]-self.points[None],axis=-1).min(1)
        # A verified direct hit does not need a feasible successor.
        return np.clip((miss-.008)/.005,0.,1.)*(.32*distance.clip(0.,.04)+.48*gap)

    def advice(self,u,end,q,cache):
        cost = policy.cost(cache['improve'],self.state,self.origin,self.goal,u,end,
                           self.layout,2 if self.joint else 1)
        return cost+self.inverse_cost(end),q,cost

    def assess(self,paths,peaks,origin,goal,adjust,recovery):
        cost,bound,hit = base.assess(paths,peaks,origin,goal,adjust,recovery)
        # Reward a direct finish before giving credit for a simulated second push.
        miss = np.linalg.norm(paths[:,0,0,0,:2]-goal,axis=-1)
        if paths.shape[2]==2:
            cost += .003+.12*np.maximum(miss-.021,0.)
        else:
            cost -= .004*hit
        return cost,bound,hit

    @staticmethod
    def reviews(cap,depth):
        return 5 if cap==1 else (3,3)[depth-1]

    @staticmethod
    def log(row,adjust,policy_cost):
        row.update(backward_mm=float(1000*(adjust-policy_cost)),detour_bonus_mm=0.)

    def children(self,layer,paths,safe,rank,depth):
        end = paths[:,0,0]
        miss = np.linalg.norm(end[:,0,:2]-self.goal,axis=1)
        ix = np.flatnonzero(safe & (miss>.0098))
        if not len(ix):
            return None
        merit = self.inverse_cost(end)+.22*rank+.22*abs(miss-.025)
        chosen = ix[reach._diverse(layer.commands[ix],merit[ix],6,.14)]
        children,parents = [],[]
        for i in chosen:
            pose = end[i]
            geom = contact.frame(pose,self.layout)
            # A fresh geometry check after yaw and neighbor motion is essential.
            finish = actions.finish(pose,self.goal,geom,compact=True)
            extra = contact.continuations(pose,self.goal,geom)
            cmds = np.vstack((sample(finish,5),sample(extra,2)))
            if len(cmds):
                children.extend(cmds)
                parents.extend([i]*len(cmds))
                self.parents += 1
        return (np.asarray(children),parents) if parents else None
