"""CUDA first-pass screening and bounded high-fidelity expansions for V72."""
import numpy as np
import torch
from clearance_lab.search import Strategy as Adaptive
from terminal_lab.backward import sample
from . import library


@torch.inference_mode()
def screen(state,goal,u,mu,device):
    """Rank a candidate x five friction responses x two neighbor footprints grid."""
    cmd = torch.as_tensor(u,dtype=torch.double,device=device)
    xy = torch.as_tensor(state[:,:2].copy(),dtype=torch.double,device=device)
    target = torch.as_tensor(goal,dtype=torch.double,device=device)
    gains = torch.linspace(.76,1.16,5,dtype=torch.double,device=device)-.32*(mu-.3)
    vec = cmd[:,2:4]-cmd[:,:2]
    length = vec.norm(dim=-1).clamp_min(.0001)
    direction = vec/length[:,None]
    side = torch.stack((-direction[:,1],direction[:,0]),-1)
    lever = ((cmd[:,:2]-xy[0])*side).sum(-1)
    advance = (length-.023).clamp_min(.001)*(1-.35*(lever/.04).square().clamp_max(1.))
    delta = advance[:,None,None]*gains[None,:,None]*(direction-.12*(lever/.03)[:,None]*side)[:,None,:]
    miss = (target-xy[0]-delta).norm(dim=-1)
    # Minimum distance to both neighbor centers over the entire approximate sweep.
    rel = xy[1:]-xy[0]
    phase = ((delta@rel.T)/delta.square().sum(-1,keepdim=True).clamp_min(1.e-9)).clamp(0,1)
    clearance = (rel-phase[...,None]*delta[:,:,None,:]).norm(dim=-1).amin(-1)
    risk = (.084-clearance).relu()
    loss = miss+.9*risk
    rank = .70*loss.mean(1)+.30*loss.amax(1)+.08*lever.abs()
    return rank.cpu().numpy()


def initialize(cache):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cache.update(device=device,strokes=library.load())
    screen(np.zeros((3,7)),np.ones(2),np.ones((4,5)),.3,device)


class Strategy(Adaptive):
    def __init__(self,state,origin,goal,layout,remaining,mode,mu):
        super().__init__(state,origin,goal,layout,remaining,mode,mu)
        self.mode,self.mu = mode,mu

    def initial(self,geometry,cache,cap):
        u,body = super().initial(geometry,cache,cap)
        n = len(u)
        if self.mode!='nogen' and self.active:
            a = library.propose(cache['strokes'],self.s,self.o,self.g,self.mu,geometry,self.left==1)
            u,body = np.vstack((u,a)),np.r_[body,np.zeros(len(a),int)]
        self.stats = dict(gpu=cache['device']=='cuda',generated=len(u)-n,screened=len(u),
                          kept=len(u),fork=False,tested_children=0,rotation=self.mode!='noworld')
        if not len(u):
            return u,body
        score = screen(self.s,self.g,u,self.mu,cache['device'])
        # Preserve diverse rays, two transported actions and separate obstacle slots.
        target = np.flatnonzero(body==0)
        moving = np.flatnonzero(body!=0)
        order = np.argsort(score,kind='stable')
        quota = 33 if cap==1 else 23
        ids = [*sample(moving,5),*sample(target,quota//3),*order[order>=n][:2]]
        chosen = set(ids)
        for i in order:
            if len(chosen)>=quota+min(len(moving),5):
                break
            if body[i]==0:
                chosen.add(i)
        ids = np.array(sorted(chosen),int)
        self.stats['kept'] = len(ids)
        return u[ids],body[ids]

    def reviews(self,cap,depth):
        return 4 if cap==1 else (2,2,1,1)[depth-1]

    def children(self,*args):
        result = super().children(*args)
        if result is None:
            return None
        u,parents = result
        ids = sample(np.arange(len(u)),15 if args[-1]==2 else 8)
        take = [parents[i] for i in ids]
        if self.terminal:
            self.terminal.parents = len(set(take))
        return u[ids],take

    def settings(self):
        return {**super().settings(),**self.stats}
